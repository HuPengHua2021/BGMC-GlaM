import argparse
import contextlib
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from loss import GlacierCompositeLoss

from dataset import GlacierDataset
from base_model import MODEL_NAME, PATCH_SIZE, build_glacier_model, load_model_weights


def get_args_parser():
    parser = argparse.ArgumentParser(description="Train BGMC-GlaM glacier segmentation.")
    parser.add_argument("--train-dir", required=True, help="Training split with img/ and label/.")
    parser.add_argument("--val-dir", required=True, help="Validation split with img/ and label/.")
    parser.add_argument("--save-dir", required=True, help="Directory for logs and checkpoints.")
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=12, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)
    parser.add_argument("--num-workers", default=8, type=int)
    parser.add_argument("--gradient-clip", default=1.0, type=float, help="Set to 0 to disable clipping.")
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--lr-factor", default=0.5, type=float)
    parser.add_argument("--lr-patience", default=5, type=int)
    parser.add_argument("--min-lr", default=1e-7, type=float)
    parser.add_argument("--checkpoint-interval", default=5, type=int)
    parser.add_argument("--batch-log-interval", default=20, type=int)
    parser.add_argument("--early-stop-patience", default=20, type=int, help="Set to 0 to disable early stopping.")
    parser.add_argument("--reflectance-scale", default=10000.0, type=float)
    parser.add_argument("--resume", default="", help="Resume from a full BGMC-GlaM training checkpoint.")
    return parser


def build_criterion():
    return GlacierCompositeLoss()


def logits_to_prediction(logits):
    """
    Convert logits to binary class predictions.

    Supported layouts:
        (B, 2, H, W): Two-channel cross-entropy logits. Use argmax.
        (B, 1, H, W): One-channel BCE logits. Use sigmoid >= 0.5.
        (B, H, W): One-channel BCE logits without a channel dimension.
    """
    if logits.ndim == 4 and logits.shape[1] == 2:
        return torch.argmax(logits, dim=1)
    if logits.ndim == 4 and logits.shape[1] == 1:
        return (torch.sigmoid(logits[:, 0]) >= 0.5).long()
    if logits.ndim == 3:
        return (torch.sigmoid(logits) >= 0.5).long()
    raise ValueError("Unsupported logits shape: {}.".format(tuple(logits.shape)))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Use mixed precision for the forward pass and float32 for loss computation.
AMP_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": None,
}


def resolve_amp_dtype(precision):
    precision = str(precision)
    if precision not in AMP_DTYPES:
        raise ValueError("Unsupported precision: {}.".format(precision))
    return AMP_DTYPES[precision]


def autocast_context(amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def validate_arguments(args):
    if args.epochs <= 0:
        raise ValueError("epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("num-workers must be nonnegative.")
    if args.lr <= 0:
        raise ValueError("lr must be positive.")
    if args.reflectance_scale <= 0:
        raise ValueError("reflectance-scale must be positive.")
    if args.batch_log_interval <= 0:
        raise ValueError("batch-log-interval must be positive.")
    if args.checkpoint_interval < 0:
        raise ValueError("checkpoint-interval must be nonnegative.")
    if args.gradient_clip < 0 or args.lr_patience < 0 or args.early_stop_patience < 0:
        raise ValueError("Gradient clipping and patience values must be non-negative.")
    if not 0 < args.lr_factor < 1 or not 0 <= args.min_lr <= args.lr:
        raise ValueError("Expected 0 < lr-factor < 1 and 0 <= min-lr <= lr.")
    if args.weight_decay < 0:
        raise ValueError("Weight decay must be non-negative.")


def seed_worker(worker_id):
    """Seed each DataLoader worker for reproducible random augmentation."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(args, device):
    if os.path.abspath(args.train_dir) == os.path.abspath(args.val_dir):
        raise ValueError("train-dir and val-dir must be different.")

    train_dataset = GlacierDataset(
        data_dir=args.train_dir,
        augment=True,
        reflectance_scale=args.reflectance_scale,
        patch_size=PATCH_SIZE,
    )
    val_dataset = GlacierDataset(
        data_dir=args.val_dir,
        augment=False,
        reflectance_scale=args.reflectance_scale,
        patch_size=PATCH_SIZE,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    common_loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if args.num_workers > 0:
        common_loader_args["persistent_workers"] = True
        common_loader_args["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=False,
        **common_loader_args
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        **common_loader_args
    )
    return train_loader, val_loader


class BinaryConfusionMeter:
    """Accumulate a binary pixel confusion matrix and compute evaluation metrics."""

    def __init__(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0
        self.glacier_tp = 0
        self.glacier_fp = 0
        self.glacier_fn = 0

    def update(self, prediction, target):
        prediction = prediction.detach().reshape(-1).long()
        target = target.detach().reshape(-1).long()

        valid = (target == 0) | (target == 1)
        prediction = prediction[valid]
        target = target[valid]

        self.tp += int(((prediction == 1) & (target == 1)).sum().item())
        self.tn += int(((prediction == 0) & (target == 0)).sum().item())
        self.fp += int(((prediction == 1) & (target == 0)).sum().item())
        self.fn += int(((prediction == 0) & (target == 1)).sum().item())

    def update_glacier_patches(self, prediction, target):
        """Accumulate only samples with foreground pixels, excluding ignore_index pixels."""
        prediction = prediction.detach().reshape(prediction.shape[0], -1).long()
        target = target.detach().reshape(target.shape[0], -1).long()
        valid = (target == 0) | (target == 1)
        truth = (target == 1) & valid
        predicted = (prediction == 1) & valid
        has_foreground = truth.any(dim=1)
        if not bool(has_foreground.any()):
            return
        truth = truth[has_foreground]
        predicted = predicted[has_foreground]
        self.glacier_tp += int((predicted & truth).sum().item())
        self.glacier_fp += int((predicted & ~truth).sum().item())
        self.glacier_fn += int((~predicted & truth).sum().item())

    @staticmethod
    def _divide(numerator, denominator):
        return float(numerator) / float(denominator) if denominator > 0 else 0.0

    def compute(self, prefix="val"):
        total = self.tp + self.tn + self.fp + self.fn
        accuracy = self._divide(self.tp + self.tn, total)
        precision = self._divide(self.tp, self.tp + self.fp)
        recall = self._divide(self.tp, self.tp + self.fn)
        f1 = self._divide(2 * precision * recall, precision + recall)
        iou_glacier = self._divide(self.tp, self.tp + self.fp + self.fn)
        iou_background = self._divide(self.tn, self.tn + self.fp + self.fn)
        miou = 0.5 * (iou_glacier + iou_background)
        glacier_only_iou = self._divide(
            self.glacier_tp, self.glacier_tp + self.glacier_fp + self.glacier_fn
        )
        glacier_only_precision = self._divide(
            self.glacier_tp, self.glacier_tp + self.glacier_fp
        )
        glacier_only_recall = self._divide(
            self.glacier_tp, self.glacier_tp + self.glacier_fn
        )
        glacier_only_f1 = self._divide(
            2 * glacier_only_precision * glacier_only_recall,
            glacier_only_precision + glacier_only_recall,
        )
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou_glacier,
            "iou_background": iou_background,
            "miou": miou,
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            # Metrics on patches containing glaciers are more sensitive to fine features.
            "precision_glacier_patches": glacier_only_precision,
            "recall_glacier_patches": glacier_only_recall,
            "f1_glacier_patches": glacier_only_f1,
            "iou_glacier_patches": glacier_only_iou,
        }
        return {f"{prefix}_{name}": value for name, value in metrics.items()}


class CSVLogger:
    """Append metrics while preserving the column order of resumed logs."""

    def __init__(self, path, fieldnames, append=False):
        self.path = path
        self.fieldnames = list(fieldnames)
        file_exists = os.path.exists(path) and os.path.getsize(path) > 0
        if append and file_exists:
            self._preserve_history_columns()
        mode = "a" if append else "w"
        self.file = open(path, mode, newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        if not append or not file_exists:
            self.writer.writeheader()
            self.file.flush()

    def _preserve_history_columns(self):
        legacy_columns = {"train_tversky": "train_dice", "val_tversky": "val_dice"}
        with open(self.path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            existing = list(reader.fieldnames or [])
            history_columns = list(dict.fromkeys(legacy_columns.get(key, key) for key in existing))
            self.fieldnames = history_columns + [key for key in self.fieldnames if key not in history_columns]
            if existing == self.fieldnames:
                return
            temporary_path = self.path + ".tmp"
            with open(temporary_path, "w", newline="", encoding="utf-8-sig") as output:
                writer = csv.DictWriter(output, fieldnames=self.fieldnames)
                writer.writeheader()
                for row in reader:
                    for old_name, new_name in legacy_columns.items():
                        if old_name in row and not row.get(new_name):
                            row[new_name] = row[old_name]
                    writer.writerow({key: row.get(key, "") for key in self.fieldnames})
        os.replace(temporary_path, self.path)

    def write(self, row, flush=True):
        self.writer.writerow({key: row.get(key, "") for key in self.fieldnames})
        if flush:
            self.file.flush()

    def flush(self):
        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.flush()
            self.file.close()


def component_float(criterion, key):
    """Read a scalar loss component from criterion.last_components, or return None."""
    components = getattr(criterion, "last_components", None)
    if not components:
        return None
    value = components.get(key)
    if value is None:
        return None
    return float(value)


def train_one_epoch(
        model,
        criterion,
        optimizer,
        train_loader,
        device,
        epoch,
        total_epochs,
        batch_logger,
        global_step,
        batch_log_interval,
        gradient_clip,
        amp_dtype=None,
        scaler=None,
):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    component_names = ("focal", "dice", "boundary", "aux")
    component_sums = {name: 0.0 for name in component_names}

    progress = tqdm(
        enumerate(train_loader, start=1),
        total=len(train_loader),
        desc="Train {}/{}".format(epoch, total_epochs),
    )

    for batch_index, (images, labels) in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast_context(amp_dtype):
            model_output = model(images)
        logits = model_output["logits"]
        aux_logits = model_output["aux_logits"]
        boundary_logits = (
            model_output["boundary_logits"]
        )
        # Compute the loss in fp32 to avoid numerical issues at lower precision.
        loss = criterion(logits.float(), labels, aux_logits=aux_logits,
                         boundary_logits=boundary_logits)

        if not torch.is_tensor(loss) or loss.ndim != 0:
            raise TypeError("criterion must return a scalar Tensor.")
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Training loss reached NaN or Inf at epoch {}, batch {}.".format(
                    epoch, batch_index
                )
            )

        if scaler is None:
            loss.backward()
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()

        batch_size = images.shape[0]
        loss_value = float(loss.detach().item())
        loss_sum += loss_value * batch_size
        sample_count += batch_size
        global_step += 1

        component_values = {
            name: component_float(criterion, name)
            for name in component_names
        }
        for name, value in component_values.items():
            if value is None:
                raise KeyError("The loss function did not record the {} component.".format(name))
            component_sums[name] += value * batch_size

        current_lr = optimizer.param_groups[0]["lr"]
        batch_logger.write(
            {
                "global_step": global_step,
                "epoch": epoch,
                "batch": batch_index,
                "train_loss": loss_value,
                "train_focal": component_values["focal"],
                "train_dice": component_values["dice"],
                "train_boundary": component_values["boundary"],
                "train_aux": component_values["aux"],
                "lr": current_lr,
            },
            flush=(
                    batch_index % batch_log_interval == 0
                    or batch_index == len(train_loader)
            ),
        )

        running_loss = loss_sum / max(sample_count, 1)
        progress.set_postfix(loss="{:.6f}".format(running_loss), lr=current_lr)

    epoch_components = {
        "train_{}".format(name): component_sums[name] / max(sample_count, 1)
        for name in component_names
    }
    return (
        loss_sum / max(sample_count, 1),
        global_step,
        epoch_components,
    )


@torch.no_grad()
def evaluate(model, criterion, loader, device, *, prefix, description, amp_dtype=None):
    """Evaluate one labeled split with the training loss and pixel metrics."""
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    component_names = ("focal", "dice", "boundary", "aux")
    component_sums = {name: 0.0 for name in component_names}
    confusion = BinaryConfusionMeter()

    progress = tqdm(loader, total=len(loader), desc=description)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast_context(amp_dtype):
            model_output = model(images)
        logits = model_output["logits"].float()
        aux_logits = model_output["aux_logits"]
        boundary_logits = (
            model_output["boundary_logits"]
        )
        loss = criterion(logits, labels, aux_logits=aux_logits,
                         boundary_logits=boundary_logits)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Evaluation loss reached NaN or Inf ({prefix} split).")

        batch_size = images.shape[0]
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size

        for name in component_names:
            value = component_float(criterion, name)
            if value is None:
                raise KeyError("The loss function did not record the {} component.".format(name))
            component_sums[name] += value * batch_size

        prediction = logits_to_prediction(logits)
        confusion.update(prediction, labels)
        confusion.update_glacier_patches(prediction, labels)

    metrics = confusion.compute(prefix=prefix)
    metrics[f"{prefix}_loss"] = loss_sum / max(sample_count, 1)
    for name in component_names:
        metrics[f"{prefix}_{name}"] = component_sums[name] / max(sample_count, 1)
    return metrics


def validate(model, criterion, val_loader, device, epoch, total_epochs, amp_dtype=None):
    return evaluate(
        model, criterion, val_loader, device,
        prefix="val", description=f"Val   {epoch}/{total_epochs}", amp_dtype=amp_dtype,
    )


def atomic_torch_save(state, path):
    """Write to a temporary file and replace atomically to protect the checkpoint if training is interrupted."""
    temporary_path = path + ".tmp"
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def make_checkpoint(
        epoch,
        global_step,
        model,
        optimizer,
        scheduler,
        best_iou,
        args,
):
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_iou": best_iou,
        "args": vars(args),
        "model_name": MODEL_NAME,
        "model_config": {"image_size": PATCH_SIZE},
    }
    return checkpoint


def apply_resume_checkpoint(checkpoint, model, optimizer, scheduler):
    """Restore model, optimizer, scheduler and training progress."""
    load_model_weights(model, checkpoint)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    global_step = int(checkpoint.get("global_step", 0))
    best_iou = float(checkpoint.get("best_val_iou", -1.0))
    print("Resuming from checkpoint at epoch {}.".format(start_epoch))
    return start_epoch, global_step, best_iou


def train(args):
    validate_arguments(args)
    set_random_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA is unavailable. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    checkpoint_dir = os.path.join(args.save_dir, "checkpoints")

    history_path = os.path.join(args.save_dir, "epoch_history.csv")
    batch_history_path = os.path.join(args.save_dir, "batch_loss.csv")
    config_path = os.path.join(args.save_dir, "config.json")

    is_resume = bool(args.resume)
    if not is_resume and (
            os.path.exists(history_path) or os.path.exists(batch_history_path)
            or os.path.exists(config_path)
            or (os.path.isdir(checkpoint_dir) and os.listdir(checkpoint_dir))
    ):
        raise FileExistsError(
            "save-dir already contains training outputs. Use a new experiment directory "
            "or specify a checkpoint with --resume to continue training."
        )

    resume_checkpoint = None
    if is_resume:
        resume_checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        required = {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch"}
        if not isinstance(resume_checkpoint, dict) or not required <= resume_checkpoint.keys():
            raise ValueError("--resume requires a complete BGMC-GlaM training checkpoint.")
        if resume_checkpoint.get("ema_state"):
            raise ValueError("This training recipe expects a checkpoint trained without EMA.")
        if int(resume_checkpoint["epoch"]) >= args.epochs:
            raise ValueError("--epochs must exceed the checkpoint's completed epoch.")

    train_loader, val_loader = build_dataloaders(args, device)
    model = build_glacier_model().to(device)
    criterion = build_criterion().to(device)

    amp_dtype = resolve_amp_dtype(args.precision)
    if amp_dtype is not None and device.type != "cuda":
        print("Warning: Mixed precision requires CUDA. Falling back to fp32 on {}.".format(device))
        amp_dtype = None
    # fp16 needs GradScaler to prevent gradient underflow. bf16 needs no scaling.
    scaler = None
    if amp_dtype is not None:
        scaler = torch.amp.GradScaler(
            device.type,
            enabled=(amp_dtype == torch.float16),
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr,
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print("Device: {}".format(device))
    print("Training precision: {}".format(args.precision if amp_dtype is not None else "fp32"))
    print(f"Model: {MODEL_NAME} ({PATCH_SIZE} × {PATCH_SIZE})")
    print("Trainable model parameters: {:,}".format(trainable_parameters))
    print("Training batches: {}. Validation batches: {}.".format(
        len(train_loader), len(val_loader)
    ))

    start_epoch = 1
    global_step = 0
    best_iou = -1.0
    if is_resume:
        start_epoch, global_step, best_iou = apply_resume_checkpoint(
            resume_checkpoint, model, optimizer, scheduler
        )
        del resume_checkpoint

    os.makedirs(checkpoint_dir, exist_ok=True)
    if not os.path.exists(config_path):
        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(vars(args), file, ensure_ascii=False, indent=2)

    epoch_fields = (
        "epoch",
        "train_loss",
        "train_focal",
        "train_dice",
        "train_boundary",
        "train_aux",
        "val_loss",
        "val_focal",
        "val_dice",
        "val_boundary",
        "val_aux",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_iou",
        "val_iou_background",
        "val_miou",
        "val_tp",
        "val_tn",
        "val_fp",
        "val_fn",
        "val_precision_glacier_patches",
        "val_recall_glacier_patches",
        "val_f1_glacier_patches",
        "val_iou_glacier_patches",
        "lr",
        "epoch_seconds",
        "is_best",
    )
    batch_fields = (
        "global_step",
        "epoch",
        "batch",
        "train_loss",
        "train_focal",
        "train_dice",
        "train_boundary",
        "train_aux",
        "lr",
    )

    epoch_logger = CSVLogger(history_path, epoch_fields, append=is_resume)
    batch_logger = CSVLogger(batch_history_path, batch_fields, append=is_resume)

    # Reset early-stopping patience on resume and restore best_iou from the checkpoint.
    epochs_without_improvement = 0

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start_time = time.time()
            criterion.set_epoch(epoch)

            train_loss, global_step, train_components = train_one_epoch(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=train_loader,
                device=device,
                epoch=epoch,
                total_epochs=args.epochs,
                batch_logger=batch_logger,
                global_step=global_step,
                batch_log_interval=args.batch_log_interval,
                gradient_clip=args.gradient_clip,
                amp_dtype=amp_dtype,
                scaler=scaler,
            )
            val_metrics = validate(
                model=model,
                criterion=criterion,
                val_loader=val_loader,
                device=device,
                epoch=epoch,
                total_epochs=args.epochs,
                amp_dtype=amp_dtype,
            )

            scheduler.step(val_metrics["val_iou"])
            current_lr = optimizer.param_groups[0]["lr"]

            is_best = val_metrics["val_iou"] > best_iou
            if is_best:
                best_iou = val_metrics["val_iou"]

            checkpoint = make_checkpoint(
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_iou=best_iou,
                args=args,
            )

            # Overwrite last.pth each epoch so training can resume from the latest checkpoint.
            atomic_torch_save(
                checkpoint,
                os.path.join(checkpoint_dir, "last.pth"),
            )
            # Overwrite best.pth when validation IoU improves.
            if is_best:
                atomic_torch_save(
                    checkpoint,
                    os.path.join(checkpoint_dir, "best.pth"),
                )
            # Save periodic checkpoints at the requested interval.
            should_save_periodic = (
                    args.checkpoint_interval > 0
                    and (
                            epoch % args.checkpoint_interval == 0
                            or epoch == args.epochs
                    )
            )
            if should_save_periodic:
                atomic_torch_save(
                    checkpoint,
                    os.path.join(
                        checkpoint_dir,
                        "epoch_{:04d}.pth".format(epoch),
                    ),
                )

            epoch_seconds = time.time() - epoch_start_time
            epoch_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": current_lr,
                "epoch_seconds": epoch_seconds,
                "is_best": int(is_best),
            }
            epoch_row.update(train_components)
            epoch_row.update(val_metrics)
            # Flush the metrics after every epoch so completed records survive interruptions.
            epoch_logger.write(epoch_row, flush=True)

            print(
                "Epoch {}/{} | train_loss={:.6f} | val_loss={:.6f} | "
                "IoU={:.4f} | F1={:.4f} | P={:.4f} | R={:.4f} | "
                "glacierPatch_IoU={:.4f} | best_IoU={:.4f}".format(
                    epoch,
                    args.epochs,
                    train_loss,
                    val_metrics["val_loss"],
                    val_metrics["val_iou"],
                    val_metrics["val_f1"],
                    val_metrics["val_precision"],
                    val_metrics["val_recall"],
                    val_metrics.get("val_iou_glacier_patches", float("nan")),
                    best_iou,
                )
            )

            # Use the same is_best criterion for early stopping and saving best.pth.
            # Count validation rounds independently of epoch numbering or the resume point.
            if is_best:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if (
                    args.early_stop_patience > 0
                    and epochs_without_improvement >= args.early_stop_patience
            ):
                print(
                    "Early stopping after {} consecutive validation rounds without exceeding an IoU of {:.4f}. "
                    "Stopped at epoch {}. The best checkpoint is best.pth (best_IoU={:.4f}).".format(
                        epochs_without_improvement, best_iou, epoch, best_iou
                    ),
                    flush=True,
                )
                break
    finally:
        batch_logger.close()
        epoch_logger.close()

    print("Training complete. Best validation IoU: {:.4f}".format(best_iou))


if __name__ == "__main__":
    arguments = get_args_parser().parse_args()
    train(arguments)

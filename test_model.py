"""Evaluate a trained BGMC-GlaM model on a labeled test split."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from base_model import PATCH_SIZE, build_glacier_model, load_model_weights
from dataset import GlacierDataset
from train_model import AMP_DTYPES, build_criterion, evaluate, resolve_amp_dtype


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-dir", type=Path, required=True,
        help="Test split with paired .tif, .tiff, or .npy patches in img/ and label/."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="BGMC-GlaM checkpoint or state dict."
    )
    parser.add_argument(
        "--batch-size", type=int, help="Defaults to the checkpoint's batch size or 12."
    )
    parser.add_argument("--num-workers", type=int, default=0, help="Data loading workers.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument(
        "--precision", choices=tuple(AMP_DTYPES),
        help="Defaults to the checkpoint's precision or bf16 on CUDA.",
    )
    parser.add_argument(
        "--reflectance-scale", type=float,
        help="Defaults to the checkpoint's reflectance scale or 10000.0.",
    )
    return parser


def main(args):
    if not args.test_dir.is_dir():
        raise NotADirectoryError(f"Test split does not exist: {args.test_dir}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    if args.num_workers < 0:
        raise ValueError("num-workers must be nonnegative.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_glacier_model()
    load_model_weights(model, checkpoint)
    saved_args = checkpoint.get("args") or {}
    criterion = build_criterion()
    # Use the full boundary loss weight for a standalone state dict.
    criterion.set_epoch(checkpoint.get("epoch", 10))
    del checkpoint

    batch_size = args.batch_size
    if batch_size is None:
        batch_size = int(saved_args.get("batch_size", 12))
    if batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    reflectance_scale = args.reflectance_scale
    if reflectance_scale is None:
        reflectance_scale = float(saved_args.get("reflectance_scale", 10000.0))
    if not math.isfinite(reflectance_scale) or reflectance_scale <= 0:
        raise ValueError("reflectance-scale must be finite and positive.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA is unavailable. Falling back to CPU.")
        device = torch.device("cpu")
    precision = args.precision or saved_args.get("precision", "bf16")
    if device.type == "cpu":
        precision = "fp32"
    amp_dtype = resolve_amp_dtype(precision)

    dataset = GlacierDataset(
        data_dir=args.test_dir, augment=False,
        reflectance_scale=reflectance_scale, patch_size=PATCH_SIZE,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    print(f"Evaluating {len(dataset):,} test samples on {device} ({precision}).")
    metrics = evaluate(
        model.to(device), criterion.to(device), loader, device,
        prefix="test", description="Test", amp_dtype=amp_dtype,
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(get_args_parser().parse_args())

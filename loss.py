"""Focal, batch soft Dice and boundary F1 loss for BGMC-GlaM."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlacierCompositeLoss(nn.Module):
    """Supervise the main, auxiliary and explicit boundary outputs."""

    def __init__(self):
        super().__init__()
        self.epoch = 0
        self.ignore_index = -100
        self.boundary_epsilon = 1e-6
        self.last_components = {}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        if self.epoch < 0:
            raise ValueError("epoch cannot be negative.")

    @property
    def current_boundary_weight(self):
        return 0.15 * min(self.epoch / 10, 1.0)

    def _validate(self, logits, target):
        if not torch.is_tensor(logits) or not torch.is_tensor(target):
            raise TypeError("logits and target must be tensors.")
        if logits.ndim != 4 or logits.shape[1] != 2:
            raise ValueError("logits must have shape (B, 2, H, W).")
        if target.ndim != 3 or target.dtype != torch.long:
            raise ValueError("target must have shape (B, H, W) and dtype torch.long.")
        if logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
            raise ValueError("logits and target spatial dimensions do not match.")
        valid = target != self.ignore_index
        if not torch.any(valid):
            raise ValueError("A batch cannot contain only ignore_index pixels.")
        invalid = valid & ((target < 0) | (target > 1))
        if torch.any(invalid):
            raise ValueError("Valid target pixels must be class 0 or 1.")
        return valid

    def _focal_loss(self, logits, target, valid):
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        log_probability = F.log_softmax(logits, dim=1)
        log_pt = log_probability.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt).clamp_min(0.0) ** 2.0) * log_pt
        return loss[valid].mean()

    def _dice_loss(self, foreground_probability, target, valid):
        """Pool foreground overlap over valid pixels in the batch."""
        valid_float = valid.to(dtype=foreground_probability.dtype)
        truth = (target == 1).to(dtype=foreground_probability.dtype) * valid_float
        prediction = foreground_probability * valid_float
        reduce_dims = (1, 2)
        true_positive = (prediction * truth).sum(dim=reduce_dims)
        false_positive = (prediction * (1.0 - truth) * valid_float).sum(dim=reduce_dims)
        false_negative = ((1.0 - prediction) * truth).sum(dim=reduce_dims)
        true_positive = true_positive.sum()
        false_positive = false_positive.sum()
        false_negative = false_negative.sum()
        score = (true_positive + 1.0) / (
            true_positive + 0.5 * false_positive + 0.5 * false_negative + 1.0
        )
        return 1.0 - score

    @staticmethod
    def _min_pool(value, kernel_size):
        return -F.max_pool2d(-value, kernel_size, stride=1, padding=kernel_size // 2)

    def _soft_boundary(self, value):
        dilation = F.max_pool2d(value, 3, stride=1, padding=1)
        erosion = self._min_pool(value, 3)
        return (dilation - erosion).clamp(0.0, 1.0)

    def _boundary_valid_mask(self, valid, dtype):
        mask = self._min_pool(valid.unsqueeze(1).to(dtype=dtype), 3)
        if min(valid.shape[-2:]) < 3:
            raise ValueError("Boundary supervision requires at least a 3 × 3 target.")
        mask[:, :, 0, :] = 0
        mask[:, :, -1, :] = 0
        mask[:, :, :, 0] = 0
        mask[:, :, :, -1] = 0
        return mask

    def _boundary_loss(self, probability, target, valid):
        truth = (target == 1).to(dtype=probability.dtype).unsqueeze(1)
        valid_boundary = self._boundary_valid_mask(valid, probability.dtype)
        predicted_boundary = probability * valid_boundary
        target_boundary = self._soft_boundary(truth) * valid_boundary

        # A one-pixel tolerance allows a small positional offset.
        predicted_extended = F.max_pool2d(predicted_boundary, 3, stride=1, padding=1) * valid_boundary
        target_extended = F.max_pool2d(target_boundary, 3, stride=1, padding=1) * valid_boundary

        reduce_dims = (1, 2, 3)
        predicted_sum = predicted_boundary.sum(dim=reduce_dims)
        target_sum = target_boundary.sum(dim=reduce_dims)
        precision = (predicted_boundary * target_extended).sum(dim=reduce_dims) / (
            predicted_sum + self.boundary_epsilon
        )
        recall = (target_boundary * predicted_extended).sum(dim=reduce_dims) / (
            target_sum + self.boundary_epsilon
        )
        boundary_f1 = 2.0 * precision * recall / (
            precision + recall + self.boundary_epsilon
        )
        valid_sum = valid_boundary.sum(dim=reduce_dims).clamp_min(1.0)
        # On border-free patches, penalize the mean soft boundary response.
        per_sample = torch.where(
            target_sum > 1.0,
            1.0 - boundary_f1,
            predicted_sum / valid_sum,
        )
        return per_sample.mean()

    def forward(self, logits, target, aux_logits, boundary_logits):
        valid = self._validate(logits, target)
        logits = logits.float()
        foreground_probability = torch.softmax(logits, dim=1)[:, 1]

        focal = self._focal_loss(logits, target, valid)
        dice = self._dice_loss(foreground_probability, target, valid)
        boundary_weight = self.current_boundary_weight
        if aux_logits.shape != logits.shape:
            raise ValueError("Auxiliary logits must match the main logits.")
        if boundary_logits.shape != (target.shape[0], 1, *target.shape[-2:]):
            raise ValueError("Boundary logits must have shape (B, 1, H, W).")
        boundary_probability = torch.sigmoid(boundary_logits.float())
        if boundary_weight > 0:
            boundary = self._boundary_loss(boundary_probability, target, valid)
        else:
            boundary = foreground_probability.sum() * 0.0
        aux_logits = aux_logits.float()
        aux_probability = torch.softmax(aux_logits, dim=1)[:, 1]
        aux_focal = self._focal_loss(aux_logits, target, valid)
        aux_dice = self._dice_loss(aux_probability, target, valid)
        aux_total = aux_focal + aux_dice
        total = focal + dice + boundary_weight * boundary + 0.5 * aux_total

        self.last_components = {
            "total": total.detach(),
            "focal": focal.detach(),
            "dice": dice.detach(),
            "boundary": boundary.detach(),
            "boundary_weight": boundary_weight,
            "aux": aux_total.detach(),
            "aux_focal": aux_focal.detach(),
            "aux_dice": aux_dice.detach(),
            "aux_weight": 0.5,
        }
        return total


__all__ = ["GlacierCompositeLoss"]

"""Boundary-guided refinement and full-resolution prediction heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .detail_branch import ConvNormAct


class ContextGuidedDetailGate(nn.Module):
    """Per-channel detail gate produced from semantic context + full-res detail."""

    def __init__(self, channels):
        super().__init__()
        channels = int(channels)
        self.gate = nn.Sequential(
            ConvNormAct(channels * 2, channels, kernel_size=3),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, context_feature, detail_feature):
        if context_feature.shape != detail_feature.shape:
            raise ValueError(
                "Context-guided gate requires matching shapes, got {} and {}.".format(
                    tuple(context_feature.shape), tuple(detail_feature.shape))
            )
        gate = torch.sigmoid(self.gate(torch.cat((context_feature, detail_feature), dim=1)))
        return detail_feature * gate


class BoundaryResidualRefinement(nn.Module):
    """Residual boundary refinement driven by the boundary head's probability."""

    def __init__(self, channels):
        super().__init__()
        self.boundary_encoder = nn.Sequential(
            ConvNormAct(1, channels, kernel_size=3),
            ConvNormAct(channels, channels, kernel_size=3),
        )
        self.refine_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, feature, boundary_logits):
        # Bounded boundary probability keeps an unconverged head from amplifying
        # its own errors through the residual.
        boundary_feature = self.boundary_encoder(torch.sigmoid(boundary_logits))
        gate = self.refine_gate(torch.cat((feature, boundary_feature), dim=1))
        residual = gate * boundary_feature
        return feature + torch.clamp(self.alpha, 0.0, 1.0) * residual


class FullResolutionTail(nn.Module):
    """Full-resolution refinement and prediction stack."""

    def __init__(self, decoder_channels, detail_channels, tail_channels=32,
                 num_classes=2):
        super().__init__()
        tail_channels = int(tail_channels)
        self.tail_channels = tail_channels
        # Narrow FIRST (at 1/2), then upsample: this ordering is what makes the
        # full-resolution stack affordable.
        self.context_projection = ConvNormAct(decoder_channels, tail_channels, kernel_size=3)
        self.detail_projection = ConvNormAct(detail_channels, tail_channels, kernel_size=1)
        self.boundary_head = nn.Sequential(
            ConvNormAct(tail_channels * 2, tail_channels, kernel_size=3),
            nn.Conv2d(tail_channels, 1, kernel_size=1),
        )
        self.boundary_refinement = BoundaryResidualRefinement(tail_channels)
        self.context_detail_gate = ContextGuidedDetailGate(tail_channels)
        self.refinement = nn.Sequential(
            ConvNormAct(tail_channels * 2, tail_channels, kernel_size=3),
            ConvNormAct(tail_channels, tail_channels, kernel_size=3),
        )
        self.classifier = nn.Conv2d(tail_channels, num_classes, kernel_size=1)
        self.auxiliary_classifier = nn.Conv2d(tail_channels, num_classes, kernel_size=1)

    def forward(self, fused_feature, detail_feature, size):
        context_feature = self.context_projection(fused_feature)
        context_feature = F.interpolate(
            context_feature, size=size, mode="bilinear", align_corners=False)
        detail_feature = self.detail_projection(detail_feature)

        boundary_logits = self.boundary_head(
            torch.cat((context_feature, detail_feature), dim=1))
        gated_detail = self.context_detail_gate(context_feature, detail_feature)
        refined_feature = self.refinement(
            torch.cat((context_feature, gated_detail), dim=1))
        refined_feature = self.boundary_refinement(refined_feature, boundary_logits)

        return {
            "logits": self.classifier(refined_feature),
            # deep supervision reads the pre-refinement context: a shorter path
            # than the main head, which is the point of deep supervision
            "aux_logits": self.auxiliary_classifier(context_feature),
            "boundary_logits": boundary_logits,
        }


__all__ = [
    "FullResolutionTail",
    "ContextGuidedDetailGate",
    "BoundaryResidualRefinement",
]

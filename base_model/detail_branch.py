"""Full-resolution detail branch and shallow skip injection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiLU(nn.Module):
    """SiLU activation used by the detail branch."""

    def forward(self, x):
        return F.silu(x, inplace=True)


def _group_count(channels, preferred_groups=8):
    groups = min(int(preferred_groups), int(channels))
    while channels % groups != 0:
        groups -= 1
    return max(groups, 1)


class ConvNormAct(nn.Module):
    """2D convolution + GroupNorm (+ SiLU)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 groups=1, activate=True):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(int(in_channels), int(out_channels), kernel_size=kernel_size,
                      stride=stride, padding=padding, groups=groups, bias=False),
            nn.GroupNorm(_group_count(out_channels), int(out_channels)),
        ]
        if activate:
            layers.append(SiLU())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class LargeKernelDetailBlock(nn.Module):
    """7x7 depthwise residual block with a small layer scale."""

    def __init__(self, channels, kernel_size=7, bottleneck_ratio=0.5):
        super().__init__()
        channels = int(channels)
        hidden = max(int(channels * bottleneck_ratio), 8)
        self.pw_down = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.norm_down = nn.GroupNorm(_group_count(hidden), hidden)
        self.dw = nn.Conv2d(hidden, hidden, kernel_size,
                            padding=kernel_size // 2, groups=hidden, bias=False)
        self.norm_dw = nn.GroupNorm(_group_count(hidden), hidden)
        self.pw_up = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.norm_up = nn.GroupNorm(_group_count(channels), channels)
        self.activation = nn.GELU()
        self.layer_scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x):
        residual = x
        out = self.pw_down(x)
        out = self.norm_down(out)
        out = self.dw(out)
        out = self.norm_dw(out)
        out = self.activation(out)
        out = self.pw_up(out)
        out = self.norm_up(out)
        return residual + self.layer_scale * out


class FullResolutionDetailBranch(nn.Module):
    """Spectral-spatial full-resolution detail refinement branch."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        out_channels = int(out_channels)
        self.out_channels = out_channels
        self.spectral_projection = ConvNormAct(in_channels, out_channels, kernel_size=1)
        self.spatial_blocks = nn.Sequential(
            LargeKernelDetailBlock(out_channels),
            LargeKernelDetailBlock(out_channels),
        )
        self.high_frequency_encoder = nn.Sequential(
            ConvNormAct(out_channels, out_channels, kernel_size=3, groups=out_channels),
            ConvNormAct(out_channels, out_channels, kernel_size=1),
        )
        self.fusion = ConvNormAct(out_channels * 2, out_channels, kernel_size=3)
        self.refinement = LargeKernelDetailBlock(out_channels)

    def forward(self, x):
        projected = self.spectral_projection(x)
        spatial_feature = self.spatial_blocks(projected)
        low_frequency = F.avg_pool2d(projected, kernel_size=3, stride=1, padding=1)
        high_frequency = self.high_frequency_encoder(projected - low_frequency)
        fused = self.fusion(torch.cat((spatial_feature, high_frequency), dim=1))
        return self.refinement(fused)


class DetailInjection(nn.Module):
    """Project detail features to the first encoder scale."""

    def __init__(self, detail_channels, trunk_channels):
        super().__init__()
        self.projection = ConvNormAct(detail_channels, trunk_channels,
                                      kernel_size=3, stride=2, activate=False)
        self.reset_injection()

    def reset_injection(self):
        conv = self.projection.block[0]
        nn.init.zeros_(conv.weight)

    def forward(self, x):
        return self.projection(x)


def reset_detail_injections(module):
    """Restore zero-initialized detail injections."""
    for submodule in module.modules():
        if isinstance(submodule, DetailInjection):
            submodule.reset_injection()

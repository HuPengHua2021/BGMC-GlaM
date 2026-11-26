"""Axial strip gating for elongated glacier structures."""

import torch
import torch.nn as nn


class FullAxialStrip(nn.Module):
    """Depthwise strips spanning the whole row and column: global axial context at
    convolution cost. The spanning kernel must be odd to preserve the resolution."""

    def __init__(self, channels, resolution, reduction=8):
        super().__init__()
        channels = int(channels)
        resolution = int(resolution)
        if channels <= 0 or resolution <= 0:
            raise ValueError("channels and resolution must be positive.")
        hidden = max(channels // max(int(reduction), 1), 8)
        kernel = 2 * (resolution // 2) + 1
        padding = resolution // 2
        self.horizontal = nn.Conv2d(
            channels, channels, (1, kernel), padding=(0, padding),
            groups=channels, bias=False,
        )
        self.vertical = nn.Conv2d(
            channels, channels, (kernel, 1), padding=(padding, 0),
            groups=channels, bias=False,
        )
        self.project = nn.Conv2d(channels, hidden, kernel_size=1)
        self.attend = nn.Conv2d(hidden, channels, kernel_size=1)
        self.reset_gate()

    def reset_gate(self):
        nn.init.zeros_(self.attend.weight)
        nn.init.zeros_(self.attend.bias)

    def forward(self, x):
        aggregated = self.horizontal(x) + self.vertical(x)
        gate = 1.0 + torch.tanh(self.attend(self.project(aggregated)))
        return x * gate


def reset_strip_gates(module):
    for block in module.modules():
        if isinstance(block, FullAxialStrip):
            block.reset_gate()

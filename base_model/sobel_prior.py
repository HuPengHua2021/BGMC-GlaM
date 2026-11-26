"""Fixed Sobel gradients and residual structure gating."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Scale Sobel kernels by 1/4 to keep the edge response near the feature scale.
_SOBEL_X = (
    (-1.0, 0.0, 1.0),
    (-2.0, 0.0, 2.0),
    (-1.0, 0.0, 1.0),
)
_SOBEL_Y = (
    (-1.0, -2.0, -1.0),
    (0.0, 0.0, 0.0),
    (1.0, 2.0, 1.0),
)


class SobelStructureBlock(nn.Module):
    """``x * (1 + tanh(attend(project(|grad x|))))`` with fixed Sobel kernels."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        channels = int(channels)
        if channels <= 0:
            raise ValueError("channels must be positive.")
        hidden = max(channels // max(int(reduction), 1), 8)
        self.channels = channels

        kernels = []
        for kernel in (_SOBEL_X, _SOBEL_Y):
            weights = torch.tensor(kernel, dtype=torch.float32) / 4.0
            kernels.append(weights.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.register_buffer("sobel_x", kernels[0], persistent=False)
        self.register_buffer("sobel_y", kernels[1], persistent=False)

        self.project = nn.Conv2d(channels, hidden, kernel_size=1)
        self.attend = nn.Conv2d(hidden, channels, kernel_size=1)
        self.reset_gate()

    def reset_gate(self):
        """Zero the gate so the block starts as an exact identity."""
        nn.init.zeros_(self.attend.weight)
        nn.init.zeros_(self.attend.bias)

    def edge_magnitude(self, x):
        dtype = x.dtype
        # Replicate padding prevents artificial gradients at patch edges.
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gradient_x = F.conv2d(padded, self.sobel_x.to(dtype), groups=self.channels)
        gradient_y = F.conv2d(padded, self.sobel_y.to(dtype), groups=self.channels)
        return torch.sqrt(gradient_x * gradient_x + gradient_y * gradient_y + 1e-10)

    def forward(self, x):
        edge = self.edge_magnitude(x)
        gate = 1.0 + torch.tanh(self.attend(self.project(edge)))
        return x * gate


def reset_sobel_gates(module):
    """Restore the identity initialization after model-wide initialization."""
    for submodule in module.modules():
        if isinstance(submodule, SobelStructureBlock):
            submodule.reset_gate()


def fixed_edge_gradient(x):
    """Return horizontal and vertical Sobel gradients with replicate padding."""
    channels = int(x.shape[1])
    kernels = []
    for kernel in (_SOBEL_X, _SOBEL_Y):
        weights = torch.tensor(kernel, dtype=torch.float32) / 4.0
        kernels.append(weights.view(1, 1, 3, 3).repeat(channels, 1, 1, 1).to(
            device=x.device, dtype=x.dtype))
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return torch.cat((F.conv2d(padded, kernels[0], groups=channels),
                      F.conv2d(padded, kernels[1], groups=channels)), dim=1)

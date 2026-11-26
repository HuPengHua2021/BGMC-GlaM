"""Frequency-Guided Cross-Scale Alignment."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sobel_prior import fixed_edge_gradient


def _hamming_window_2d(height, width):
    window_h = torch.hamming_window(int(height), periodic=False, dtype=torch.float32)
    window_w = torch.hamming_window(int(width), periodic=False, dtype=torch.float32)
    return window_h.unsqueeze(1) * window_w.unsqueeze(0)


_BASE_GRID_CACHE = {}
_BASE_GRID_CACHE_LIMIT = 64


def _base_grid(output_height, output_width, height, width, scale_factor, dtype, device):
    """Cache normalized sampling grids by shape, dtype and device."""
    key = (
        int(output_height),
        int(output_width),
        int(height),
        int(width),
        int(scale_factor),
        dtype,
        str(device),
    )
    cached = _BASE_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    x_base = (torch.arange(output_width, device=device, dtype=dtype) + 0.5) / scale_factor - 0.5
    y_base = (torch.arange(output_height, device=device, dtype=dtype) + 0.5) / scale_factor - 0.5
    yy, xx = torch.meshgrid(y_base, x_base, indexing="ij")
    xx = xx / max(width - 1, 1) * 2.0 - 1.0
    yy = yy / max(height - 1, 1) * 2.0 - 1.0
    grid = torch.stack((xx, yy), dim=-1).contiguous()

    if len(_BASE_GRID_CACHE) >= _BASE_GRID_CACHE_LIMIT:
        _BASE_GRID_CACHE.clear()
    _BASE_GRID_CACHE[key] = grid
    return grid


def _carafe(feature, mask, kernel_size, group=1, scale_factor=1, offset_chunk=5):
    """Reassemble features with dynamic kernels and chunked sampling."""
    batch_size, channels, height, width = feature.shape
    kernel_size = int(kernel_size)
    group = int(group)
    scale_factor = int(scale_factor)
    offset_chunk = max(1, int(offset_chunk))

    if channels % group != 0:
        raise ValueError("FreqFusion input channels must be divisible by group.")

    output_height = height * scale_factor
    output_width = width * scale_factor
    kernel_elements = kernel_size * kernel_size
    if mask.shape[1] != group * kernel_elements:
        raise ValueError("FreqFusion mask channels do not match its kernel.")
    if mask.shape[-2:] != (output_height, output_width):
        raise ValueError("FreqFusion mask resolution does not match the requested output scale.")

    mask = mask.view(batch_size, group, kernel_elements, output_height, output_width)
    mask = mask / mask.sum(dim=2, keepdim=True).clamp_min(1e-6)

    device = feature.device
    dtype = feature.dtype
    base_grid = _base_grid(
        output_height, output_width, height, width, scale_factor, dtype, device
    )

    radius = kernel_size // 2
    indices = torch.arange(kernel_elements, device=device, dtype=torch.long)
    offset_y = torch.div(indices, kernel_size, rounding_mode="floor") - radius
    offset_x = indices % kernel_size - radius
    offsets = torch.stack(
        (
            offset_x.to(dtype=dtype) * 2.0 / max(width - 1, 1),
            offset_y.to(dtype=dtype) * 2.0 / max(height - 1, 1),
        ),
        dim=-1,
    ).view(1, 1, kernel_elements, 2)

    channels_per_group = channels // group
    outputs = []
    for group_index in range(group):
        group_feature = feature[:, group_index * channels_per_group:(group_index + 1) * channels_per_group]
        group_output = None
        for start in range(0, kernel_elements, offset_chunk):
            end = min(start + offset_chunk, kernel_elements)
            chunk_size = end - start
            grid = base_grid.unsqueeze(2) + offsets[:, :, start:end]
            grid = grid.permute(0, 2, 1, 3).reshape(output_height, chunk_size * output_width, 2)
            grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
            sampled = F.grid_sample(
                group_feature,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            # (B, Cg, H, chunk, W): keep the big tensor layout, move only the weight.
            sampled = sampled.view(batch_size, channels_per_group, output_height, chunk_size, output_width)
            weight = mask[:, group_index, start:end].permute(0, 2, 1, 3).unsqueeze(1)
            chunk_output = (sampled * weight).sum(dim=3)
            group_output = chunk_output if group_output is None else group_output + chunk_output
        outputs.append(group_output)
    return torch.cat(outputs, dim=1)


def _tap_directions(kernel_size):
    """Return a fixed (k², 2) table of unit directions from the kernel center.

        The center tap uses the zero vector. Register the table as a
        non-persistent buffer so it follows the module across devices and
        stays out of state_dict, preserving strict checkpoint compatibility.

        Scaling the offsets by the kernel radius is redundant because the
        scale cancels during normalization.
        """

    half = int(kernel_size) // 2
    rows = []
    for index in range(int(kernel_size) ** 2):
        offset_y = index // int(kernel_size) - half
        offset_x = index % int(kernel_size) - half
        norm = max((offset_x ** 2 + offset_y ** 2) ** 0.5, 1e-6)      # The center tap (0, 0) maps to zero.
        rows.append((offset_x / norm, offset_y / norm))
    return torch.tensor(rows, dtype=torch.float32)


class FreqFusion(nn.Module):
    """Frequency-Guided Cross-Scale Alignment of an adjacent low/high-resolution pair."""

    def __init__(self, hr_channels, lr_channels, compressed_channels):
        super().__init__()
        self.lowpass_kernel = 5
        self.highpass_kernel = 3
        self.up_group = 1
        self.hr_channel_compressor = nn.Conv2d(hr_channels, compressed_channels, kernel_size=1)
        self.lr_channel_compressor = nn.Conv2d(lr_channels, compressed_channels, kernel_size=1)
        self.content_encoder = nn.Conv2d(compressed_channels, 25, kernel_size=3, padding=1)
        self.content_encoder_high = nn.Conv2d(compressed_channels, 9, kernel_size=3, padding=1)

        low_window = _hamming_window_2d(self.lowpass_kernel, self.lowpass_kernel)
        high_window = _hamming_window_2d(self.highpass_kernel, self.highpass_kernel)
        self.register_buffer("hamming_lowpass", low_window.unsqueeze(0).unsqueeze(0))
        self.register_buffer("hamming_highpass", high_window.unsqueeze(0).unsqueeze(0))
        self.register_buffer("tap_directions_low", _tap_directions(self.lowpass_kernel), persistent=False)
        self.register_buffer("tap_directions_high", _tap_directions(self.highpass_kernel), persistent=False)
        self.boundary_gamma = nn.Parameter(torch.zeros(2))
        self.reset_frequency_parameters()

    def boundary_prior_map(self, feature, kernel_size):
        """Return the tap-wise directional bias before kernel softmax."""
        gradient = fixed_edge_gradient(feature.mean(dim=1, keepdim=True))     # (B,2,H,W)
        magnitude = torch.sqrt(gradient.pow(2).sum(dim=1, keepdim=True) + 1e-10)
        unit_gradient = gradient / magnitude                                  # (B, 2, H, W) unit vectors
        # Normalize edge strength independently for each image.
        strength = (magnitude
                    / (magnitude.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
                    ).clamp(max=3.0)                                          # (B, 1, H, W), in [0, 3]

        table = (self.tap_directions_low
                 if int(kernel_size) == self.lowpass_kernel else self.tap_directions_high)
        cosine = torch.einsum("ij,bjhw->bihw", table.to(dtype=feature.dtype), unit_gradient)
        return -(strength * cosine.pow(2))

    def reset_frequency_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.content_encoder.weight, mean=0.0, std=0.001)
        nn.init.normal_(self.content_encoder_high.weight, mean=0.0, std=0.001)

    def _normalize_kernel(self, mask, kernel_size, hamming_window):
        batch, channels, height, width = mask.shape
        elements = int(kernel_size) ** 2
        if channels % elements != 0:
            raise ValueError("Dynamic-kernel channels do not match kernel_size.")
        groups = channels // elements
        mask = mask.view(batch, groups, elements, height, width)
        mask = F.softmax(mask, dim=2)
        mask = mask.view(batch, groups, int(kernel_size), int(kernel_size), height, width)
        mask = mask.permute(0, 1, 4, 5, 2, 3)
        window = hamming_window.to(device=mask.device, dtype=mask.dtype)
        mask = mask * window
        mask = mask / mask.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        mask = mask.reshape(batch, groups, height, width, elements)
        return mask.permute(0, 1, 4, 2, 3).reshape(batch, channels, height, width).contiguous()

    def forward(self, hr_feature, lr_feature):
        expected = (lr_feature.shape[-2] * 2, lr_feature.shape[-1] * 2)
        if hr_feature.shape[-2:] != expected:
            raise ValueError(
                "FreqFusion only supports adjacent 2x scales: hr={}, lr={}.".format(
                    tuple(hr_feature.shape[-2:]), tuple(lr_feature.shape[-2:])
                )
            )
        target_size = hr_feature.shape[-2:]
        compressed_hr = self.hr_channel_compressor(hr_feature)
        compressed_lr = self.lr_channel_compressor(lr_feature)

        prior_hr = self.boundary_prior_map(compressed_hr, self.lowpass_kernel)
        prior_lr = self.boundary_prior_map(compressed_lr, self.lowpass_kernel)
        high_prior_hr = self.boundary_prior_map(compressed_hr, self.highpass_kernel)
        high_prior_lr = self.boundary_prior_map(compressed_lr, self.highpass_kernel)

        high_mask_hr = self.content_encoder_high(compressed_hr) + self.boundary_gamma[1] * high_prior_hr
        high_mask_initial = self._normalize_kernel(high_mask_hr, self.highpass_kernel, self.hamming_highpass)
        compressed_hr = compressed_hr * 2.0 - _carafe(
            compressed_hr, high_mask_initial, self.highpass_kernel, self.up_group, 1
        )

        low_mask_hr = self.content_encoder(compressed_hr) + self.boundary_gamma[0] * prior_hr
        low_mask_initial = self._normalize_kernel(low_mask_hr, self.lowpass_kernel, self.hamming_lowpass)
        low_mask_from_lr = self.content_encoder(compressed_lr) + self.boundary_gamma[0] * prior_lr
        low_mask_lr = _carafe(low_mask_from_lr, low_mask_initial,
                              self.lowpass_kernel, self.up_group, 2)
        if low_mask_lr.shape[-2:] != target_size:
            raise RuntimeError("Low-pass dynamic mask has an unexpected resolution.")
        low_mask = self._normalize_kernel(low_mask_hr + low_mask_lr, self.lowpass_kernel, self.hamming_lowpass)

        high_mask_from_lr = self.content_encoder_high(compressed_lr) + self.boundary_gamma[1] * high_prior_lr
        high_mask_lr = _carafe(high_mask_from_lr, low_mask, self.lowpass_kernel, self.up_group, 2)
        if high_mask_lr.shape[-2:] != target_size:
            raise RuntimeError("High-pass dynamic mask has an unexpected resolution.")
        high_mask = self._normalize_kernel(
            high_mask_hr + high_mask_lr, self.highpass_kernel, self.hamming_highpass
        )

        upsampled_lr = _carafe(lr_feature, low_mask, self.lowpass_kernel, self.up_group, 2)
        if upsampled_lr.shape[-2:] != target_size:
            raise RuntimeError("FreqFusion output has an unexpected resolution.")

        high_frequency = hr_feature - _carafe(hr_feature, high_mask, self.highpass_kernel, self.up_group, 1)
        hr_feature = hr_feature + high_frequency
        return hr_feature, upsampled_lr


__all__ = ["FreqFusion"]

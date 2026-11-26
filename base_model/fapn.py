"""Feature pyramid with FGCA at the two deeper merges."""

import torch.nn as nn
import torch.nn.functional as F

from .freq_fusion import FreqFusion


class FSM(nn.Module):
    """Channel-wise feature selection."""

    def __init__(self, channels, reduction=1):
        super().__init__()
        hidden = max(int(channels) // int(reduction), 1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(int(channels), hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, int(channels), kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.gap(x))


class ChannelAlign(nn.Module):
    """Align pyramid channels using a 1x1 projection."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(int(in_channels), int(out_channels), kernel_size=1),
            nn.BatchNorm2d(int(out_channels)),
        )

    def forward(self, x):
        return self.block(x)


class SeparableConv2d(nn.Module):
    """Depthwise spatial convolution followed by pointwise projection."""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            int(in_channels),
            int(in_channels),
            kernel_size=kernel_size,
            padding=padding,
            groups=int(in_channels),
            bias=bool(bias),
        )
        self.pointwise = nn.Conv2d(
            int(in_channels), int(out_channels), kernel_size=1, bias=bool(bias)
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class PyramidRefinement(nn.Module):
    def __init__(self, channels, separable=False):
        super().__init__()
        self.selection = FSM(channels)
        self.smoothing = (
            SeparableConv2d(channels, channels)
            if separable
            else nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.smoothing(self.selection(x))


class FAPN(nn.Module):
    """The 1/2-scale merge uses bilinear alignment."""

    def __init__(self, in_channels, out_channels=128, compressed_channels=24):
        super().__init__()
        in_channels = tuple(int(value) for value in in_channels)
        if len(in_channels) != 4:
            raise ValueError("FAPN requires four input channel values.")
        out_channels = int(out_channels)
        compressed_channels = min(int(compressed_channels), out_channels)
        self.align = nn.ModuleList(
            [ChannelAlign(value, out_channels) for value in in_channels]
        )
        self.up_4_to_3 = FreqFusion(
            out_channels, out_channels, compressed_channels=compressed_channels,
        )
        self.up_3_to_2 = FreqFusion(
            out_channels, out_channels, compressed_channels=compressed_channels,
        )
        self.refine3 = PyramidRefinement(out_channels)
        self.refine2 = PyramidRefinement(out_channels)
        self.refine1 = PyramidRefinement(out_channels, separable=True)

    def _merge(self, fusion, high_feature, low_feature):
        enhanced_high, upsampled_low = fusion(high_feature, low_feature)
        return enhanced_high + upsampled_low

    def _merge_bilinear(self, high_feature, low_feature):
        upsampled_low = F.interpolate(
            low_feature,
            size=high_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return high_feature + upsampled_low

    def forward(self, features):
        if len(features) != 4:
            raise ValueError("FAPN expects four encoder features.")
        a1, a2, a3, a4 = [
            layer(feature) for layer, feature in zip(self.align, features)
        ]
        p3 = self.refine3(self._merge(self.up_4_to_3, a3, a4))
        p2 = self.refine2(self._merge(self.up_3_to_2, a2, p3))
        return self.refine1(self._merge_bilinear(a1, p2))


__all__ = ["FSM", "ChannelAlign", "SeparableConv2d", "PyramidRefinement", "FAPN"]

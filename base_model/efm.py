"""Lightweight edge-guided feature modulation for the four Swin stages."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ECAttention(nn.Module):
    """Efficient channel attention."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        kernel_size = int(abs((math.log2(float(channels)) + b) / gamma))
        kernel_size = max(kernel_size if kernel_size % 2 else kernel_size + 1, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x):
        weight = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        weight = torch.sigmoid(self.conv(weight))
        weight = weight.transpose(-1, -2).unsqueeze(-1)
        return x * weight


class EdgeFeatureGenerator(nn.Module):
    """Generate one 1/2-resolution edge cue from the first Swin stage."""

    def __init__(self, channels):
        super().__init__()
        channels = int(channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, feature):
        return self.block(feature)


class EFM(nn.Module):
    """Edge modulation followed by spatial and channel refinement."""

    def __init__(self, channels, edge_channels):
        super().__init__()
        channels = int(channels)
        self.edge_projection = nn.Conv2d(int(edge_channels), channels, kernel_size=1)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.attention = ECAttention(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, feature, edge_feature):
        edge = self.edge_projection(edge_feature)
        if edge.shape[-2:] != feature.shape[-2:]:
            # Only downsampling is performed here. EFM contains no upward path.
            edge = F.adaptive_avg_pool2d(edge, feature.shape[-2:])
        feature = feature * torch.sigmoid(edge) + feature
        feature = self.conv3(feature)
        feature = self.attention(feature)
        return self.conv1(feature)


class EFMEncoder(nn.Module):
    """Refine four encoder stages using one high-resolution edge cue."""

    def __init__(self, channels):
        super().__init__()
        channels = tuple(int(value) for value in channels)
        if len(channels) != 4:
            raise ValueError("EFMEncoder requires four channel values.")
        self.edge_generator = EdgeFeatureGenerator(channels[0])
        self.refiners = nn.ModuleList(
            [EFM(value, channels[0]) for value in channels]
        )

    def forward(self, features):
        if len(features) != 4:
            raise ValueError("EFMEncoder expects four encoder features.")
        edge_feature = self.edge_generator(features[0])
        refined = [
            refiner(feature, edge_feature)
            for refiner, feature in zip(self.refiners, features)
        ]
        return refined, edge_feature


__all__ = ["ECAttention", "EdgeFeatureGenerator", "EFM", "EFMEncoder"]

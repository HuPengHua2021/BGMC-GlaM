"""Same-resolution adaptive spatial feature fusion."""

import torch
import torch.nn as nn

from .fapn import SeparableConv2d


class ASFF(nn.Module):
    """Fuse semantic, first-stage detail and edge features at 1/2 scale."""

    def __init__(
        self,
        semantic_channels,
        detail_channels,
        edge_channels,
        out_channels,
    ):
        super().__init__()
        out_channels = int(out_channels)
        self.semantic_projection = nn.Conv2d(
            int(semantic_channels), out_channels, kernel_size=1
        )
        self.detail_projection = nn.Conv2d(
            int(detail_channels), out_channels, kernel_size=1
        )
        self.edge_projection = nn.Conv2d(
            int(edge_channels), out_channels, kernel_size=1
        )
        self.weight_conv = nn.Conv2d(out_channels * 3, 3, kernel_size=1)
        self.output_conv = SeparableConv2d(out_channels, out_channels)

    def forward(self, semantic, detail, edge):
        semantic = self.semantic_projection(semantic)
        detail = self.detail_projection(detail)
        edge = self.edge_projection(edge)
        if not (semantic.shape == detail.shape == edge.shape):
            raise ValueError("ASFF inputs must have the same shape.")

        weights = torch.softmax(
            self.weight_conv(torch.cat((semantic, detail, edge), dim=1)), dim=1
        )
        output = (
            weights[:, 0:1] * semantic
            + weights[:, 1:2] * detail
            + weights[:, 2:3] * edge
        )
        return self.output_conv(output)


__all__ = ["ASFF"]

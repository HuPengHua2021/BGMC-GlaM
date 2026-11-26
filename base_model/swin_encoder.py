"""Four-stage hierarchical Swin encoder for glacier segmentation."""

import torch.nn as nn

from .strip_attention import FullAxialStrip
from .sobel_prior import SobelStructureBlock
from .swin_transformer import BasicLayer, PatchMerging


class SwinPatchEmbed(nn.Module):
    """Overlapping stride-2 embedding that preserves a 1/2-scale first stage."""

    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.projection = nn.Conv2d(
            int(in_channels), int(embed_dim), kernel_size=3, stride=2, padding=1
        )
        self.norm = nn.LayerNorm(int(embed_dim))

    def forward(self, x):
        x = self.projection(x)
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2).contiguous()
        return self.norm(x), height, width


class SwinEncoder(nn.Module):
    """Swin hierarchy producing features at 1/2, 1/4, 1/8 and 1/16."""

    def __init__(self, in_channels, image_size):
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.window_size = 8
        depths = (2, 4, 6, 4)
        channels = (32, 64, 128, 256)
        heads = (1, 2, 4, 8)
        mlp_ratio = 4.0
        resolutions = tuple(
            (self.image_size // scale, self.image_size // scale)
            for scale in (2, 4, 8, 16)
        )
        self.channels = channels
        self.resolutions = resolutions
        self.patch_embed = SwinPatchEmbed(self.in_channels, channels[0])
        self.stage1 = self._make_stage(channels[0], resolutions[0], depths[0], heads[0], mlp_ratio)
        self.merge1 = PatchMerging(resolutions[0], channels[0], channels[1])
        self.stage2 = self._make_stage(channels[1], resolutions[1], depths[1], heads[1], mlp_ratio)
        self.merge2 = PatchMerging(resolutions[1], channels[1], channels[2])
        self.stage3 = self._make_stage(channels[2], resolutions[2], depths[2], heads[2], mlp_ratio)
        self.merge3 = PatchMerging(resolutions[2], channels[2], channels[3])
        self.stage4 = self._make_stage(channels[3], resolutions[3], depths[3], heads[3], mlp_ratio)

        # Refine the first three skip features at their original resolutions.
        self.strip_blocks = nn.ModuleList(
            FullAxialStrip(channels[index], resolutions[index][0]) for index in range(3)
        )
        self.sobel_blocks = nn.ModuleList(
            SobelStructureBlock(channels[index]) for index in range(3)
        )

    def _stage_gate(self, index, feature):
        return self.sobel_blocks[index](self.strip_blocks[index](feature))

    def _make_stage(self, channels, resolution, depth, heads, mlp_ratio):
        return BasicLayer(
            dim=channels,
            input_resolution=resolution,
            depth=depth,
            num_heads=heads,
            window_size=min(self.window_size, min(resolution)),
            mlp_ratio=float(mlp_ratio),
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            start_with_shift=False,
        )

    @staticmethod
    def _to_feature_map(tokens, resolution):
        batch, token_count, channels = tokens.shape
        height, width = resolution
        if token_count != height * width:
            raise ValueError("Swin token count does not match the configured resolution.")
        return tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("SwinEncoder expects input shape (B, {}, H, W).".format(self.in_channels))
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                "SwinEncoder expects spatial size ({0}, {0}), got {1}.".format(
                    self.image_size, tuple(x.shape[-2:])
                )
            )

        tokens, height, width = self.patch_embed(x)
        if (height, width) != self.resolutions[0]:
            raise ValueError("Patch embedding produced an unexpected spatial resolution.")

        tokens = self.stage1(tokens)
        feature1 = self._stage_gate(0, self._to_feature_map(tokens, self.resolutions[0]))
        tokens = self.merge1(tokens)
        tokens = self.stage2(tokens)
        feature2 = self._stage_gate(1, self._to_feature_map(tokens, self.resolutions[1]))
        tokens = self.merge2(tokens)
        tokens = self.stage3(tokens)
        feature3 = self._stage_gate(2, self._to_feature_map(tokens, self.resolutions[2]))
        tokens = self.merge3(tokens)
        tokens = self.stage4(tokens)
        feature4 = self._to_feature_map(tokens, self.resolutions[3])
        return [feature1, feature2, feature3, feature4]


__all__ = ["SwinEncoder"]

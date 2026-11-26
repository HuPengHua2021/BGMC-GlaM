"""BGMC-GlaM glacier segmentation model."""

import torch
from torch import nn

from .asff import ASFF
from .detail_branch import DetailInjection, FullResolutionDetailBranch, reset_detail_injections
from .efm import EFMEncoder
from .fapn import FAPN
from .freq_fusion import FreqFusion
from .full_res_tail import FullResolutionTail
from .sobel_prior import reset_sobel_gates
from .strip_attention import FullAxialStrip, reset_strip_gates
from .swin_encoder import SwinEncoder


MODEL_NAME = "BGMC-GlaM"
PATCH_SIZE = 256


class BGMCGlaM(nn.Module):
    """The paper's fixed 10-channel network with segmentation and boundary heads."""

    def __init__(self):
        super().__init__()
        self.in_channels = 10
        self.image_size = PATCH_SIZE
        decoder_channels = 128
        detail_channels = 32

        self.backbone = SwinEncoder(in_channels=self.in_channels, image_size=self.image_size)
        encoder_channels = self.backbone.channels
        self.detail_branch = FullResolutionDetailBranch(self.in_channels, detail_channels)
        self.detail_injection = DetailInjection(detail_channels, encoder_channels[0])
        self.efm = EFMEncoder(encoder_channels)
        self.decoder = FAPN(encoder_channels, out_channels=decoder_channels)
        self.asff = ASFF(
            semantic_channels=decoder_channels,
            detail_channels=encoder_channels[0],
            edge_channels=encoder_channels[0],
            out_channels=decoder_channels,
        )
        self.strip_decoder_block = FullAxialStrip(decoder_channels, self.image_size // 2)
        self.full_res_tail = FullResolutionTail(
            decoder_channels=decoder_channels,
            detail_channels=detail_channels,
            tail_channels=detail_channels,
            num_classes=2,
        )

        self._initialize_spatial_layers()
        for module in self.modules():
            if isinstance(module, FreqFusion):
                module.reset_frequency_parameters()
        reset_strip_gates(self)
        reset_sobel_gates(self)
        reset_detail_injections(self)

    def _initialize_spatial_layers(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (self.in_channels, self.image_size, self.image_size):
            raise ValueError("BGMC-GlaM expects inputs with shape (B, 10, 256, 256).")

        encoder_features = self.backbone(image)
        detail_full = self.detail_branch(image)
        encoder_features[0] = encoder_features[0] + self.detail_injection(detail_full)
        refined_features, edge_feature = self.efm(encoder_features)
        semantic_feature = self.decoder(refined_features)
        fused_feature = self.asff(semantic_feature, refined_features[0], edge_feature)
        fused_feature = self.strip_decoder_block(fused_feature)
        return self.full_res_tail(fused_feature, detail_full, image.shape[-2:])


def build_glacier_model():
    return BGMCGlaM()


def load_model_weights(model, checkpoint):
    """Load the fixed architecture's checkpoint or a standalone state dict."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a BGMC-GlaM checkpoint or state dict.")
    model_name = checkpoint.get("model_name")
    if model_name is not None and model_name != MODEL_NAME:
        raise ValueError(f"Expected a {MODEL_NAME} checkpoint, got {model_name!r}.")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(value) for value in state.values()):
        raise TypeError("The checkpoint does not contain a valid model state dict.")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(f"Weights do not match the fixed {MODEL_NAME} architecture:\n{error}") from error

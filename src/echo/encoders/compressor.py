"""Causal convolutional compressor: video (B, T, *space, C) <-> tokens (B, T', *space', D), 2D or 3D space."""

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from echo.encoders.layers import (
    CausalConv,
    ResidualUnit,
    ResidualUnitDiffChan,
    SpatialDownsample2x,
    SpatialUpsample2x,
    TimeDownsample2x,
    TimeUpsample2x,
)


@dataclass
class CompressorConfig:
    channels: int = 1                    # input/output channels (set automatically from the data)
    image_size: tuple[int, ...] = (128, 128)   # (H, W) or (X, Y, Z): sets the number of spatial dims
    token_dim: int = 32                  # channels of the latent tokens
    init_dim: int = 32
    max_dim: int = 512
    layers: list[Any] = field(default_factory=lambda: [
        "compress_space", "residual", "compress_space", "residual",
        "compress_space", "residual", "compress_space", "residual", "compress_time",
    ])
    input_conv_kernel_size: int = 3
    output_conv_kernel_size: int = 3
    residual_conv_kernel_size: int = 3
    num_groups: int = 16
    pad_mode: str = "circular"           # spatial padding: "circular" (periodic) or "constant"


class Compressor(nn.Module):
    """Stack of residual units with 2x spatial / temporal down-sampling (and the mirrored decoder).

    `layers` entries: "residual", "compress_space", "compress_time" (channels double, capped at
    `max_dim`), or the "_c" variants / "residual_c" that keep or set channels explicitly,
    e.g. ["compress_space", 128].
    """

    def __init__(self, cfg: CompressorConfig):
        super().__init__()
        self.cfg = cfg
        k_res = cfg.residual_conv_kernel_size
        d = self.spatial_dims = len(cfg.image_size)
        if d not in (2, 3):
            raise ValueError(f"image_size={cfg.image_size}: only 2D and 3D fields are supported")
        res = dict(num_groups=cfg.num_groups, pad_mode=cfg.pad_mode, spatial_dims=d)

        self.conv_in = CausalConv(cfg.channels, cfg.init_dim, cfg.input_conv_kernel_size, cfg.pad_mode, d)
        self.conv_out = CausalConv(cfg.init_dim, cfg.channels, cfg.output_conv_kernel_size, cfg.pad_mode, d,
                                   time_stacked=True)
        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()

        dim = cfg.init_dim
        self.time_factor = self.space_factor = 1
        for layer in cfg.layers:
            kind, *args = (layer,) if isinstance(layer, str) else list(layer)
            dim_out = dim
            if kind in ("residual_c", "compress_space", "compress_time"):
                dim_out = min(args[0] if args else dim * 2, cfg.max_dim)

            if kind == "residual":
                enc, dec = ResidualUnit(dim, k_res, **res), ResidualUnit(dim, k_res, **res)
            elif kind == "residual_c":
                enc = ResidualUnitDiffChan(dim, dim_out, k_res, **res)
                dec = ResidualUnitDiffChan(dim_out, dim, k_res, **res)
            elif kind in ("compress_space", "compress_space_c"):
                enc = SpatialDownsample2x(dim, dim_out, pad_mode=cfg.pad_mode, spatial_dims=d)
                dec = SpatialUpsample2x(dim_out, dim, spatial_dims=d)
                self.space_factor *= 2
            elif kind in ("compress_time", "compress_time_c"):
                enc = TimeDownsample2x(dim, dim_out)
                dec = TimeUpsample2x(dim_out, dim)
                self.time_factor *= 2
            else:
                raise ValueError(f"Unknown layer type '{kind}'")
            self.encoder_layers.append(enc)
            self.decoder_layers.insert(0, dec)
            dim = dim_out

        # bottleneck to / from the token dimension (no normalisation on the decoder side)
        self.encoder_layers.append(ResidualUnitDiffChan(dim, cfg.token_dim, k_res, **res))
        self.decoder_layers.insert(0, ResidualUnitDiffChan(cfg.token_dim, dim, k_res, **{**res, "num_groups": 0}))

    def latent_shape(self, num_frames: int) -> tuple[int, ...]:
        """(T', *space') of the tokens produced for a video of `num_frames` frames."""
        t = num_frames
        for _ in range(int(math.log2(self.time_factor))):
            t = (t + 1) // 2
        return (t, *(s // self.space_factor for s in self.cfg.image_size))

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """(B, T, *space, C) -> (B, T', *space', D)."""
        x = self.conv_in(video.movedim(-1, 1).contiguous())
        for layer in self.encoder_layers:
            x = layer(x)
        return x.movedim(1, -1)

    def decode(self, tokens: torch.Tensor, num_frames: int) -> torch.Tensor:
        """(B, T', *space', D) -> (B, num_frames, *space, C)."""
        x = tokens.movedim(-1, 1).contiguous()
        for layer in self.decoder_layers:
            x = layer(x)
        video = self.conv_out(x).movedim(1, -1)
        return video[(slice(None), slice(0, num_frames), *(slice(0, s) for s in self.cfg.image_size))]

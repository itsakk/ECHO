"""Spatio-temporal autoencoders mapping physical fields to compact latent videos.

Both autoencoders share one interface:
    z = ae.encode(u, coords)                  # u (B, T, *space, C) -> z (B, T', *space', D)
    u = ae.decode(z, coords, num_frames)      # back to (B, T, *space, C)

* "regular":   fields on a fixed 2D (H, W) or 3D (X, Y, Z) grid; `coords` is ignored.
* "irregular": fields on arbitrary points (meshes, sparse sensors); points are first
               interpolated onto an internal grid (ContConv layers), then compressed.
"""

from dataclasses import asdict, fields
from typing import Any

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from echo.encoders.compressor import Compressor, CompressorConfig
from echo.encoders.contconv import GridConfig, GridMaker


def _from_dict(cls, values: dict[str, Any]):
    """Instantiate a dataclass from a dict, ignoring unknown keys and converting lists to tuples."""
    names = {f.name for f in fields(cls)}
    values = {k: (tuple(v) if k in ("size", "image_size") else v) for k, v in values.items() if k in names}
    return cls(**values)


class RegularAutoencoder(nn.Module):
    type = "regular"

    def __init__(self, compressor: CompressorConfig):
        super().__init__()
        self.compressor = Compressor(compressor)

    @property
    def time_factor(self) -> int:
        return self.compressor.time_factor

    def latent_shape(self, num_frames: int):
        return self.compressor.latent_shape(num_frames)

    def encode(self, u: torch.Tensor, coords: torch.Tensor | None = None) -> torch.Tensor:
        if u.ndim == 4:  # flattened grid (B, T, H*W, C)
            u = u.unflatten(2, self.compressor.cfg.image_size)
        return self.compressor.encode(u)

    def decode(self, z: torch.Tensor, coords: torch.Tensor | None = None, num_frames: int | None = None) -> torch.Tensor:
        if num_frames is None:
            num_frames = coords.shape[1] if coords is not None else z.shape[1] * self.time_factor
        return self.compressor.decode(z, num_frames)

    def forward(self, u, coords=None, query_coords=None):
        """Reconstruction of u (B, T, *space, C)."""
        return self.decode(self.encode(u), num_frames=u.shape[1])

    def config(self) -> dict[str, Any]:
        return {"type": self.type, "compressor": asdict(self.compressor.cfg)}


class IrregularAutoencoder(nn.Module):
    type = "irregular"

    def __init__(self, grid: GridConfig, compressor: CompressorConfig):
        super().__init__()
        compressor.channels = grid.hidden_dim       # the compressor sees the grid features
        compressor.image_size = tuple(grid.size)
        self.grid = GridMaker(grid)
        self.compressor = Compressor(compressor)

    @property
    def time_factor(self) -> int:
        return self.compressor.time_factor

    def latent_shape(self, num_frames: int):
        return self.compressor.latent_shape(num_frames)

    def encode(self, u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        u, coords = u.flatten(2, -2), coords.flatten(2, -2)      # (B, T, N, C), (B, T, N, D)
        return self.compressor.encode(self.grid.encode(u, coords))

    def decode(self, z: torch.Tensor, coords: torch.Tensor, num_frames: int | None = None) -> torch.Tensor:
        space = coords.shape[2:-1]
        num_frames = num_frames or coords.shape[1]
        feats = self.compressor.decode(z, num_frames)
        if coords.shape[1] != num_frames:  # same query points for every frame
            coords = coords[:, :1].expand(-1, num_frames, *coords.shape[2:])
        u = self.grid.decode(feats, coords.flatten(2, -2))
        return u.reshape(*u.shape[:2], *space, u.shape[-1])

    def forward(self, u, coords, query_coords=None):
        """Reconstruction at `query_coords` (default: the input points)."""
        query_coords = coords if query_coords is None else query_coords
        return self.decode(self.encode(u, coords), query_coords, num_frames=u.shape[1])

    def config(self) -> dict[str, Any]:
        return {"type": self.type, "grid": asdict(self.grid.cfg), "compressor": asdict(self.compressor.cfg)}


def build_autoencoder(cfg: dict[str, Any], channels: int | None = None, image_size=None,
                      coord_bounds=None, point_features: int | None = None) -> nn.Module:
    """Build an autoencoder from a config dict {"type": ..., "compressor": {...}, "grid": {...}}.

    `channels`, `image_size`, `coord_bounds` = (min, max) per axis and `point_features` (entries after
    the coordinates), read from the data, fill the corresponding fields when they are null.
    """
    cfg = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
    comp = dict(cfg.get("compressor") or {})
    if cfg["type"] == "regular":
        comp["channels"] = comp.get("channels") or channels
        comp["image_size"] = comp.get("image_size") or image_size
        return RegularAutoencoder(_from_dict(CompressorConfig, comp))
    if cfg["type"] == "irregular":
        grid = dict(cfg.get("grid") or {})
        grid["channels"] = grid.get("channels") or channels
        if grid.get("point_features") is None:
            grid["point_features"] = point_features or 0
        if grid.get("grid_type", "euclidean") == "euclidean" and grid.get("coord_min") is None:
            if grid.get("periodic"):
                raise ValueError("Set encoder.grid.coord_min / coord_max for periodic domains (the period is hi - lo)")
            if coord_bounds is None:
                raise ValueError("Set encoder.grid.coord_min / coord_max (no coordinates in the data)")
            grid["coord_min"], grid["coord_max"] = coord_bounds
        return IrregularAutoencoder(_from_dict(GridConfig, grid), _from_dict(CompressorConfig, comp))
    raise ValueError(f"Unknown autoencoder type '{cfg['type']}' (expected 'regular' or 'irregular')")


def load_autoencoder(path: str, device: str | torch.device = "cpu", frozen: bool = True) -> nn.Module:
    """Load an autoencoder checkpoint written by `echo-train-encoder` (EMA weights when present)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_autoencoder(ckpt["model_config"])
    model.load_state_dict(ckpt.get("ema") or ckpt["model"])
    model.to(device)
    if frozen:
        model.eval().requires_grad_(False)
    return model

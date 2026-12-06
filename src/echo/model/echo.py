"""ECHO: transformer velocity field on latent videos (B, T, *space, D), 2D or 3D space."""

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from echo.model.layers import LastLayer, MLPEmbedder, SingleStreamBlock, TimestepEmbedder, rope_tables


@dataclass
class EchoConfig:
    latent_dim: int = 32                      # channels of the latent tokens (= autoencoder token_dim)
    num_params: int = 0                       # number of scalar PDE parameters used as conditioning
    embed_dim: int = 512
    depth: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0
    num_axes: int = 3                         # latent axes: time + 2 (2D fields) or time + 3 (3D fields)
    axes_dim: tuple[int, ...] | None = None   # RoPE channels per axis, sums to embed_dim / num_heads (None: auto)
    theta: float = 10000.0
    patch_size: tuple[int, ...] | None = None  # token patch per axis (None: no patching)

    def __post_init__(self):
        head_dim = self.embed_dim // self.num_heads
        if self.axes_dim is None:  # a quarter of the head for time, the rest split evenly over space
            t = head_dim // 4 // 2 * 2
            s = (head_dim - t) // (self.num_axes - 1) // 2 * 2
            self.axes_dim = (head_dim - s * (self.num_axes - 1),) + (s,) * (self.num_axes - 1)
        self.axes_dim = tuple(self.axes_dim)
        self.num_axes = len(self.axes_dim)
        self.patch_size = tuple(self.patch_size or (1,) * self.num_axes)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "EchoConfig":
        names = {f.name for f in fields(cls)}
        values = {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in values.items() if k in names}
        return cls(**values)


class Echo(nn.Module):
    def __init__(self, cfg: EchoConfig):
        super().__init__()
        head_dim = cfg.embed_dim // cfg.num_heads
        if cfg.embed_dim % cfg.num_heads:
            raise ValueError(f"embed_dim={cfg.embed_dim} must be divisible by num_heads={cfg.num_heads}")
        if sum(cfg.axes_dim) != head_dim:
            raise ValueError(f"axes_dim={cfg.axes_dim} must sum to the head dimension {head_dim}")
        self.cfg = cfg
        patch_dim = cfg.latent_dim * int(np.prod(cfg.patch_size))

        self.img_in = nn.Linear(patch_dim, cfg.embed_dim)
        self.time_in = TimestepEmbedder(cfg.embed_dim)
        self.vector_in = MLPEmbedder(cfg.num_params, cfg.embed_dim) if cfg.num_params else None
        # parameter standardisation, estimated from the training set (see EchoTrainer)
        self.register_buffer("param_mean", torch.zeros(cfg.num_params))
        self.register_buffer("param_std", torch.ones(cfg.num_params))
        self.single_blocks = nn.ModuleList(
            SingleStreamBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)
        )
        self.final_layer = LastLayer(cfg.embed_dim, patch_dim)
        self._rope = {}

    def config(self) -> dict[str, Any]:
        return asdict(self.cfg)

    def _rope_tables(self, sizes, device):
        key = (tuple(sizes), str(device))
        if key not in self._rope:
            self._rope[key] = rope_tables(sizes, self.cfg.axes_dim, self.cfg.theta, device)
        return self._rope[key]

    def forward(self, z: torch.Tensor, t: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        """Velocity at flow time t. z (B, T, *space, D), t scalar or (B,), params (B, P) or None."""
        B, *shape, C = z.shape
        patch = self.cfg.patch_size
        sizes = [s // p for s, p in zip(shape, patch)]
        names = " ".join(f"(n{i} p{i})" for i in range(len(shape)))
        tokens = " ".join(f"n{i}" for i in range(len(shape)))
        inner = " ".join(f"p{i}" for i in range(len(shape)))
        dims = {f"p{i}": p for i, p in enumerate(patch)} | {f"n{i}": n for i, n in enumerate(sizes)}

        x = self.img_in(rearrange(z, f"b {names} c -> b ({tokens}) ({inner} c)", **dims))

        t = torch.as_tensor(t, device=z.device, dtype=torch.float32).reshape(-1).expand(B)
        vec = self.time_in(t)
        if self.vector_in is not None:
            p = torch.zeros(B, self.cfg.num_params, device=z.device) if params is None \
                else (params.float() - self.param_mean) / self.param_std
            vec = vec + self.vector_in(p)
        vec = vec[:, None]  # (B, 1, D), broadcast over tokens

        cos, sin = self._rope_tables(sizes, z.device)
        for block in self.single_blocks:
            x = block(x, vec, cos, sin)
        x = self.final_layer(x, vec)
        return rearrange(x, f"b ({tokens}) ({inner} c) -> b {names} c", **dims)


def load_echo(path: str, device: str | torch.device = "cpu") -> tuple[Echo, dict[str, Any]]:
    """Load an ECHO checkpoint written by `echo-train` -> (model in eval mode with the EMA weights when
    present, checkpoint dict with 'autoencoder', 'window', 'context_frames', 'data', ...)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = Echo(EchoConfig.from_dict(ckpt["model_config"]))
    net.load_state_dict(ckpt.get("ema") or ckpt["model"])
    return net.to(device).eval().requires_grad_(False), ckpt

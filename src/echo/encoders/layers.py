"""Building blocks of the convolutional compressor, for 2D and 3D fields.

All modules act on videos laid out as (B, C, T, *space) with 2 or 3 spatial dimensions.
Time is always causal: frame t only sees frames <= t. Per-frame operations avoid
(B*T) reshaping copies wherever the 2D case allows it, and the 4D (time + 3D space)
convolution is a single 3D convolution over time-stacked channels.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_space(x: torch.Tensor, pad: int, mode: str) -> torch.Tensor:
    """Pad the spatial dims of x (B, C, T, *space) by `pad` on each side."""
    if pad == 0:
        return x
    d = x.ndim - 3
    if mode == "constant":
        return F.pad(x, (pad,) * (2 * d))
    # circular / reflect padding is only implemented for up to 3 padded dims: fold T into C
    B, C, T = x.shape[:3]
    return F.pad(x.flatten(1, 2), (pad,) * (2 * d), mode=mode).unflatten(1, (C, T))


def per_frame(fn, x: torch.Tensor) -> torch.Tensor:
    """Apply fn to every frame of x (B, C, T, *space) as a batch (B*T, C, *space)."""
    B, T = x.shape[0], x.shape[2]
    y = fn(x.transpose(1, 2).flatten(0, 1))
    return y.unflatten(0, (B, T)).transpose(1, 2).contiguous()


class Pointwise(nn.Module):
    """1x1 convolution over channels for any tensor (B, C, ...), with a (C_out, C_in) weight."""

    def __init__(self, dim_in: int, dim_out: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim_out, dim_in))
        self.bias = nn.Parameter(torch.empty(dim_out)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            nn.init.uniform_(self.bias, -1 / math.sqrt(dim_in), 1 / math.sqrt(dim_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv1d(x.flatten(2), self.weight[..., None], self.bias)
        return y.view(x.shape[0], -1, *x.shape[2:])


class FrameGroupNorm(nn.Module):
    """GroupNorm with statistics computed independently for every frame."""

    def __init__(self, num_groups: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_groups = num_groups
        self.norm = nn.GroupNorm(num_groups, channels, eps=eps)  # holds weight / bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape[:3]
        g = self.num_groups
        xf = x.float().reshape(B, g, C // g, T, -1)
        var, mean = torch.var_mean(xf, dim=(2, 4), unbiased=False, keepdim=True)
        xf = ((xf - mean) * torch.rsqrt(var + self.norm.eps)).view(B, C, T, -1)
        xf = xf * self.norm.weight.view(1, C, 1, 1) + self.norm.bias.view(1, C, 1, 1)
        return xf.view(x.shape).to(x.dtype)


def frame_norm(num_groups: int, channels: int) -> nn.Module:
    return FrameGroupNorm(num_groups, channels) if num_groups else nn.Identity()


def time_stacked_conv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Valid convolution over (time, *space) as one per-frame spatial convolution over time-stacked channels.

    x (B, C, T + kt - 1, *space), weight (C_out, C, kt, *k) -> (B, C_out, T, *space'). Used for 4D (time +
    3D space) convolutions, and for the 2D output convolution of the compressor (see CausalConv).
    """
    kt = weight.shape[2]
    B, T = x.shape[0], x.shape[2] - kt + 1
    xt = x.transpose(1, 2)                                                 # (B, T+kt-1, C, *space)
    # (B, T, kt*C, *space), channel index = offset * C + c; built frame-major so no further copy is needed
    frames = torch.cat([xt[:, i:i + T] for i in range(kt)], dim=2) if kt > 1 else xt.contiguous()
    weight = weight.transpose(1, 2).flatten(1, 2)
    conv = F.conv2d if weight.ndim == 4 else F.conv3d
    y = conv(frames.flatten(0, 1), weight, bias)
    return y.unflatten(0, (B, T)).transpose(1, 2).contiguous()


class Conv4d(nn.Module):
    """Valid 4D convolution (time + 3D space) as one Conv3d over time-stacked channels."""

    def __init__(self, chan_in: int, chan_out: int, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(chan_out, chan_in, *kernel_size))
        self.bias = nn.Parameter(torch.empty(chan_out))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = chan_in * math.prod(kernel_size)
        nn.init.uniform_(self.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return time_stacked_conv(x, self.weight, self.bias)


class CausalConv(nn.Module):
    """Convolution over (time, *space): causal (zero-padded on the left) in time, `pad_mode` in space."""

    def __init__(self, chan_in: int, chan_out: int, kernel_size: int, pad_mode: str = "constant", spatial_dims: int = 2,
                 time_stacked: bool = False):
        super().__init__()
        ks = (kernel_size,) * (1 + spatial_dims) if isinstance(kernel_size, int) else tuple(kernel_size)
        assert all(k % 2 == 1 for k in ks[1:]), "spatial kernel sizes must be odd"
        assert len(set(ks[1:])) == 1, "spatial kernel sizes must be equal"
        self.pad_mode = pad_mode
        self.time_pad = ks[0] - 1
        self.space_pad = ks[1] // 2
        self.conv = nn.Conv3d(chan_in, chan_out, ks) if spatial_dims == 2 else Conv4d(chan_in, chan_out, ks)
        # 2D: compute the Conv3d as time_stacked_conv (same weights and result). cuDNN's Conv3d weight gradient is
        # very slow for the many-to-few channel output convolution (64 -> 16 channels, 256^2 x 80 frames: 550 ms,
        # half of a training step, vs 26 ms) but faster for the other convolutions, so only that one uses it.
        self.time_stacked = time_stacked

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_pad:
            x = F.pad(x, (0, 0) * (x.ndim - 3) + (self.time_pad, 0))
        x = pad_space(x, self.space_pad, self.pad_mode)
        if self.time_stacked and isinstance(self.conv, nn.Conv3d):
            return time_stacked_conv(x, self.conv.weight, self.conv.bias)
        return self.conv(x)


class SqueezeExcite(nn.Module):
    """Global-context channel gating, computed per frame (initialised almost closed)."""

    def __init__(self, dim: int, dim_out: int | None = None, dim_hidden_min: int = 16, init_bias: float = -10.0):
        super().__init__()
        dim_out = dim_out or dim
        self.dim, self.dim_out = dim, dim_out
        self.to_k = Pointwise(dim, 1)
        dim_hidden = max(dim_hidden_min, dim_out // 2)
        self.net = nn.Sequential(Pointwise(dim, dim_hidden), nn.LeakyReLU(0.1), Pointwise(dim_hidden, dim_out), nn.Sigmoid())
        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, init_bias)
        if dim != dim_out:
            self.shortcut = Pointwise(dim, dim_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape[:3]
        attn = self.to_k(x).flatten(3).softmax(dim=-1)                     # (B, 1, T, N)
        context = torch.einsum("bitn,bctn->bct", attn, x.flatten(3))       # (B, C, T)
        gates = self.net(context).view(B, self.dim_out, T, *[1] * (x.ndim - 3))
        return gates * (self.shortcut(x) if self.dim != self.dim_out else x)


class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x) + x


def _residual_branch(dim_in, dim_out, kernel_size, num_groups, pad_mode, spatial_dims):
    return nn.Sequential(
        frame_norm(num_groups, dim_in),
        CausalConv(dim_in, dim_in, kernel_size, pad_mode=pad_mode, spatial_dims=spatial_dims),
        nn.SiLU(),
        frame_norm(num_groups, dim_in),
        Pointwise(dim_in, dim_in),
        nn.SiLU(),
        SqueezeExcite(dim_in, dim_out),
    )


def ResidualUnit(dim: int, kernel_size: int, pad_mode: str = "constant", num_groups: int = 8, spatial_dims: int = 2):
    return Residual(_residual_branch(dim, dim, kernel_size, num_groups, pad_mode, spatial_dims))


class ResidualUnitDiffChan(nn.Module):
    """Residual unit that changes the number of channels (1x1 projection on the skip path)."""

    def __init__(self, dim_in: int, dim_out: int, kernel_size: int, num_groups: int = 8, pad_mode: str = "constant",
                 spatial_dims: int = 2):
        super().__init__()
        self.net = _residual_branch(dim_in, dim_out, kernel_size, num_groups, pad_mode, spatial_dims)
        self.shortcut = Pointwise(dim_in, dim_out, bias=False) if dim_in != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.shortcut(x)


class TimeDownsample2x(nn.Module):
    """Causal temporal convolution with stride 2: T -> ceil(T / 2)."""

    def __init__(self, dim: int, dim_out: int | None = None, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim_out or dim, kernel_size, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        space = x.shape[3:]
        x = F.pad(x.flatten(3), (0, 0, self.kernel_size - 1, 0))             # (B, C, T + k - 1, N)
        y = F.conv2d(x, self.conv.weight[..., None], self.conv.bias, stride=(2, 1))
        return y.unflatten(3, space)


def _init_repeated(weight: torch.Tensor, repeats: int):
    """Initialise a sub-pixel convolution so that all sub-positions start identical."""
    base = torch.empty(weight.shape[0] // repeats, *weight.shape[1:])
    nn.init.kaiming_uniform_(base)
    with torch.no_grad():
        weight.copy_(base.repeat_interleave(repeats, dim=0))


class TimeUpsample2x(nn.Module):
    """Pointwise convolution to 2x channels, then depth-to-time: T -> 2T."""

    def __init__(self, dim: int, dim_out: int | None = None):
        super().__init__()
        dim_out = dim_out or dim
        conv = Pointwise(dim, dim_out * 2)
        _init_repeated(conv.weight, 2)
        nn.init.zeros_(conv.bias)
        self.net = nn.Sequential(conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.net[0](x))                                         # (B, 2C, T, ...)
        x = x.unflatten(1, (-1, 2)).movedim(2, 3)                          # (B, C, T, 2, ...)
        return x.flatten(2, 3)


class SpatialDownsample2x(nn.Module):
    """Strided 3x3(x3) convolution per frame: every spatial size is halved."""

    def __init__(self, dim: int, dim_out: int | None = None, kernel_size: int = 3, pad_mode: str = "constant",
                 spatial_dims: int = 2):
        super().__init__()
        self.pad, self.pad_mode, self.spatial_dims = kernel_size // 2, pad_mode, spatial_dims
        conv = nn.Conv2d if spatial_dims == 2 else nn.Conv3d
        self.conv = conv(dim, dim_out or dim, kernel_size, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pad_space(x, self.pad, self.pad_mode)
        if self.spatial_dims == 2:  # per-frame 2D conv = 3D conv with a temporal kernel of 1
            return F.conv3d(x, self.conv.weight.unsqueeze(2), self.conv.bias, stride=(1, 2, 2))
        return per_frame(lambda f: F.conv3d(f, self.conv.weight, self.conv.bias, stride=2), x)


class SpatialUpsample2x(nn.Module):
    """Pointwise convolution to 2^d x channels, then depth-to-space: every spatial size doubles."""

    def __init__(self, dim: int, dim_out: int | None = None, spatial_dims: int = 2):
        super().__init__()
        dim_out = dim_out or dim
        self.spatial_dims = spatial_dims
        conv = Pointwise(dim, dim_out * 2 ** spatial_dims)
        _init_repeated(conv.weight, 2 ** spatial_dims)
        nn.init.zeros_(conv.bias)
        self.net = nn.Sequential(conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.spatial_dims
        x = F.silu(self.net[0](x))
        B, _, T, *space = x.shape
        x = x.view(B, -1, *[2] * d, T, *space)                             # (B, C, p1..pd, T, s1..sd)
        # interleave: (B, C, T, s1, p1, ..., sd, pd)
        perm = [0, 1, 2 + d] + [i for a in range(d) for i in (3 + d + a, 2 + a)]
        x = x.permute(perm)
        return x.reshape(B, -1, T, *[2 * s for s in space])

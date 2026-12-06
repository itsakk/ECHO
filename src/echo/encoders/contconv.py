"""ContConv layers (continuous convolutions): fields on arbitrary points <-> features on a regular grid.

Both directions apply a learned continuous kernel K(offset), a small MLP on random Fourier features
of the offset that returns a (C_in x C_out) matrix, weighted by a smooth compact window w:

    encoder   y(node)  = sum_points w K(node - point) x(point) / sum_points w
    decoder   u(point) = sum_nodes  w K(node - point) f(node)  / sum_nodes  w

Every point interacts with the `stencil`^d grid nodes around it, found by rounding its coordinates
(no neighbour search). Offsets are measured in grid cells, so the kernel resolves sub-cell
structure at any grid size; w is a cos^2 window (a partition of unity). Every point is used, the
cost is linear in the number of points, and the point set can change at every step.

The encoder does not depend on the number of points: the sums are normalised, the network sees a
bounded coverage 1 - exp(-sum w) instead of a count, and push-pull (`levels`) fills poorly
sampled nodes from coarser grids. A model trained at one density works with more points; train
over a range of densities (log-uniform `subsample.in_ratio`) to also work with fewer.

All frames that share their points are processed by one sparse matrix product (the kernel only
depends on the geometry), and points are processed in chunks with optional recomputation in the
backward pass, so memory stays nearly flat up to tens of millions of points per frame.

Grids are 2D (H, W) or 3D (X, Y, Z), grid axis a holding coordinate a. `grid_type: spherical`
takes xyz points on the unit sphere and uses a (latitude, longitude) grid, periodic in longitude.
"""

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")

_ELEMENTS_PER_CHUNK = 2 ** 26  # memory knob: sparse matrix entries per chunk of points


@dataclass
class GridConfig:
    size: tuple[int, ...] = (64, 64)        # internal grid, (H, W) or (X, Y, Z)
    hidden_dim: int = 16                    # channels of the grid features
    channels: int = 1                       # physical channels (set from the data)
    grid_type: str = "euclidean"            # "euclidean", or "spherical" (xyz on the unit sphere, lat-lon grid)
    coord_min: None | float | list[float] = None   # domain bounds, scalar or per axis (None: from the data)
    coord_max: None | float | list[float] = None
    periodic: bool | list[bool] = False            # periodic domain, for all axes or per axis
    stencil: int = 4                        # grid nodes per axis around each point (even; radius stencil / 2 cells)
    levels: int = 3                         # push-pull levels filling poorly sampled nodes from coarser grids
    checkpoint: bool = True                 # recompute the kernels in backward (memory O(points), slightly slower)
    rff_std: float = 1.0                    # scale of the random Fourier features, per grid cell
    dropout: float = 0.0
    point_features: int = 0                 # static per-point features stored after the coordinates in `coords`
                                            # (e.g. a node-type one-hot), given to the encoder and the decoder


def _mlp(c: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * c, c), nn.Dropout(dropout))


class _Stencil:
    """Geometry of a regular grid: the `stencil`^d nodes around arbitrary points."""

    def __init__(self, size, lo, hi, periodic, stencil: int):
        if stencil % 2:
            raise ValueError(f"stencil={stencil} must be even")
        self.size, self.stencil, self.d = list(size), stencil, len(size)
        self.lo, self.periodic = torch.tensor(lo), torch.tensor(periodic)
        n = torch.tensor(self.size, dtype=torch.float32)
        self.h = (torch.tensor(hi) - self.lo) / torch.where(self.periodic, n, n - 1)    # cell size per axis
        grids = torch.meshgrid(*[torch.arange(stencil)] * self.d, indexing="ij")
        self.offsets = torch.stack(grids, dim=-1).reshape(-1, self.d) - (stencil // 2 - 1)  # (S, d)
        self.strides = [math.prod(self.size[a + 1:]) for a in range(self.d)]

    @property
    def nodes_per_point(self) -> int:
        return len(self.offsets)

    def __call__(self, pos: torch.Tensor):
        """pos (..., d) -> flat node indices (..., S), offsets node - pos in cells (..., S, d) and window
        weights (..., S), zero for nodes outside a non-periodic domain."""
        dev = pos.device
        u = (pos.float() - self.lo.to(dev)) / self.h.to(dev)                 # continuous node index
        nodes = u.floor().long()[..., None, :] + self.offsets.to(dev)
        delta = nodes - u[..., None, :]
        size, periodic = torch.tensor(self.size, device=dev), self.periodic.to(dev)
        inside = ((nodes >= 0) & (nodes < size)) | periodic
        nodes = torch.where(periodic, nodes.remainder(size), nodes.clamp(min=0).minimum(size - 1))
        weights = torch.cos(delta * (math.pi / self.stencil)).square().prod(-1) * inside.all(-1)
        index = (nodes * torch.tensor(self.strides, device=dev)).sum(-1)
        return index, delta, weights


def _chunks(total: int, per_item: int):
    step = max(1, _ELEMENTS_PER_CHUNK // max(per_item, 1))
    return [(s, min(s + step, total)) for s in range(0, total, step)]


def _maybe_checkpoint(enabled: bool, fn, *args):
    if enabled and torch.is_grad_enabled():
        return _checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _index_dtype(*sizes: int) -> torch.dtype:
    return torch.int32 if max(sizes) < 2 ** 31 else torch.int64


def _crow(counts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """CSR row pointers from the number of entries of every row."""
    crow = torch.zeros(counts.numel() + 1, dtype=dtype, device=counts.device)
    crow[1:] = counts.cumsum(0)
    return crow


class _SparseMatmul(torch.autograd.Function):
    """M @ X for a sparse M (fp32 CSR: crow, col, vals) whose transpose is given too (tcrow, tcol, and
    tperm: the position in vals of every entry of M^T). Sparse x dense products (cuSPARSE on GPU) in
    both directions and a sampled dense x dense product for the gradient of vals."""

    @staticmethod
    def forward(ctx, vals, X, crow, col, tcrow, tcol, tperm):
        ctx.save_for_backward(vals, X, crow, col, tcrow, tcol, tperm)
        return torch.sparse_csr_tensor(crow, col, vals, size=(crow.numel() - 1, X.shape[0])) @ X

    @staticmethod
    def backward(ctx, grad):
        vals, X, crow, col, tcrow, tcol, tperm = ctx.saved_tensors
        grad = grad.contiguous()
        rows, cols = crow.numel() - 1, X.shape[0]
        g_vals = g_X = None
        if ctx.needs_input_grad[1]:
            g_X = torch.sparse_csr_tensor(tcrow, tcol, vals.index_select(0, tperm), size=(cols, rows)) @ grad
        if ctx.needs_input_grad[0]:
            if grad.is_cuda:
                pattern = torch.sparse_csr_tensor(crow, col, torch.zeros_like(vals), size=(rows, cols))
                g_vals = torch.sparse.sampled_addmm(pattern, grad, X.t().contiguous(), beta=0.0).values()
            else:
                row = torch.repeat_interleave(torch.arange(rows, device=grad.device), crow.diff().long())
                g_vals = (grad.index_select(0, row) * X.index_select(0, col)).sum(-1)
        return g_vals, g_X, None, None, None, None, None


class _Kernel(nn.Module):
    """K(offset) -> (C_in, C_out) matrices: Fourier features -> Linear -> GELU -> Linear (+ shared filter)."""

    def __init__(self, stencil: _Stencil, in_channels: int, out_channels: int, rff_std: float, checkpoint: bool):
        super().__init__()
        self.stencil, self.checkpoint = stencil, checkpoint
        self.in_channels, self.out_channels = in_channels, out_channels
        self.register_buffer("B", rff_std * torch.randn(stencil.d, 16))
        self.linear1 = nn.Linear(32, 32)
        self.linear2 = nn.Linear(32, in_channels * out_channels, bias=False)
        bound = math.sqrt(3 / in_channels)
        self.filter = nn.Parameter(torch.empty(in_channels * out_channels).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def kernel(self, offsets: torch.Tensor) -> torch.Tensor:
        """offsets (..., d) -> (..., C_in, C_out)."""
        proj = (2 * math.pi * offsets) @ self.B
        k = self.linear2(F.gelu(self.linear1(torch.cat([proj.sin(), proj.cos()], dim=-1)))) + self.filter
        return k.unflatten(-1, (self.in_channels, self.out_channels))


class ContConvEncoder(_Kernel):
    """Points (B, T, N, C_in) -> grid nodes (B, T, Q, C_out), scattering every point onto its stencil.

    All frames at once: num (C_out*Q, frames) = M @ X with M[(o, node), (point, c)] = w K[point, node, c, o]
    (points x stencil x C_in x C_out entries, whatever the number of frames) and X (points*C_in, frames).
    """

    def __init__(self, stencil: _Stencil, in_channels: int, out_channels: int, rff_std: float, checkpoint: bool,
                 levels: int, dropout: float):
        super().__init__(stencil, in_channels, out_channels, rff_std, checkpoint)
        self.levels = levels
        self.num_nodes = math.prod(stencil.size)
        self.density = nn.Linear(1, out_channels)          # tells the network how well each node is sampled
        self.mlp = _mlp(out_channels, dropout)
        self.dropout = nn.Dropout(dropout)

    def _chunk(self, pos, x):
        """pos (P, n, d), x (P, G, n, C_in) -> this chunk's sums, fp32: numerator (C_out*P*Q, G), weight (P*Q,)."""
        P, G, n, Ci = x.shape
        Q, Co = self.num_nodes, self.out_channels
        dev = x.device
        index, delta, w = self.stencil(pos)                                   # (P, n, S), (P, n, S, d), (P, n, S)
        S = index.shape[-1]
        node = (index + (torch.arange(P, device=dev) * Q).view(P, 1, 1)).reshape(-1)   # entry l = point * S + s
        L, PQ, Pn = node.numel(), P * Q, P * n
        with torch.autocast(dev.type, enabled=False):
            k = (self.kernel(delta) * w[..., None, None]).reshape(L, Ci, Co)
            itype = _index_dtype(Co * PQ, Pn * Ci, L * Ci * Co)
            c, o = torch.arange(Ci, device=dev), torch.arange(Co, device=dev)
            # M: rows ordered (o, node), a row's entries by point; one sort of the stencil entries by node
            order = torch.argsort(node, stable=True)
            vals = k.index_select(0, order).permute(2, 0, 1).reshape(-1)    # (C_out, L, C_in)
            col = ((order // S)[:, None] * Ci + c).to(itype).expand(Co, L, Ci).reshape(-1)
            crow = _crow((torch.bincount(node, minlength=PQ) * Ci).repeat(Co), itype)
            # M^T: rows ordered (point, c), entries by (s, o)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(L, device=dev)
            tperm = (o.view(1, 1, 1, Co) * L + rank.view(Pn, 1, S, 1)) * Ci + c.view(1, Ci, 1, 1)
            tcol = (o.view(1, 1, 1, Co) * PQ + node.view(Pn, 1, S, 1)).expand(Pn, Ci, S, Co)
            tcrow = torch.arange(Pn * Ci + 1, device=dev, dtype=itype) * (S * Co)
            X = x.float().permute(0, 2, 3, 1).reshape(Pn * Ci, G)
            num = _SparseMatmul.apply(vals, X, crow, col, tcrow, tcol.reshape(-1).to(itype), tperm.reshape(-1).to(itype))
            den = w.new_zeros(PQ).index_add_(0, node, w.reshape(-1))
        return num, den

    def _push_pull(self, num, den):
        """Grid sums num (P, F, *size) and weights den (P, 1, *size) -> normalised values; nodes with little
        weight are filled from coarser grids (2^d blocks), blended by the coverage 1 - exp(-weight)."""
        d = self.stencil.d
        pool = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[d - 1]
        nums, dens = [num], [den]
        for _ in range(self.levels):
            if min(nums[-1].shape[2:]) < 2:
                break
            nums.append(pool(nums[-1], 2, ceil_mode=True))      # block means: num / den is unchanged by the scale
            dens.append(pool(dens[-1], 2, ceil_mode=True))
        y = nums[-1] / dens[-1].clamp(min=1e-6)
        for level in range(len(nums) - 2, -1, -1):
            up = F.interpolate(y, size=nums[level].shape[2:], mode=("linear", "bilinear", "trilinear")[d - 1])
            c = 1 - torch.exp(-dens[level] * 2 ** (d * level))   # coverage from the total weight of the block
            y = c * nums[level] / dens[level].clamp(min=1e-6) + (1 - c) * up
        return y

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x (B, T, N, C_in), pos (P, N, d) with P = 1 (shared points), B (per sample) or B * T (per frame)
        -> (B, T, Q, C_out)."""
        B, T, N, C = x.shape
        P = pos.shape[0]
        Q, Co, G = self.num_nodes, self.out_channels, B * T // P
        xs = x.reshape(P, G, N, C)
        num = den = 0
        for a, b in _chunks(N, P * self.stencil.nodes_per_point * C * Co):
            n_a, d_a = _maybe_checkpoint(self.checkpoint, self._chunk, pos[:, a:b], xs[:, :, a:b])
            num, den = num + n_a, den + d_a
        size = self.stencil.size
        num = num.view(Co, P, Q, G).permute(1, 3, 0, 2).reshape(P, G * Co, *size)
        den = den.view(P, 1, *size)
        y = self._push_pull(num, den).reshape(P, G, Co, Q).permute(0, 1, 3, 2)   # (P, G, Q, C_out)
        coverage = 1 - torch.exp(-den.reshape(P, 1, Q, 1))
        y = (y + self.bias + self.density(coverage)).reshape(B, T, Q, Co).to(x.dtype)
        y = self.dropout(F.gelu(y))
        return self.mlp(y) + y


class ContConvDecoder(_Kernel):
    """Grid nodes (B, T, Q, C_in) -> arbitrary points (B, T, M, C_out), reading the stencil of every point.

    All frames at once: out (M*C_out, frames) = D @ F with D[(point, o), (c, node)] = w K[point, node, c, o]
    and F (C_in*Q, frames) the grid features.
    """

    def __init__(self, stencil: _Stencil, in_channels: int, out_channels: int, rff_std: float, checkpoint: bool,
                 dropout: float, point_features: int = 0):
        super().__init__(stencil, in_channels, out_channels, rff_std, checkpoint)
        self.mlp = _mlp(out_channels, dropout)
        if point_features:  # reads each point's static features (starts as the identity)
            self.point_head = nn.Sequential(nn.Linear(out_channels + point_features, 64), nn.GELU(), nn.Linear(64, out_channels))
            nn.init.zeros_(self.point_head[-1].weight)
            nn.init.zeros_(self.point_head[-1].bias)

    def _chunk(self, pos, feats):
        """pos (P, m, d), grid features feats (C_in*P*Q, G) fp32 -> (P*m*C_out, G) fp32."""
        P, m = pos.shape[:2]
        Ci, Co = self.in_channels, self.out_channels
        PQ = feats.shape[0] // Ci
        dev = pos.device
        index, delta, w = self.stencil(pos)
        S = index.shape[-1]
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        node = (index + (torch.arange(P, device=dev) * (PQ // P)).view(P, 1, 1)).reshape(-1)   # l = point * S + s
        L, Pm = node.numel(), P * m
        with torch.autocast(dev.type, enabled=False):
            k = (self.kernel(delta) * w[..., None, None]).reshape(Pm, S, Ci, Co)
            itype = _index_dtype(Pm * Co, Ci * PQ, L * Ci * Co)
            c, o = torch.arange(Ci, device=dev), torch.arange(Co, device=dev)
            # D: rows ordered (point, o), entries by (s, c)
            vals = k.permute(0, 3, 1, 2).reshape(-1)                          # (P*m, C_out, S, C_in)
            col = (c.view(1, 1, 1, Ci) * PQ + node.view(Pm, 1, S, 1)).expand(Pm, Co, S, Ci).reshape(-1).to(itype)
            crow = torch.arange(Pm * Co + 1, device=dev, dtype=itype) * (S * Ci)
            # D^T: rows ordered (c, node), a row's entries by point; one sort of the stencil entries by node
            order = torch.argsort(node, stable=True)
            point, s = (order // S).view(1, L, 1), (order % S).view(1, L, 1)
            tperm = ((point * Co + o.view(1, 1, Co)) * S + s) * Ci + c.view(Ci, 1, 1)     # (C_in, L, C_out)
            tcol = (point * Co + o.view(1, 1, Co)).expand(Ci, L, Co)
            tcrow = _crow((torch.bincount(node, minlength=PQ) * Co).repeat(Ci), itype)
            return _SparseMatmul.apply(vals, feats, crow, col, tcrow, tcol.reshape(-1).to(itype), tperm.reshape(-1).to(itype))

    def forward(self, x: torch.Tensor, pos: torch.Tensor, point_feats: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, T, Q, C_in), pos (P, M, d) with P = 1, B or B * T, point_feats (P, M, F) -> (B, T, M, C_out)."""
        B, T, Q, C = x.shape
        P, M = pos.shape[:2]
        G, Co = B * T // P, self.out_channels
        feats = x.float().reshape(P, G, Q, C).permute(3, 0, 2, 1).reshape(C * P * Q, G)   # rows (c, node)
        out = [_maybe_checkpoint(self.checkpoint, self._chunk, pos[:, a:b], feats).view(P, b - a, Co, G)
               for a, b in _chunks(M, P * self.stencil.nodes_per_point * C * Co)]
        y = torch.cat(out, dim=1).permute(0, 3, 1, 2).reshape(B, T, M, Co).to(x.dtype) + self.bias.to(x.dtype)
        y = self.mlp(y) + y
        if point_feats is not None:
            f = point_feats.to(y.dtype).reshape(P, 1, 1, M, -1).expand(P, G, 1, M, -1).reshape(B, T, M, -1)
            y = y + self.point_head(torch.cat([y, f], -1))
        return y


def _per_axis(value, d: int, name: str) -> list:
    if value is None:
        raise ValueError(f"GridConfig.{name} is not set (it is read from the data when training starts)")
    values = [value] * d if isinstance(value, (int, float, bool)) else list(value)
    if len(values) != d:
        raise ValueError(f"GridConfig.{name}={value} must have {d} entries")
    return values


class GridMaker(nn.Module):
    """Fields on arbitrary points <-> features on the internal regular grid."""

    def __init__(self, cfg: GridConfig):
        super().__init__()
        self.cfg = cfg
        self.size = list(cfg.size)
        d = len(self.size)
        if cfg.grid_type == "spherical":
            if d != 2:
                raise ValueError("a spherical grid is 2D (latitude, longitude)")
            lo, hi, periodic = [-math.pi / 2, -math.pi], [math.pi / 2, math.pi], [False, True]   # poles included
            self.coord_dim = 3
        elif cfg.grid_type == "euclidean":
            lo = [float(v) for v in _per_axis(cfg.coord_min, d, "coord_min")]
            hi = [float(v) for v in _per_axis(cfg.coord_max, d, "coord_max")]
            periodic = [bool(v) for v in _per_axis(cfg.periodic, d, "periodic")]
            self.coord_dim = d
        else:
            raise ValueError(f"Unknown grid_type '{cfg.grid_type}' (euclidean | spherical)")
        stencil = _Stencil(self.size, lo, hi, periodic, cfg.stencil)
        common = dict(stencil=stencil, rff_std=cfg.rff_std, checkpoint=cfg.checkpoint)
        F = cfg.point_features
        self.encoder = ContConvEncoder(in_channels=cfg.channels + F, out_channels=cfg.hidden_dim, levels=cfg.levels,
                                       dropout=cfg.dropout, **common)
        self.decoder = ContConvDecoder(in_channels=cfg.hidden_dim, out_channels=cfg.channels, dropout=cfg.dropout,
                                       point_features=F, **common)

    def _points(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, T, N, D + F) -> point sets (P, N, d) and their features (P, N, F) or None: P = 1 when the whole
        batch shares its points, B when every sample keeps its points over time, B * T when they move."""
        F = self.cfg.point_features
        if coords.shape[-1] != self.coord_dim + F:
            raise ValueError(f"coords have {coords.shape[-1]} entries per point, the {self.cfg.grid_type} grid expects "
                             f"{self.coord_dim} coordinates + {F} point features")
        static = coords.shape[1] == 1 or coords.stride(1) == 0 or torch.equal(coords[:, :1].expand_as(coords), coords)
        pos = coords[:, 0] if static else coords.flatten(0, 1)
        if static and pos.shape[0] > 1 and torch.equal(pos[:1].expand_as(pos), pos):
            pos = pos[:1]
        pos, point_feats = pos[..., :self.coord_dim], (pos[..., self.coord_dim:] if F else None)
        if self.cfg.grid_type == "spherical":
            x, y, z = pos.float().unbind(-1)
            pos = torch.stack([torch.asin(z.clamp(-1, 1)), torch.atan2(y, x)], dim=-1)
        return pos, point_feats

    def encode(self, u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """u (B, T, N, C), coords (B, T, N, D + F) -> grid features (B, T, *size, hidden_dim)."""
        pos, point_feats = self._points(coords)
        if point_feats is not None:  # the features join the field values at every input point
            B, T, N = u.shape[:3]
            f = point_feats.to(u.dtype)[:, None].expand(pos.shape[0], B * T // pos.shape[0], N, -1).reshape(B, T, N, -1)
            u = torch.cat([u, f], -1)
        return self.encoder(u, pos).unflatten(2, self.size)

    def decode(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """feats (B, T, *size, hidden_dim), coords (B, T, M, D + F) -> (B, T, M, C)."""
        pos, point_feats = self._points(coords)
        return self.decoder(feats.flatten(2, -2), pos, point_feats)

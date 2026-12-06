"""Masked flow matching on latent videos.

A temporal mask m (B, T) marks the frames to generate (1) and the known frames (0), see echo.model.tasks.
Training follows the conditional optimal-transport path between
    x0 = m * noise + (1 - m) * z     and     x1 = z,
so known frames stay clean along the whole path and their target velocity is zero.
Sampling integrates the learned velocity from t = 0 to 1 and keeps the known frames fixed.
"""

import torch

from echo.utils import relative_l2


def _expand(mask: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """(B, T) frame mask -> (B, T, 1, ..., 1) broadcastable against z (B, T, *space, D)."""
    return mask.view(*mask.shape[:2], *[1] * (z.ndim - 2)).to(z.device)


# ----------------------------------------------------------------------------- training
def flow_matching_loss(net, z: torch.Tensor, mask: torch.Tensor, params: torch.Tensor | None = None,
                       loss: str = "rel_l2") -> torch.Tensor:
    B = z.shape[0]
    mask = _expand(mask, z)
    x0 = mask * torch.randn_like(z) + (1 - mask) * z
    t = torch.rand(B, device=z.device)
    tt = t.view(B, *([1] * (z.ndim - 1)))
    xt = tt * z + (1 - tt) * x0
    target = z - x0
    pred = net(xt, t, params)
    if loss == "rel_l2":
        return relative_l2(pred.float(), target.float())
    if loss == "mse":
        return (pred.float() - target.float()).square().mean()
    raise ValueError(f"Unknown loss '{loss}' (rel_l2 | mse)")


# ----------------------------------------------------------------------------- sampling
def time_grid(steps: int, rho: float = 7.0) -> torch.Tensor:
    """steps + 1 times from 0 to 1, denser near t = 1 (EDM sigma schedule mapped to flow time)."""
    if steps == 1:
        return torch.tensor([0.0, 1.0])
    i = torch.arange(steps, dtype=torch.float64)
    smin, smax = 0.002 ** (1 / rho), 80.0 ** (1 / rho)
    sigma = (smax + i / (steps - 1) * (smin - smax)) ** rho
    t = 1.0 - sigma / (1.0 + sigma)
    t = torch.cat([t, torch.ones(1, dtype=torch.float64)])
    t[0] = 0.0  # start exactly from the noise distribution
    return t.float()


@torch.no_grad()
def sample(net, z: torch.Tensor, mask: torch.Tensor, params: torch.Tensor | None = None, steps: int = 10,
           method: str = "midpoint", generator: torch.Generator | None = None) -> torch.Tensor:
    """Generate the frames where mask == 1, conditioned on the frames of `z` where mask == 0 (kept exactly)."""
    mask = _expand(mask, z)
    noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=generator)
    x = mask * noise + (1 - mask) * z.float()

    def velocity(x, t):
        return net(x, t, params).float() * mask

    times = time_grid(steps).tolist()
    for t0, t1 in zip(times[:-1], times[1:]):
        dt = t1 - t0
        v = velocity(x, torch.tensor(t0, device=z.device))
        if method == "midpoint":
            v = velocity(x + 0.5 * dt * v, torch.tensor(t0 + 0.5 * dt, device=z.device))
        elif method != "euler":
            raise ValueError(f"Unknown ODE method '{method}' (euler | midpoint)")
        x = x + dt * v
    return x


@torch.no_grad()
def rollout(net, context: torch.Tensor, num_frames: int, window: int, params: torch.Tensor | None = None,
            **sample_kwargs) -> torch.Tensor:
    """Autoregressive forecast in latent space.

    context (B, S, *space, D) holds the S known frames. Each step generates a window of `window`
    frames whose first S frames are the last S frames produced so far, exactly as in training,
    and keeps the window - S new ones. Returns (B, num_frames, *space, D), context included.
    """
    B, S = context.shape[:2]
    if window <= S:
        raise ValueError(f"window ({window}) must be larger than the context ({S})")
    traj = context.float()
    mask = torch.ones(B, window, device=context.device)
    mask[:, :S] = 0
    pad = torch.zeros(B, window - S, *context.shape[2:], device=context.device)
    while traj.shape[1] < num_frames:
        out = sample(net, torch.cat([traj[:, -S:], pad], dim=1), mask, params, **sample_kwargs)
        traj = torch.cat([traj, out[:, S:S + num_frames - traj.shape[1]]], dim=1)
    return traj

"""Small shared helpers: metrics, seeding and distributed setup."""

import os
import random

import numpy as np
import torch
import torch.distributed as dist


# ----------------------------------------------------------------------------- metrics
def relative_l2(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True, eps: float = 1e-6) -> torch.Tensor:
    """||pred - target|| / ||target|| per sample (all dims but the batch), averaged over the batch."""
    diff = (pred - target).flatten(1).norm(dim=1)
    err = diff / (target.flatten(1).norm(dim=1) + eps)
    return err.mean() if reduce else err


def relative_l2_per_step(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Relative L2 per sample and time step: (B, T, ...) -> (B, T)."""
    diff = (pred - target).flatten(2).norm(dim=2)
    return diff / (target.flatten(2).norm(dim=2) + eps)


def crps_ensemble(members: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fair (unbiased) CRPS per sample. members (M, B, ...), target (B, ...) -> (B,).

    CRPS = E|X - y| - 1 / (2 M (M - 1)) sum_ij |X_i - X_j|, averaged over all points.
    """
    M = members.shape[0]
    skill = (members - target[None]).abs().flatten(2).mean(-1).mean(0)
    spread = torch.zeros_like(skill)
    for i in range(M):
        spread += (members[i:i + 1] - members).abs().flatten(2).mean(-1).sum(0)
    return skill - spread / (2 * M * (M - 1))


def rmsce(members: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Root mean squared calibration error of the ensemble, per sample. members (M, B, ...), target (B, ...).

    Rank of the truth among the M members at every point; for a calibrated ensemble the truth falls below the
    k-th smallest member with probability k / (M + 1). RMSCE = sqrt(mean_k (observed - k / (M + 1))^2).
    """
    M, B = members.shape[:2]
    rank = (members < target[None]).sum(0).flatten(1)                                 # (B, N) in [0, M]
    hist = torch.zeros(B, M + 1, device=rank.device).scatter_add_(1, rank, torch.ones_like(rank, dtype=torch.float))
    observed = hist.cumsum(1)[:, :-1] / rank.shape[1]
    expected = torch.arange(1, M + 1, device=rank.device) / (M + 1)
    return (observed - expected).square().mean(1).sqrt()


def spread_skill_ratio(members: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ensemble spread / RMSE of the ensemble mean (with the finite-ensemble correction), per sample."""
    M = members.shape[0]
    mean = members.mean(0)
    rmse = (mean - target).square().flatten(1).mean(-1).sqrt()
    spread = members.var(0, unbiased=True).flatten(1).mean(-1).sqrt()
    return spread * ((M + 1) / M) ** 0.5 / (rmse + 1e-12)


# ----------------------------------------------------------------------------- setup
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed() -> tuple[int, int, int]:
    """Set up torch.distributed from torchrun or SLURM (srun) variables. Returns (rank, local_rank, world)."""
    env = os.environ
    if "RANK" in env and "WORLD_SIZE" in env:                  # torchrun
        rank, world = int(env["RANK"]), int(env["WORLD_SIZE"])
        local = int(env.get("LOCAL_RANK", 0))
    elif int(env.get("SLURM_NTASKS", 1)) > 1:                   # srun, one task per GPU
        rank, world = int(env["SLURM_PROCID"]), int(env["SLURM_NTASKS"])
        local = int(env.get("SLURM_LOCALID", 0))
        env.setdefault("MASTER_PORT", "29500")
        if "MASTER_ADDR" not in env:
            raise RuntimeError("Set MASTER_ADDR (e.g. the first host of $SLURM_NODELIST) for multi-task SLURM jobs.")
    else:
        return 0, 0, 1
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    if not dist.is_initialized():
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world,
                                device_id=torch.device("cuda", local) if cuda else None)
    return rank, local, world


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def all_reduce_mean(values: dict, device) -> dict:
    """Average a dict of floats over processes (weighted equally)."""
    if not dist.is_initialized() or not values:
        return values
    keys = sorted(values)
    t = torch.tensor([values[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(t)
    t /= dist.get_world_size()
    return dict(zip(keys, t.tolist()))


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Remove DDP / torch.compile wrappers."""
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        model = getattr(model, "module", None) or model._orig_mod
    return model

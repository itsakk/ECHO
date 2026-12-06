"""Inference tasks as temporal masks on latent videos, and conditioning latents without leaks.

A mask (B, T') marks the latent frames to generate (1) and the known frames (0):

    forecast       the first `context` frames are known
    backward       the last `context` frames are known
    interpolation  every `step`-th frame and the last frame are known
    generation     no frame is known
    random         each frame is generated with probability `ratio` (at least one per sample)

The encoder is causal in time: latent frame j sees every physical frame up to f * j (f = time
compression), including the frames of earlier latent frames, and is decoded into frames
f * j ... f * j + f - 1. `latent_context` turns a number of given physical frames into the number of
known latent frames: with f = 2, n known latent frames use the first 2 n - 1 frames.

When a known frame comes after a frame to generate (backward, interpolation, random), encoding the full
window would hand the model information about the frames it has to generate. `condition_latents` encodes the known frames from
the window in which the frames to generate are set to zero, so known latents only carry known frames.
"""

import torch

from echo.model.flow import rollout, sample

TASKS = ("forecast", "backward", "interpolation", "generation", "random")


def task_mask(task: str, batch: int, frames: int, context: int = 1, step: int = 2, ratio: float = 0.9,
              device=None) -> torch.Tensor:
    """(batch, frames) mask of the latent frames to generate for one task."""
    mask = torch.ones(batch, frames, device=device)
    if task in ("forecast", "backward"):
        if not 0 < context < frames:
            raise ValueError(f"{task}: context={context} must be in [1, {frames - 1}] for {frames} latent frames")
        mask[:, :context] = 0 if task == "forecast" else 1
        mask[:, frames - context:] = 0 if task == "backward" else 1
    elif task == "interpolation":
        if step < 2:
            raise ValueError(f"interpolation: step={step} must be >= 2")
        mask[:, ::step] = 0
        mask[:, -1] = 0
        if not mask.any():
            raise ValueError(f"interpolation: no frame left to generate with step={step} and {frames} latent frames")
    elif task == "random":
        mask = (torch.rand(batch, frames, device=device) < ratio).float()
        rows = (mask.sum(1) == 0).nonzero().squeeze(1)
        mask[rows, torch.randint(frames, (len(rows),), device=device)] = 1
    elif task != "generation":
        raise ValueError(f"Unknown task '{task}' ({' | '.join(TASKS)})")
    return mask


def mixed_mask(tasks, batch: int, frames: int, **kwargs) -> torch.Tensor:
    """One task drawn uniformly for every sample."""
    masks = torch.stack([task_mask(task, batch, frames, **kwargs) for task in tasks])   # (K, B, T')
    pick = torch.randint(len(tasks), (batch,), device=masks.device)
    return masks[pick, torch.arange(batch, device=masks.device)]


def latent_context(task: str, known_frames: int, num_frames: int, latent_frames: int, time_factor: int) -> int:
    """Known latent frames for `known_frames` given physical frames (forecast: the first ones, backward: the last
    ones) in a window of `num_frames` frames encoded into `latent_frames` latent frames.

    Latent frame j is encoded from physical frames 0 ... f * j and decoded into frames f * j ... f * j + f - 1.
    Forecast keeps the latents that see only given frames; backward keeps the latents decoded only into given
    frames (frames before them are zeroed when they are encoded, see condition_latents)."""
    f = time_factor
    if not 0 < known_frames < num_frames:
        raise ValueError(f"{task}: known_frames={known_frames} must be in [1, {num_frames - 1}]")
    if task == "forecast":
        context = (known_frames - 1) // f + 1
    elif task == "backward":
        context = latent_frames - -(-(num_frames - known_frames) // f)
    else:
        raise ValueError(f"latent_context: only forecast and backward have a number of known frames, not {task}")
    if not 0 < context < latent_frames:
        raise ValueError(f"{task}: {known_frames} known frames give {context} known latent frames out of {latent_frames}")
    return context


def known_frames(task: str, context: int, num_frames: int, latent_frames: int, time_factor: int) -> int:
    """Physical frames given to the model by `context` known latent frames (forecast: the first frames it sees;
    backward: the last frames, those decoded from the known latents)."""
    if task == "forecast":
        return time_factor * (context - 1) + 1
    if task == "backward":
        return num_frames - time_factor * (latent_frames - context)
    raise ValueError(f"known_frames: only forecast and backward have a number of known frames, not {task}")


def frame_mask(mask: torch.Tensor, num_frames: int, time_factor: int) -> torch.Tensor:
    """Latent mask (B, T') -> mask of the physical frames (B, num_frames): frame p is decoded from latent p // f."""
    return mask.repeat_interleave(time_factor, dim=1)[:, :num_frames]


def needs_masked_encoding(mask: torch.Tensor) -> bool:
    """True when some known frame comes after a frame to generate."""
    return bool((mask.cummax(dim=1).values > mask).any())


@torch.no_grad()
def condition_latents(autoencoder, u: torch.Tensor, coords: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
    """Latents (B, T', *space', D) for masked flow matching.

    Frames to generate (mask = 1) come from the full window: they are the training targets and the
    reference. Known frames come from the window whose frames to generate are zero.
    """
    z = autoencoder.encode(u, coords)
    if not needs_masked_encoding(mask):  # e.g. forecasting: the causal encoder already ignores later frames
        return z
    keep = 1 - frame_mask(mask, u.shape[1], autoencoder.time_factor)
    z_known = autoencoder.encode(u * keep.view(*keep.shape, *[1] * (u.ndim - 2)).to(u.dtype), coords)
    m = mask.view(*mask.shape, *[1] * (z.ndim - 2)).to(z.dtype)
    return m * z + (1 - m) * z_known


@torch.no_grad()
def predict(net, autoencoder, u: torch.Tensor, coords: torch.Tensor | None, params: torch.Tensor | None,
            mask: torch.Tensor, window: int, **sample_kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate the frames of the window u (B, T, *space, C) marked by the latent mask.

    Windows longer than the training window (`window` latent frames) are forecast autoregressively.
    Returns the decoded prediction (B, T, *space, C), the predicted latents and the reference latents.
    """
    z = condition_latents(autoencoder, u, coords, mask).float()
    if z.shape[1] <= window:
        z_pred = sample(net, z, mask, params, **sample_kwargs)
    else:
        context = int((mask[0] == 0).sum())
        if not torch.equal(mask, task_mask("forecast", *mask.shape, context=context, device=mask.device)):
            raise ValueError(f"Windows longer than the training window ({window} latent frames) only support forecasting")
        z_pred = rollout(net, z[:, :context], z.shape[1], window, params, **sample_kwargs)
    return autoencoder.decode(z_pred, coords, num_frames=u.shape[1]).float(), z_pred, z

"""Evaluate a trained ECHO model on one task.

    echo-evaluate --checkpoint runs/echo/active_matter/<run>/best.pt                          # forecasting
    echo-evaluate --checkpoint best.pt --num-frames 80 --members 8      # longer rollout, ensemble scores
    echo-evaluate --checkpoint best.pt --task backward                  # also: interpolation, generation

Each evaluation window is encoded and the frames of the task mask are generated (forecasts longer
than the training window are autoregressive). Known frames are encoded without the frames to
generate, and scores are computed on the generated frames only, in raw physical units (predictions
and targets are de-normalised with the dataset's mean and std):

    rel_l2                 relative L2 error of one sample, averaged over samples and windows
    ensemble_mean_rel_l2   relative L2 error of the mean of the samples      (--members > 1)
    fcrps                  fair CRPS                                           (--members > 1)
    ssr                    spread-skill ratio, 1 for a calibrated ensemble     (--members > 1)
    rmsce                  root mean squared calibration error of the ranks of the truth, 0 is best
    mean_error, std_ratio, spectrum_log_error
                           statistics of the generated frames vs the data (per channel mean, standard
                           deviation, spatial power spectrum); the only scores of generation, which has
                           no reference trajectory
"""

import argparse
import json
import os
from pathlib import Path

import torch

from echo.data import build_loaders, unpack
from echo.encoders import load_autoencoder
from echo.model import frame_mask, known_frames, latent_context, load_echo, predict, task_mask
from echo.utils import crps_ensemble, relative_l2, relative_l2_per_step, rmsce, spread_skill_ratio


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="ECHO checkpoint (best.pt or last.pt)")
    p.add_argument("--task", default="forecast", choices=["forecast", "backward", "interpolation", "generation"])
    p.add_argument("--autoencoder", help="override the autoencoder checkpoint stored in the ECHO checkpoint")
    p.add_argument("--data-root", default=os.environ.get("ECHO_DATA_ROOT"), help="datasets root (default: $ECHO_DATA_ROOT)")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--num-frames", type=int, help="physical frames per window (default: training window; "
                                                  "longer windows for forecasting only)")
    p.add_argument("--known-frames", type=int, help="forecast / backward: physical frames given to the model (forecast: "
                                                    "the first ones, backward: the last ones; default: as in training)")
    p.add_argument("--interpolation-step", type=int, help="interpolation: every n-th latent frame is known (default: as trained)")
    p.add_argument("--members", type=int, default=1, help="samples per window (>1 adds CRPS and spread-skill ratio)")
    p.add_argument("--sampling-steps", type=int, default=10)
    p.add_argument("--method", default="midpoint", choices=["midpoint", "euler"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-batches", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", help="JSON file for the results (default: next to the checkpoint)")
    return p.parse_args()


def radial_spectrum(u: torch.Tensor) -> torch.Tensor:
    """Spatial power spectrum per channel and integer wavenumber shell, summed over (B, T): (C, K).

    Only the full shells are kept (|k| <= N / 2 on the smallest axis): the corners of the Fourier box hold
    almost no power in smooth fields, and their log ratios would dominate the error."""
    space = u.shape[2:-1]
    dims = tuple(range(2, 2 + len(space)))
    power = torch.fft.fftn(u.float(), dim=dims).abs().square().sum((0, 1)).reshape(-1, u.shape[-1])
    freqs = [torch.fft.fftfreq(n, 1 / n, device=u.device) for n in space]
    shell = torch.stack(torch.meshgrid(*freqs, indexing="ij")).norm(dim=0).round().long().flatten()
    spectrum = torch.zeros(int(shell.max()) + 1, u.shape[-1], device=u.device).index_add_(0, shell, power)
    return spectrum[:min(space) // 2 + 1].T


class Statistics:
    """Running per-channel moments (and spectra on grids) of a set of windows (B, T, *space, C)."""

    def __init__(self):
        self.sum = self.sumsq = self.spectrum = None
        self.count = self.fields = 0

    def add(self, u: torch.Tensor):
        flat = u.float().flatten(0, -2)
        s, sq = flat.sum(0).double(), flat.square().sum(0).double()
        self.sum, self.sumsq = (s, sq) if self.sum is None else (self.sum + s, self.sumsq + sq)
        self.count += flat.shape[0]
        if u.ndim >= 5:  # 2D / 3D grid
            spec = radial_spectrum(u).double()
            self.spectrum = spec if self.spectrum is None else self.spectrum + spec
            self.fields += u.shape[0] * u.shape[1]

    def moments(self):
        mean = self.sum / self.count
        return mean, (self.sumsq / self.count - mean.square()).clamp(min=0).sqrt()


def generation_metrics(gen: Statistics, data: Statistics) -> dict:
    (m_gen, s_gen), (m_data, s_data) = gen.moments(), data.moments()
    metrics = {
        "mean_error": ((m_gen - m_data).abs() / s_data.clamp(min=1e-8)).mean().item(),   # in data standard deviations
        "std_ratio": (s_gen / s_data.clamp(min=1e-8)).mean().item(),                     # 1 is best
    }
    if gen.spectrum is not None:  # mean |log10| ratio of the mean spectra per field, 1 <= |k| <= N / 2
        ratio = (gen.spectrum[:, 1:] / gen.fields).clamp(min=1e-30) / (data.spectrum[:, 1:] / data.fields).clamp(min=1e-30)
        metrics["spectrum_log_error"] = ratio.log10().abs().mean().item()
    return metrics


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    net, ckpt = load_echo(args.checkpoint, device)
    ae = load_autoencoder(args.autoencoder or ckpt["autoencoder"], device)

    data = dict(ckpt["data"])
    if args.data_root:
        data["root"] = args.data_root
    window = ckpt["window"]
    num_frames = args.num_frames or data["num_frames"]
    frames = ae.latent_shape(num_frames)[0]
    if args.task != "forecast" and frames != window:
        raise ValueError(f"--task {args.task} runs on the training window ({data['num_frames']} frames)")
    f = ae.time_factor
    context, known = ckpt["context_frames"], None
    if args.task in ("forecast", "backward"):   # given physical frames <-> known latent frames
        if args.known_frames:
            context, known = latent_context(args.task, args.known_frames, num_frames, frames, f), args.known_frames
        else:
            known = known_frames(args.task, context, num_frames, frames, f)
        print(f"{args.task}: {known} given frames -> {context} known latent frames", flush=True)
    mask_kwargs = dict(context=context, step=args.interpolation_step or ckpt.get("interpolation_step", 2))
    trained = ckpt.get("tasks", ["forecast"])
    if args.task not in trained and "random" not in trained:
        print(f"Warning: the model was trained on {trained}, not on {args.task}", flush=True)

    loader = build_loaders(data, {"batch_size": args.batch_size, "num_workers": 4}, num_frames=num_frames,
                           splits=[args.split])[args.split]
    if loader is None:
        raise ValueError(f"Split '{args.split}' not found for {data['name']}")

    ds = loader.dataset
    mean = ds.mean.to(device) if getattr(ds, "mean", None) is not None else None
    std = ds.std.to(device) if getattr(ds, "std", None) is not None else None

    def to_raw(x: torch.Tensor) -> torch.Tensor:
        """Normalised fields (..., C) -> raw physical units."""
        return x if mean is None else x * std + mean

    generator = torch.Generator(device).manual_seed(args.seed)
    kw = dict(steps=args.sampling_steps, method=args.method, generator=generator)
    totals, squares, per_step, count = {}, {}, None, 0
    gen_stats, data_stats = Statistics(), Statistics()
    for i, batch in enumerate(loader):
        if args.max_batches and i >= args.max_batches:
            break
        u, coords, params = unpack(batch, device)
        B, T = u.shape[:2]
        mask = task_mask(args.task, B, frames, device=device, **mask_kwargs)
        if args.task == "forecast":      # every frame that was not given, including frames decoded from a known
            scored = torch.arange(T, device=device) >= known   # latent but not seen by the encoder
        elif args.task == "backward":
            scored = torch.arange(T, device=device) < T - known
        else:
            scored = frame_mask(mask[:1], T, f)[0].bool()
        members = []
        for _ in range(args.members):
            with autocast():
                members.append(predict(net, ae, u, coords, params, mask, window, **kw)[0][:, scored])
        ens, target = to_raw(torch.stack(members).float()), to_raw(u[:, scored].float())
        count += B
        for member in ens:
            gen_stats.add(member)
        data_stats.add(target)
        if args.task == "generation":  # no reference trajectory: statistics only
            print(f"[batch {i:4d}] " + "  ".join(f"{k}={v:.4f}" for k, v in generation_metrics(gen_stats, data_stats).items()),
                  flush=True)
            continue

        with autocast():
            recon = to_raw(ae.decode(ae.encode(u, coords), coords, num_frames=T).float())
        member_errors = torch.stack([relative_l2(m, target, reduce=False) for m in ens])     # (M, B)
        metrics = {
            "rel_l2": member_errors.mean(0),                       # error of a sample, averaged over the samples
            "autoencoder_rel_l2": relative_l2(recon[:, scored], target, reduce=False),
        }
        if args.members > 1:
            metrics["ensemble_mean_rel_l2"] = relative_l2(ens.mean(0), target, reduce=False)
            metrics["fcrps"] = crps_ensemble(ens, target)
            metrics["ssr"] = spread_skill_ratio(ens, target)
            metrics["rmsce"] = rmsce(ens, target)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v.sum().item()
        squares["rel_l2"] = squares.get("rel_l2", 0.0) + metrics["rel_l2"].square().sum().item()
        steps = torch.stack([relative_l2_per_step(m, target) for m in ens]).mean(0).sum(0)
        per_step = steps if per_step is None else per_step + steps
        print(f"[batch {i:4d}] " + "  ".join(f"{k}={totals[k] / count:.4f}" for k in totals), flush=True)

    results = {
        "checkpoint": str(args.checkpoint), "dataset": data["name"], "split": args.split, "task": args.task,
        "num_windows": count, "num_frames": num_frames, "generated_frames": scored.nonzero().squeeze(1).tolist(),
        "members": args.members, "sampling_steps": args.sampling_steps, "scale": "raw",
        "known_frames": known, "known_latent_frames": context if known is not None else None,
    }
    if args.task != "generation":
        results.update({k: v / count for k, v in totals.items()})
        results["rel_l2_std"] = (squares["rel_l2"] / count - results["rel_l2"] ** 2) ** 0.5   # over windows
    results.update(generation_metrics(gen_stats, data_stats))   # statistics of the generated frames vs the data
    if per_step is not None:
        results["rel_l2_per_step"] = (per_step / count).tolist()
    out = Path(args.output or Path(args.checkpoint).with_name(f"eval_{args.split}_{args.task}_{num_frames}frames.json"))
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k not in ("rel_l2_per_step", "generated_frames")}, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

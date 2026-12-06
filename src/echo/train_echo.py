"""Stage 2: train the ECHO flow-matching model in the latent space of a frozen autoencoder.

    echo-train data=active_matter autoencoder=runs/autoencoder/active_matter/<run>/best.pt
    echo-train data=active_matter autoencoder=<ckpt> tasks=[forecast]      # forecasting only
"""

from pathlib import Path

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from echo.data import build_loaders, latent_loader, unpack
from echo.encoders import load_autoencoder
from echo.model import TASKS, Echo, EchoConfig, condition_latents, flow_matching_loss, frame_mask, mixed_mask, predict, task_mask
from echo.trainer import Trainer
from echo.utils import init_distributed, is_main, relative_l2, seed_everything

CONDITIONAL_TASKS = ("forecast", "backward", "interpolation")   # tasks scored during validation
MASKED_ENCODING_TASKS = ("backward", "interpolation", "random")  # known frames may follow frames to generate


class EchoTrainer(Trainer):
    monitor = "val/rel_l2"  # mean over the validation tasks

    def __init__(self, cfg, net, autoencoder, window: int):
        super().__init__(cfg, net, stage="echo")
        self.autoencoder = autoencoder.to(self.device)
        self.window = window
        self.param_names = list(cfg.data.get("params") or [])
        self.tasks = list(cfg.tasks)
        self.val_tasks = [t for t in CONDITIONAL_TASKS if t in self.tasks] or ["forecast"]
        self.mask_kwargs = dict(context=cfg.context_frames, step=cfg.interpolation_step, ratio=cfg.mask_ratio)

    # ------------------------------------------------------------------ data
    def masks(self, batch: int) -> torch.Tensor:
        return mixed_mask(self.tasks, batch, self.window, device=self.device, **self.mask_kwargs)

    @torch.no_grad()
    def encode(self, u, coords, mask=None):
        with self.autocast():
            if mask is None:
                return self.autoencoder.encode(u, coords).float()
            return condition_latents(self.autoencoder, u, coords, mask).float()

    @torch.no_grad()
    def encode_dataset(self, loader):
        """Encode this process' share of the training set once (bf16 latents kept on the CPU)."""
        latents, params = [], []
        for batch in loader:
            u, coords, p = unpack(batch, self.device)
            latents.append(self.encode(u, coords).to(torch.bfloat16).cpu())
            if p is not None:
                params.append(p.cpu())
        latents = torch.cat(latents)
        if is_main():
            print(f"Cached {latents.shape[0]} latent windows of shape {tuple(latents.shape[1:])} "
                  f"({latents.numel() * 2 / 1e9:.2f} GB)", flush=True)
        return latents, torch.cat(params) if params else None

    def set_param_stats(self, params: torch.Tensor):
        """Standardisation of the conditioning parameters, over the training samples of all processes."""
        p = params.float().to(self.device)
        if not torch.isfinite(p).all():
            bad = [n for n, ok in zip(self.param_names, torch.isfinite(p).all(0).tolist()) if not ok]
            raise ValueError(f"Non-finite values for parameters {bad} (log10 of a value <= 0? check data.log_params)")
        stats = torch.cat([p.sum(0), p.square().sum(0), torch.tensor([p.shape[0]], device=self.device)])
        if dist.is_initialized():
            dist.all_reduce(stats)
        n = stats[-1]
        mean = stats[:p.shape[1]] / n
        std = (stats[p.shape[1]:-1] / n - mean.square()).clamp(min=0).sqrt()
        for module in filter(None, (self.model, self.ema)):
            module.param_mean.copy_(mean)
            module.param_std.copy_(torch.where(std > 1e-6 * mean.abs().clamp(min=1), std, torch.ones_like(std)))

    # ------------------------------------------------------------------ steps
    def train_step(self, batch):
        if isinstance(batch, dict):
            u, coords, params = unpack(batch, self.device)
            mask = self.masks(u.shape[0])
            z = self.encode(u, coords, mask)
        else:  # cached latents (only for tasks whose known frames never follow frames to generate)
            z = batch[0].to(self.device, non_blocking=True).float()
            params = batch[1].to(self.device, non_blocking=True) if len(batch) > 1 else None
            mask = self.masks(z.shape[0])
        if params is not None and self.cfg.param_dropout > 0:  # unconditional training on a fraction of samples
            drop = torch.rand(z.shape[0], 1, device=self.device) < self.cfg.param_dropout
            params = torch.where(drop, self.model.param_mean, params)
        with self.autocast():
            return flow_matching_loss(self.net, z, mask, params, self.cfg.loss)

    @torch.no_grad()
    def evaluate(self, loader):
        """Relative L2 error, in physical space, on the generated frames of every validation task."""
        sums, count = {f"val/{t}/{m}": 0.0 for t in self.val_tasks for m in ("rel_l2", "latent_rel_l2")}, 0
        kw = dict(steps=self.cfg.sampling.steps, method=self.cfg.sampling.method)
        for i, batch in enumerate(loader):
            if self.cfg.val_batches and i >= self.cfg.val_batches:
                break
            u, coords, params = unpack(batch, self.device)
            B, T = u.shape[:2]
            for task in self.val_tasks:
                mask = task_mask(task, B, self.window, device=self.device, **self.mask_kwargs)
                with self.autocast():
                    u_pred, z_pred, z = predict(self.eval_model, self.autoencoder, u, coords, params, mask, self.window, **kw)
                frames = frame_mask(mask[:1], T, self.autoencoder.time_factor)[0].bool()
                latents = mask[0].bool()
                sums[f"val/{task}/rel_l2"] += relative_l2(u_pred[:, frames], u[:, frames]).item() * B
                sums[f"val/{task}/latent_rel_l2"] += relative_l2(z_pred[:, latents], z[:, latents]).item() * B
            count += B
        metrics = {k: v / max(count, 1) for k, v in sums.items()}
        metrics["val/rel_l2"] = sum(metrics[f"val/{t}/rel_l2"] for t in self.val_tasks) / len(self.val_tasks)
        return metrics

    def checkpoint_extra(self):
        return {
            "kind": "echo",
            "autoencoder": str(Path(self.cfg.autoencoder).resolve()),
            "window": self.window,
            "tasks": self.tasks,
            "context_frames": self.cfg.context_frames,
            "interpolation_step": self.cfg.interpolation_step,
            "data": OmegaConf.to_container(self.cfg.data, resolve=True),
        }


@hydra.main(version_base=None, config_path="configs", config_name="train_echo")
def main(cfg: DictConfig) -> float:
    seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    _, local_rank, world = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    autoencoder = load_autoencoder(cfg.autoencoder, device=device)
    window = autoencoder.latent_shape(cfg.data.num_frames)[0]
    unknown = [t for t in cfg.tasks if t not in TASKS]
    if not cfg.tasks or unknown:
        raise ValueError(f"tasks={list(cfg.tasks)}: choose among {list(TASKS)}")
    for task in cfg.tasks:  # fails early on a context or step that leaves nothing to generate
        task_mask(task, 1, window, context=cfg.context_frames, step=cfg.interpolation_step, ratio=cfg.mask_ratio)

    loaders = build_loaders(cfg.data, cfg.loader, distributed=world > 1)
    param_names = list(cfg.data.get("params") or [])
    token_dim = autoencoder.compressor.cfg.token_dim
    net = Echo(EchoConfig.from_dict({**OmegaConf.to_container(cfg.model, resolve=True),
                                     "latent_dim": token_dim, "num_params": len(param_names),
                                     "num_axes": len(autoencoder.latent_shape(cfg.data.num_frames))}))
    trainer = EchoTrainer(cfg, net, autoencoder, window)

    train_loader, params = loaders["train"], None
    cache = cfg.cache_latents and not any(t in MASKED_ENCODING_TASKS for t in cfg.tasks)
    if cfg.cache_latents and not cache and is_main():
        print("Latents are encoded at every step: backward, interpolation and random masks need the known frames "
              "encoded without the frames to generate.", flush=True)
    if cache:
        latents, params = trainer.encode_dataset(train_loader)
        train_loader = latent_loader(latents, params, cfg.loader.batch_size)
    if param_names and not cfg.train.resume:
        if params is None:
            params = torch.cat([unpack(b, "cpu")[2] for _, b in zip(range(200), loaders["train"])])
        trainer.set_param_stats(params)
    return trainer.fit(train_loader, loaders["val"])


if __name__ == "__main__":
    main()

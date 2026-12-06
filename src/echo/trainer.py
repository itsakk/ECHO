"""Generic training loop shared by the autoencoder and ECHO trainers.

AdamW (no weight decay on biases / norms), linear warmup + cosine decay, bf16 autocast,
gradient clipping, optional EMA, DDP, `last.pt` / `best.pt` checkpoints and resume.
"""

import copy
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from echo.utils import all_reduce_mean, init_distributed, is_main, seed_everything, unwrap


def resolve_run_dir(cfg, stage: str) -> Path:
    """<out_dir>/<stage>/<dataset>/<run_name>, identical on every process."""
    name = cfg.get("run_name") or os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")
    run_dir = [str(Path(cfg.out_dir) / stage / cfg.data.name / str(name))]
    if dist.is_initialized():
        dist.broadcast_object_list(run_dir, src=0)
    path = Path(run_dir[0])
    if is_main():
        path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, path / "config.yaml")
    return path


class Trainer:
    monitor = "val/loss"  # metric used to select best.pt (lower is better)

    def __init__(self, cfg, model: torch.nn.Module, stage: str):
        self.cfg = cfg
        self.train_cfg = cfg.train
        self.rank, self.local_rank, self.world = init_distributed()
        self.distributed = self.world > 1
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        self.run_dir = resolve_run_dir(cfg, stage)

        self.model = model.to(self.device)
        # the EMA copy is made before compiling (compiled methods hold references to the module they came from)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False) if self.train_cfg.ema else None
        net = self.model
        if self.distributed:  # broadcasts rank 0's weights and buffers to every process
            net = DistributedDataParallel(net, device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                                          gradient_as_bucket_view=True)
        if self.train_cfg.compile:
            net = self.compile(net)
        self.net = net
        evaluated = self.ema if self.ema is not None else self.model
        self._eval_model = self.compile(evaluated) if self.train_cfg.compile else evaluated
        # identical initialisation everywhere, different noise / masks / point subsets per process
        seed_everything(cfg.seed + self.rank)

        decay, no_decay = [], []
        for p in self.model.parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 else no_decay).append(p)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.train_cfg.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=self.train_cfg.lr, betas=tuple(self.train_cfg.betas), fused=self.device.type == "cuda",
        )
        self.scheduler = None
        self.epoch, self.step, self.best = 0, 0, math.inf
        self._resume_state, self._stop = None, False
        if self.train_cfg.resume:
            self._load_for_resume(self.train_cfg.resume)

        self.wandb = None
        if cfg.wandb.enabled and is_main():
            import wandb
            self.wandb = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode,
                                    name=self.run_dir.name, dir=str(self.run_dir), resume="allow",
                                    config=OmegaConf.to_container(cfg, resolve=True), tags=[stage, cfg.data.name])

    # ------------------------------------------------------------------ to implement
    def train_step(self, batch) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        raise NotImplementedError

    def checkpoint_extra(self) -> dict:
        return {}

    def compile(self, net: torch.nn.Module) -> torch.nn.Module:
        """torch.compile when train.compile is set, for training and for evaluation (subclasses may compile
        only parts of the model)."""
        return torch.compile(net)

    # ------------------------------------------------------------------ helpers
    @property
    def eval_model(self) -> torch.nn.Module:
        """The EMA weights if kept, else the model (compiled when train.compile is set)."""
        return self._eval_model

    def autocast(self):
        if not self.train_cfg.amp or self.device.type != "cuda":
            return nullcontext()
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def _lr_lambda(self, total_steps: int):
        warmup, base, low = self.train_cfg.warmup_steps, self.train_cfg.lr, self.train_cfg.lr_min

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            return (low + (base - low) * 0.5 * (1 + math.cos(math.pi * progress))) / base
        return factor

    @torch.no_grad()
    def _update_ema(self):
        decay = self.train_cfg.ema_decay
        ema_params = [p for p in self.ema.parameters()]
        params = [p.detach() for p in self.model.parameters()]
        torch._foreach_lerp_(ema_params, params, 1 - decay)
        for b_ema, b in zip(self.ema.buffers(), self.model.buffers()):
            b_ema.copy_(b)

    def log(self, metrics: dict):
        if not is_main():
            return
        text = "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        print(f"[epoch {self.epoch:4d} | step {self.step:7d}] {text}", flush=True)
        if self.wandb is not None:
            self.wandb.log(metrics, step=self.step)

    # ------------------------------------------------------------------ checkpoints
    def save(self, name: str):
        if not is_main():
            return
        ckpt = {
            "format": "echo",
            "model_config": unwrap(self.model).config(),
            "model": unwrap(self.model).state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "epoch": self.epoch, "epoch_complete": not self._stop, "step": self.step, "best": self.best,
            "config": OmegaConf.to_container(self.cfg, resolve=True),
            **self.checkpoint_extra(),
        }
        tmp = self.run_dir / f"{name}.tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, self.run_dir / f"{name}.pt")

    def _load_for_resume(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        if self.ema is not None and ckpt.get("ema") is not None:
            self.ema.load_state_dict(ckpt["ema"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        # an epoch cut short by train.time_limit_h is run again from its start
        self.epoch = ckpt["epoch"] + (1 if ckpt.get("epoch_complete", True) else 0)
        self.step, self.best = ckpt["step"], ckpt["best"]
        self._resume_state = ckpt.get("scheduler")
        if is_main():
            print(f"Resumed from {path} at epoch {self.epoch}", flush=True)

    def _out_of_time(self, deadline) -> bool:
        """Same answer on every process (rank 0's clock decides)."""
        flag = torch.tensor(float(time.time() > deadline), device=self.device)
        if self.distributed:
            dist.broadcast(flag, src=0)
        return bool(flag.item())

    # ------------------------------------------------------------------ main loop
    def fit(self, train_loader, val_loader=None):
        epochs = self.train_cfg.epochs
        limit = self.train_cfg.get("time_limit_h")
        deadline = time.time() + 3600 * limit if limit else None
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda(epochs * len(train_loader)))
        if self._resume_state is not None:
            self.scheduler.load_state_dict(self._resume_state)
        if is_main():
            n = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"{n / 1e6:.2f}M trainable parameters, {len(train_loader)} batches/epoch, run dir: {self.run_dir}", flush=True)

        while self.epoch < epochs:
            self.net.train()
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(self.epoch)
            total, count, start = torch.zeros((), device=self.device), 0, time.time()
            for batch in train_loader:
                loss = self.train_step(batch)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.train_cfg.clip_grad:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.clip_grad)
                self.optimizer.step()
                self.scheduler.step()
                if self.ema is not None:
                    self._update_ema()
                total += loss.detach().float()
                count += 1
                self.step += 1
                if deadline is not None and self.step % 20 == 0 and self._out_of_time(deadline):
                    self._stop = True
                    break

            metrics = all_reduce_mean({"train/loss": total.item() / max(count, 1)}, self.device)
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            metrics["epoch_time_s"] = time.time() - start
            metrics["steps_per_s"] = count / metrics["epoch_time_s"]
            last = self.epoch == epochs - 1 or self._stop
            if val_loader is not None and (self.epoch % self.train_cfg.eval_every == 0 or last):
                val_start = time.time()
                val = all_reduce_mean(self.evaluate(val_loader), self.device)
                metrics.update(val)
                metrics["val_time_s"] = time.time() - val_start
                if val.get(self.monitor, math.inf) < self.best:
                    self.best = val[self.monitor]
                    self.save("best")
            self.log(metrics)
            self.save("last")
            if self._stop:
                if is_main():
                    print(f"Stopped after {limit} h (train.time_limit_h); continue with train.resume={self.run_dir / 'last.pt'}",
                          flush=True)
                break
            self.epoch += 1

        if self.wandb is not None:
            self.wandb.finish()
        if self.distributed:
            dist.barrier()
            dist.destroy_process_group()
        return self.best

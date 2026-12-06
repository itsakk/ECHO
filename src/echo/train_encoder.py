"""Stage 1: train the spatio-temporal autoencoder.

    echo-train-encoder data=active_matter encoder=regular
    echo-train-encoder data=gray_scott_reaction_diffusion encoder=irregular subsample.in_ratio=[0.05,0.5]

Fine-tuning an existing autoencoder (e.g. to reconstruct the full field from 50-100 % of the input
points) uses the same command:

    echo-train-encoder data=<dataset> encoder=irregular init_from=runs/.../best.pt \
        subsample.in_ratio=[0.5,1.0] train.lr=1e-4 train.epochs=3
"""

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig

from echo.data import build_loaders, subsample_points, unpack
from echo.encoders import build_autoencoder, load_autoencoder
from echo.trainer import Trainer
from echo.utils import init_distributed, relative_l2, seed_everything, unwrap


class AutoencoderTrainer(Trainer):
    monitor = "val/rel_l2"

    def train_step(self, batch):
        u, coords, _ = unpack(batch, self.device)
        sub = self.cfg.subsample
        if self.model.type == "irregular":
            u_in, c_in, u_out, c_out = subsample_points(u, coords, sub.in_ratio, sub.out_ratio)
        else:
            u_in, c_in, u_out, c_out = u, coords, u, coords
        with self.autocast():
            pred = self.net(u_in, c_in, c_out)
        return relative_l2(pred.float(), u_out)

    @torch.no_grad()
    def evaluate(self, loader):
        model = self.eval_model
        total, count = 0.0, 0
        for i, batch in enumerate(loader):
            if self.cfg.val_batches and i >= self.cfg.val_batches:
                break
            u, coords, _ = unpack(batch, self.device)
            with self.autocast():
                pred = model(u, coords, coords)
            total += relative_l2(pred.float(), u).item() * u.shape[0]
            count += u.shape[0]
        return {"val/rel_l2": total / max(count, 1)}

    def checkpoint_extra(self):
        return {"kind": "autoencoder"}

    def compile(self, net):
        """Compile the compressor only: its shapes are fixed, while the number of points seen by the ContConv
        layers changes at every step. The compiled methods live on the module (same state_dict, also used by
        evaluation). About 2x faster compressor and 40 % less memory; the first step takes 1-2 min longer."""
        comp = unwrap(net).compressor
        if not getattr(comp, "compiled", False):
            comp.encode, comp.decode = torch.compile(comp.encode), torch.compile(comp.decode)
            comp.compiled = True
        return net


def coordinate_bounds(coords):
    """Per-axis (min, max) of the coordinates of a batch, agreed on by all processes."""
    if coords is None or not coords.numel():
        return None
    flat = coords.flatten(0, -2).float()
    lo, hi = flat.amin(0), flat.amax(0)
    if dist.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
        lo, hi = lo.to(device), hi.to(device)
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return lo.tolist(), hi.tolist()


@hydra.main(version_base=None, config_path="configs", config_name="train_encoder")
def main(cfg: DictConfig) -> float:
    seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    _, _, world = init_distributed()
    loaders = build_loaders(cfg.data, cfg.loader, distributed=world > 1)

    if cfg.init_from:
        model = load_autoencoder(cfg.init_from, frozen=False)
    else:
        u, coords, _ = unpack(next(iter(loaders["train"])), "cpu")      # (B, T, *space, C / D)
        point_features, bounds = None, coordinate_bounds(coords)
        if cfg.encoder.type == "irregular" and coords is not None:  # entries after the coordinates = point features
            grid = cfg.encoder.grid
            dim = 3 if grid.get("grid_type", "euclidean") == "spherical" else len(grid.size)
            point_features, bounds = coords.shape[-1] - dim, coordinate_bounds(coords[..., :dim])
        model = build_autoencoder(cfg.encoder, channels=u.shape[-1], image_size=list(u.shape[2:-1]),
                                  coord_bounds=bounds, point_features=point_features)
    trainer = AutoencoderTrainer(cfg, model, stage="autoencoder")
    return trainer.fit(loaders["train"], loaders["val"])


if __name__ == "__main__":
    main()

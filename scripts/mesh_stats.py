"""Normalisation statistics (stats.yaml) and coordinate bounds of a mesh dataset (echo.data.MeshDataset).

    python scripts/mesh_stats.py --root $ECHO_DATA_ROOT/eagle --layout eagle --fields VX VY PS PG --time-stride 10

Reads the training split, every `time-stride`-th frame, and writes <root>/stats.yaml with the mean and std of
every field; prints the bounding box of the node positions (for encoder.grid.coord_min / coord_max).
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from echo.data import MeshDataset


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--layout", default="h5", choices=["h5", "eagle"])
    p.add_argument("--fields", nargs="+", required=True)
    p.add_argument("--time-stride", type=int, default=1)
    p.add_argument("--max-trajectories", type=int)
    args = p.parse_args()

    ds = MeshDataset(args.root, "train", num_frames=1, normalize=False, fields=args.fields, layout=args.layout,
                     max_trajectories=args.max_trajectories)
    split = np.cumsum([0] + ds.trajectories[0].channels)
    total = sq = count = 0
    lo, hi = np.inf, -np.inf
    for traj in ds.trajectories:
        data = traj.read(np.arange(0, traj.length, args.time_stride))
        x = data["fields"].reshape(-1, data["fields"].shape[-1]).astype(np.float64)
        total, sq, count = total + x.sum(0), sq + np.square(x).sum(0), count + len(x)
        pos = data["pos"].reshape(-1, data["pos"].shape[-1])
        lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
    mean, std = total / count, np.sqrt(sq / count - (total / count) ** 2)
    stats = {"mean": {n: mean[a:b].tolist() for n, a, b in zip(args.fields, split[:-1], split[1:])},
             "std": {n: std[a:b].tolist() for n, a, b in zip(args.fields, split[:-1], split[1:])}}
    (args.root / "stats.yaml").write_text(yaml.safe_dump(stats))
    print(f"{len(ds.trajectories)} trajectories, stats written to {args.root / 'stats.yaml'}: {stats}")
    print(f"coordinates: min {lo.tolist()}, max {hi.tolist()}")


if __name__ == "__main__":
    main()

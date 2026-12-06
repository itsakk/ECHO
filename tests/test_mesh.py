"""Mesh loader: trajectories with different node counts, batches, and one autoencoder pass."""

import h5py
import numpy as np
import torch
import yaml

from echo.data import build_loaders, subsample_points, unpack
from echo.encoders import build_autoencoder


def make_mesh_dataset(root, nodes=(40, 47), frames=12):
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        d = root / "mesh" / "data" / split
        d.mkdir(parents=True)
        with h5py.File(d / f"mesh_{split}.h5", "w") as f:
            for k, n in enumerate(nodes):
                g = f.create_group(str(k))
                g["pos"] = np.repeat(rng.uniform([0, 0], [1.6, 0.41], (n, 2))[:, :, None], frames, 2).astype(np.float32)
                g["velocity"] = rng.normal(size=(n, 2, frames)).astype(np.float32)
                g["pressure"] = rng.normal(size=(n, 1, frames)).astype(np.float32)
                g["node_type"] = np.repeat(rng.choice([0, 6], size=(n, 1, 1)), frames, 2).astype(np.int32)
    stats = {"mean": {"velocity": [0.0, 0.0], "pressure": [0.0]}, "std": {"velocity": [1.0, 1.0], "pressure": [1.0]}}
    (root / "mesh" / "stats.yaml").write_text(yaml.safe_dump(stats))


def test_mesh_loader_and_autoencoder(tmp_path):
    make_mesh_dataset(tmp_path)
    data = {"root": str(tmp_path), "name": "mesh", "format": "mesh", "num_frames": 4, "window_stride": 2}
    loaders = build_loaders(data, {"batch_size": 2})
    assert len(loaders["train"].dataset) == 2 * 5 and len(loaders["val"].dataset) == 2 * 3
    train = loaders["train"].dataset                                  # windows 0-4: 1st mesh, 5-9: 2nd mesh
    u, coords, params = unpack(train.collate([train[0], train[5]]), "cpu")
    assert u.shape == (2, 4, 40, 3) and coords.shape == (2, 4, 40, 2) and params is None
    full = loaders["val"].dataset[3]                                  # a sample keeps every node (2nd mesh)
    assert full["fields"].shape == (4, 47, 3)
    v1, v2 = (unpack(loaders["val"].dataset.collate([loaders["val"].dataset[i] for i in (0, 4)]), "cpu")[0] for _ in range(2))
    assert torch.equal(v1, v2)                                       # evaluation subsets are fixed

    ae = build_autoencoder({"type": "irregular", "grid": {"size": [16, 8], "coord_min": [0, 0], "coord_max": [1.6, 0.41]},
                            "compressor": {"init_dim": 8, "max_dim": 16, "token_dim": 4, "num_groups": 4,
                                           "pad_mode": "constant", "layers": ["compress_space", "compress_time"]}},
                           channels=3)
    u_in, c_in, u_out, c_out = subsample_points(u, coords, [0.5, 1.0], [1.0, 1.0])
    out = ae(u_in, c_in, c_out)
    assert out.shape == u_out.shape and torch.isfinite(out).all()


def test_mesh_point_features(tmp_path):
    """Node types and wall distances ride after the coordinates and reach the encoder and decoder."""
    make_mesh_dataset(tmp_path)
    data = {"root": str(tmp_path), "name": "mesh", "format": "mesh", "num_frames": 4, "window_stride": 2,
            "point_features": ["node_type", "wall_distance"]}
    u, coords, _ = unpack(next(iter(build_loaders(data, {"batch_size": 2})["train"])), "cpu")
    assert coords.shape[-1] == 2 + 4 + 2
    feats = coords[0, 0, :, 2:]
    assert torch.equal(feats[:, :4].sum(-1), torch.ones(len(feats)))          # one-hot
    assert torch.allclose(feats[feats[:, 3] == 1, 4], torch.ones(1))           # wall nodes: distance 0
    ae = build_autoencoder({"type": "irregular", "grid": {"size": [16, 8], "coord_min": [0, 0], "coord_max": [1.6, 0.41],
                                                          "point_features": 6},
                            "compressor": {"init_dim": 8, "max_dim": 16, "token_dim": 4, "num_groups": 4,
                                           "pad_mode": "constant", "layers": ["compress_space", "compress_time"]}},
                           channels=3)
    out = ae(u, coords, coords)
    assert out.shape == u.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    assert ae.grid.decoder.point_head[-1].weight.grad.abs().sum() > 0          # the decoder head is trained


def make_eagle_dataset(root, nodes=(30, 36), frames=10):
    """EAGLE layout: splits/*.txt list simulation folders holding an uncompressed sim.npz; some nodes move."""
    rng = np.random.default_rng(0)
    (root / "eagle" / "splits").mkdir(parents=True)
    for split in ("train", "valid", "test"):
        names = []
        for k, n in enumerate(nodes):
            d = root / "eagle" / split / str(k)
            d.mkdir(parents=True)
            pos = np.repeat(rng.uniform(-1, 1, (1, n, 2)), frames, 0)
            pos[:, :4] += np.linspace(0, 0.5, frames)[:, None, None]                 # the first 4 nodes move
            mask = np.zeros((frames, n), np.int8)
            mask[:, :4] = 6
            np.savez(d / "sim.npz", pointcloud=pos.astype(np.float32), mask=mask,
                     **{k: rng.normal(size=(frames, n)).astype(np.float32) for k in ("VX", "VY", "PS", "PG")})
            names.append(f"{split}/{k}")
        (root / "eagle" / "splits" / f"{split}.txt").write_text("\n".join(names))
    stats = {"mean": {k: [0.0] for k in ("VX", "VY", "PS", "PG")}, "std": {k: [1.0] for k in ("VX", "VY", "PS", "PG")}}
    (root / "eagle" / "stats.yaml").write_text(yaml.safe_dump(stats))


def test_eagle_moving_mesh(tmp_path):
    """EAGLE read in place; moving nodes give per-frame coordinates that reach the encoder."""
    make_eagle_dataset(tmp_path)
    data = {"root": str(tmp_path), "name": "eagle", "format": "mesh", "layout": "eagle", "num_frames": 4,
            "window_stride": 3, "fields": ["VX", "VY", "PS", "PG"], "node_types": [0, 2, 4, 5, 6],
            "point_features": ["node_type", "wall_distance"]}
    loaders = build_loaders(data, {"batch_size": 2})
    assert len(loaders["train"].dataset) == 2 * 3 and loaders["val"] is not None
    sample = loaders["train"].dataset[0]
    assert sample["fields"].shape == (4, 30, 4) and sample["coords"].shape == (4, 30, 2 + 5 + 2)
    assert not torch.equal(sample["coords"][0, :4, :2], sample["coords"][1, :4, :2])    # nodes move between frames
    train = loaders["train"].dataset
    u, coords, _ = unpack(train.collate([train[0], train[3]]), "cpu")
    assert u.shape == (2, 4, 30, 4) and coords.shape == (2, 4, 30, 9)
    ae = build_autoencoder({"type": "irregular", "grid": {"size": [8, 8], "coord_min": [-1, -1], "coord_max": [1.6, 1.6],
                                                          "point_features": 7},
                            "compressor": {"init_dim": 8, "max_dim": 16, "token_dim": 4, "num_groups": 4,
                                           "pad_mode": "constant", "layers": ["compress_space", "compress_time"]}},
                           channels=4)
    out = ae(u, coords, coords)
    assert out.shape == u.shape and torch.isfinite(out).all()

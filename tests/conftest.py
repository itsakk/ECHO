"""Shared fixtures: a tiny dataset in The Well layout (2 fields, 2 parameters)."""

import h5py
import numpy as np
import pytest
import yaml


def write_well_dataset(root, name="gray_scott_reaction_diffusion", n_files=2, n_traj=2, n_time=24, size=16):
    """<root>/<name>/{stats.yaml, data/{train,valid,test}/*.hdf5} with fields A, B and parameters F, k."""
    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, size, dtype=np.float32)
    for split in ("train", "valid", "test"):
        (root / name / "data" / split).mkdir(parents=True)
        for i in range(n_files):
            with h5py.File(root / name / "data" / split / f"file_{i}.hdf5", "w") as f:
                f.attrs["n_spatial_dims"] = 2
                dims = f.create_group("dimensions")
                dims.attrs["spatial_dims"] = ["x", "y"]
                dims["time"], dims["x"], dims["y"] = np.arange(n_time, dtype=np.float32), x, x
                for field in ("A", "B"):
                    data = rng.normal(size=(n_traj, n_time, size, size)).astype(np.float32)
                    f.create_dataset(f"t0_fields/{field}", data=data, chunks=(1, 1, size, size))
                f["scalars/F"] = np.float32(0.01 * (i + 1))
                f["scalars/k"] = np.arange(1, n_traj + 1, dtype=np.float32) * 0.05
    stats = {"mean": {"A": 0.5, "B": -0.5}, "std": {"A": 2.0, "B": 0.5}}
    (root / name / "stats.yaml").write_text(yaml.safe_dump(stats))
    return root


@pytest.fixture
def well_root(tmp_path):
    return write_well_dataset(tmp_path)

"""The Well loader: windows, strides, normalisation, parameters, shared coordinates and point subsampling."""

import h5py
import numpy as np
import torch

from echo.data import WellDataset, build_loaders, subsample_points, unpack

NAME = "gray_scott_reaction_diffusion"


def test_windows_strides_normalisation_and_params(well_root):
    ds = WellDataset(well_root / NAME, "train", num_frames=5, window_stride=3, time_stride=2, space_stride=2,
                     params=["F", "k"], log_params=["k"])
    assert len(ds) == 2 * 2 * 3                                              # files x trajectories x windows (12 frames)
    file, traj, start = ds.windows[-1]
    assert (file, traj, start) == (1, 1, 12)                                 # 4th kept frame of the window list: 6 * 2
    sample = ds[len(ds) - 1]
    assert sample["fields"].shape == (5, 8, 8, 2)
    with h5py.File(ds.files[1], "r") as f:
        raw = np.stack([f["t0_fields/A"][1, 12:22:2, ::2, ::2], f["t0_fields/B"][1, 12:22:2, ::2, ::2]], -1)
    expected = (raw - np.array([0.5, -0.5])) / np.array([2.0, 0.5])
    assert np.allclose(sample["fields"].numpy(), expected, atol=1e-5)
    assert torch.allclose(sample["params"], torch.tensor([0.02, np.log10(0.1)], dtype=torch.float32))


def test_batches_share_the_grid(well_root):
    loaders = build_loaders({"root": str(well_root), "name": NAME, "num_frames": 4, "params": ["F", "k"]},
                            {"batch_size": 3, "num_workers": 0})
    batch = next(iter(loaders["train"]))
    assert batch["fields"].shape == (3, 4, 16, 16, 2) and batch["params"].shape == (3, 2)
    assert batch["coords"].shape == (1, 1, 16, 16, 2)
    u, coords, params = unpack(batch, "cpu")
    assert coords.shape == (3, 4, 16, 16, 2) and coords.stride(0) == 0
    assert torch.allclose(coords[2, 3, :, 0, 0], torch.linspace(-1, 1, 16))  # axis 0 holds x
    # validation windows do not overlap and come in the same order every time
    val = loaders["val"]
    assert len(val.dataset) == 2 * 2 * (24 // 4)
    first = [b["fields"] for _, b in zip(range(2), val)]
    again = [b["fields"] for _, b in zip(range(2), val)]
    assert all(torch.equal(a, b) for a, b in zip(first, again))


def test_subsampling_a_shared_grid():
    grid = torch.rand(1, 1, 8, 6, 2)
    u, coords, _ = unpack({"fields": torch.randn(3, 4, 8, 6, 1), "coords": grid}, "cpu")
    torch.manual_seed(0)
    shared = subsample_points(u, coords, (0.5, 0.5), (1.0, 1.0))
    torch.manual_seed(0)
    copied = subsample_points(u, coords.contiguous(), (0.5, 0.5), (1.0, 1.0))
    assert shared[0].shape == (3, 4, 24, 1)
    assert all(torch.equal(a, b) for a, b in zip(shared, copied))


def test_sphere_coordinates(tmp_path):
    """sphere=True: (longitude, colatitude) axes become xyz on the unit sphere."""
    root = tmp_path / "sw"
    (root / "data" / "train").mkdir(parents=True)
    lon, colat = np.arange(8) * 2 * np.pi / 8, np.arccos(np.polynomial.legendre.leggauss(4)[0])
    with h5py.File(root / "data" / "train" / "sw.hdf5", "w") as f:
        f.attrs["n_spatial_dims"] = 2
        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = ["lon", "colat"]
        dims["lon"], dims["colat"] = lon, colat
        f["t0_fields/height"] = np.zeros((1, 6, 8, 4), np.float32)
    ds = WellDataset(root, "train", num_frames=3, normalize=False, sphere=True)
    xyz = ds.coords
    assert xyz.shape == (8, 4, 3) and torch.allclose(xyz.norm(dim=-1), torch.ones(8, 4))
    assert torch.allclose(xyz[2, :, 1], torch.from_numpy(np.sin(colat)).float(), atol=1e-6)   # lon = pi / 2: y = sin(colat)

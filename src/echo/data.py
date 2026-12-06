"""Data: windows of consecutive frames from HDF5 datasets.

    <root>/<name>/stats.yaml                       per-field mean / std (z-score normalisation)
    <root>/<name>/data/{train,valid,test}/*.hdf5   trajectories

Grids use The Well layout (WellDataset); meshes whose node count changes between trajectories use one
HDF5 group per trajectory (MeshDataset, `format: mesh` in the data config).

Each HDF5 file holds fields of shape (trajectories, time, *space, *components) in the groups
`t0_fields` (scalars), `t1_fields` (vectors), `t2_fields` (tensors) or `fields`, the grid axes in
`dimensions/` and scalar parameters in `scalars/` (see https://github.com/PolymathicAI/the_well).
Batches are dicts:

    fields  (B, T, *space, C)   normalised fields; the components of all fields are stacked as channels
    coords  (1, 1, *space, D)   grid coordinates, shared by the batch
    params  (B, P)              the requested scalar parameters (log10 for `log_params`), if any

Meshes and point clouds have space = (N,) and coords of shape (B, T, N, D) or (1, 1, N, D); static
per-point features (e.g. node types) may follow the D coordinates. Any loader yielding these keys works.
"""

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, DistributedSampler, TensorDataset

FIELD_GROUPS = ("t0_fields", "t1_fields", "t2_fields", "fields")
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


class _Field:
    """One HDF5 field: where it lives, which leading axes it has, and its number of channels."""

    def __init__(self, path: str, dataset: h5py.Dataset, spatial_dims: int):
        self.path, self.name = path, path.split("/")[-1]
        self.has_traj = bool(dataset.attrs.get("sample_varying", True))
        self.has_time = bool(dataset.attrs.get("time_varying", True))
        lead = self.has_traj + self.has_time
        self.space = tuple(dataset.shape[lead:lead + spatial_dims])
        self.channels = int(np.prod(dataset.shape[lead + spatial_dims:]))


class WellDataset(Dataset):
    """Windows of `num_frames` frames (every `time_stride`-th frame) from every trajectory of one split.

    `sphere=True`: the two grid axes are longitude and colatitude in radians, and coords are the points' xyz
    on the unit sphere (for encoder.grid.grid_type=spherical)."""

    def __init__(self, root: str | Path, split: str = "train", num_frames: int = 10, window_stride: int = 1,
                 time_stride: int = 1, space_stride: int = 1, time_range: Sequence[int] | None = None,
                 normalize: bool = True, params: Sequence[str] = (), log_params: Sequence[str] = (),
                 max_trajectories: int | None = None, sphere: bool = False):
        root = Path(root)
        self.files = sorted((root / "data" / SPLIT_DIRS[split]).glob("*.hdf5"))
        if not self.files:
            raise FileNotFoundError(f"No HDF5 files in {root / 'data' / SPLIT_DIRS[split]}")
        self.num_frames, self.time_stride, self.space_stride = num_frames, time_stride, space_stride
        self.param_names = list(params or [])

        with h5py.File(self.files[0], "r") as f:
            d = int(f.attrs.get("n_spatial_dims", 2))
            self.fields = [_Field(f"{g}/{name}", f[g][name], d) for g in FIELD_GROUPS if g in f
                           for name in sorted(f[g]) if isinstance(f[g][name], h5py.Dataset)]
            if not self.fields:
                raise ValueError(f"No fields found in {self.files[0]}")
            axes = self._space_axes(f, d, self.fields[0].space)
        axes = [a[::space_stride] for a in axes]
        self.space = tuple(len(a) for a in axes)
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        if sphere:
            if len(axes) != 2:
                raise ValueError("sphere=True needs two grid axes: longitude and colatitude")
            lon, colat = grid[..., 0], grid[..., 1]
            grid = np.stack([np.sin(colat) * np.cos(lon), np.sin(colat) * np.sin(lon), np.cos(colat)], -1)
        self.coords = torch.from_numpy(grid.astype(np.float32))
        self.channels = sum(field.channels for field in self.fields)

        self.mean = self.std = None
        if normalize:
            stats = OmegaConf.to_container(OmegaConf.load(root / "stats.yaml"))
            self.mean = torch.tensor(np.concatenate([np.ravel(stats["mean"][f.name]) for f in self.fields]), dtype=torch.float32)
            std = np.concatenate([np.ravel(stats["std"][f.name]) for f in self.fields])
            self.std = torch.tensor(np.maximum(std, 1e-4), dtype=torch.float32)

        # windows (file, trajectory, first frame) and the parameters of every trajectory
        self.windows, self.params = [], {}
        for i, path in enumerate(self.files):
            with h5py.File(path, "r") as f:
                ref = next(field for field in self.fields if field.has_traj)
                n_traj = f[ref.path].shape[0] if max_trajectories is None else min(f[ref.path].shape[0], max_trajectories)
                n_time = len(f["dimensions/time"]) if "dimensions/time" in f else f[ref.path].shape[1]
                frames = np.arange(n_time)[slice(*time_range) if time_range else slice(None)][::time_stride]
                if len(frames) < num_frames:
                    raise ValueError(f"{path.name}: {len(frames)} frames available, num_frames={num_frames}")
                for traj in range(n_traj):
                    self.params[i, traj] = self._read_params(f, traj, set(log_params or []))
                    self.windows += [(i, traj, int(frames[s])) for s in range(0, len(frames) - num_frames + 1, window_stride)]
        self._handles: dict[int, h5py.File] = {}

    @staticmethod
    def _space_axes(f: h5py.File, d: int, shape: Sequence[int]) -> list[np.ndarray]:
        dims = f.get("dimensions")
        if dims is not None:
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in dims.attrs.get("spatial_dims", [])]
            names = names or sorted(k for k in dims if k != "time")
            if len(names) >= d and all(n in dims for n in names[:d]):
                return [np.asarray(dims[n][()], dtype=np.float32) for n in names[:d]]
        return [np.arange(n, dtype=np.float32) for n in shape]

    def _read_params(self, f: h5py.File, traj: int, log_params: set) -> torch.Tensor | None:
        if not self.param_names:
            return None
        values = []
        for name in self.param_names:
            if f"scalars/{name}" not in f:
                raise KeyError(f"Parameter '{name}' not found in scalars/ of {f.filename}")
            value = np.asarray(f[f"scalars/{name}"][()], dtype=np.float64)
            value = float(value[traj] if value.ndim else value)
            if name in log_params:
                if value <= 0:
                    raise ValueError(f"log_params: '{name}' = {value} <= 0 in {f.filename}")
                value = np.log10(value)
            values.append(value)
        return torch.tensor(values, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.windows)

    def __getstate__(self):  # open HDF5 files are not sent to worker processes
        return {**self.__dict__, "_handles": {}}

    def _file(self, i: int) -> h5py.File:
        if i not in self._handles:
            self._handles[i] = h5py.File(self.files[i], "r")
        return self._handles[i]

    def _read(self, dataset: h5py.Dataset, field: _Field, traj: int, start: int) -> np.ndarray:
        """(num_frames, *space, *components) at full resolution. h5py is slow on strided selections, so
        strided times are read frame by frame (one HDF5 chunk each in the usual layout)."""
        lead = (traj,) if field.has_traj else ()
        T, stride = self.num_frames, self.time_stride
        if not field.has_time:
            frame = np.asarray(dataset[lead] if lead else dataset[()])
            return np.broadcast_to(frame, (T, *frame.shape))
        if stride == 1:
            return dataset[(*lead, slice(start, start + T))]
        out = np.empty((T, *dataset.shape[len(lead) + 1:]), dtype=dataset.dtype)
        for t in range(T):
            dataset.read_direct(out, (*lead, start + t * stride), np.s_[t])
        return out

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        i, traj, start = self.windows[index]
        f = self._file(i)
        fields = torch.empty(self.num_frames, *self.space, self.channels)
        space = (slice(None, None, self.space_stride),) * len(self.space)
        c = 0
        for field in self.fields:
            block = self._read(f[field.path], field, traj, start)[(slice(None), *space)]
            fields[..., c:c + field.channels] = torch.from_numpy(
                np.ascontiguousarray(block, dtype=np.float32).reshape(self.num_frames, *self.space, field.channels))
            c += field.channels
        if self.mean is not None:
            fields.sub_(self.mean).div_(self.std)
        sample = {"fields": fields}
        if self.param_names:
            sample["params"] = self.params[i, traj]
        return sample

    def collate(self, samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = {"fields": torch.stack([s["fields"] for s in samples]), "coords": self.coords[None, None]}
        if self.param_names:
            batch["params"] = torch.stack([s["params"] for s in samples])
        return batch


class _H5Trajectory:
    """One trajectory stored as an HDF5 group: `pos` (N, D, T), each field (N, C, T), optional `node_type` (N, 1, T)."""

    def __init__(self, path: Path, key: str, fields: Sequence[str], pos="pos", node_type="node_type"):
        self.path, self.key, self.fields, self.pos_key, self.type_key = path, key, list(fields), pos, node_type
        self._group = None
        with h5py.File(path, "r") as f:
            g = f[key]
            self.length = g[self.fields[0]].shape[-1]
            self.channels = [g[n].shape[1] for n in self.fields]

    def read(self, frames: np.ndarray) -> dict[str, np.ndarray]:
        """frames: evenly spaced frame indices -> fields (T, N, C), pos (T, N, D), node_type (T, N) or None."""
        if self._group is None:
            self._group = h5py.File(self.path, "r")[self.key]
        g = self._group
        step = int(frames[1] - frames[0]) if len(frames) > 1 else 1
        t = slice(int(frames[0]), int(frames[-1]) + 1, step)
        out = {"fields": np.concatenate([g[n][:, :, t] for n in self.fields], 1).transpose(2, 0, 1),
               "pos": g[self.pos_key][:, :, t].transpose(2, 0, 1)}
        out["node_type"] = g[self.type_key][:, 0, t].T if self.type_key in g else None
        return out


def _npz_memmap(path: Path) -> dict[str, np.ndarray]:
    """Arrays of an uncompressed .npz as read-only memory maps (np.load reads whole arrays from a .npz)."""
    import struct
    import zipfile
    arrays = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for info in z.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path} is compressed; store it with np.savez (not savez_compressed)")
            f.seek(info.header_offset + 26)
            name_len, extra_len = struct.unpack("<HH", f.read(4))
            f.seek(info.header_offset + 30 + name_len + extra_len)
            version = np.lib.format.read_magic(f)
            read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = read_header(f)
            arrays[info.filename.removesuffix(".npy")] = np.memmap(path, dtype=dtype, mode="r", shape=shape,
                                                                   offset=f.tell(), order="F" if fortran else "C")
    return arrays


class _NpzTrajectory:
    """One EAGLE simulation, <dir>/sim.npz: `pointcloud` (T, N, D), `mask` (T, N) and one (T, N) array per field."""

    def __init__(self, path: Path, fields: Sequence[str], pos="pointcloud", node_type="mask"):
        self.path, self.fields, self.pos_key, self.type_key = path, list(fields), pos, node_type
        self._arrays = None
        arrays = _npz_memmap(path)
        self.length = arrays[self.fields[0]].shape[0]
        self.channels = [1 if arrays[n].ndim == 2 else arrays[n].shape[-1] for n in self.fields]

    def read(self, frames: np.ndarray) -> dict[str, np.ndarray]:
        if self._arrays is None:
            self._arrays = _npz_memmap(self.path)
        a = self._arrays
        fields = [np.asarray(a[n][frames]) for n in self.fields]
        return {"fields": np.concatenate([x[..., None] if x.ndim == 2 else x for x in fields], -1),
                "pos": np.asarray(a[self.pos_key][frames]),
                "node_type": np.asarray(a[self.type_key][frames]) if self.type_key in a else None}


class MeshDataset(Dataset):
    """Windows of frames on unstructured meshes; the node count may change between trajectories, and nodes may
    move in time. Two storage layouts:

        layout: h5     <name>/data/{train,valid,test}/*.h5, one group per trajectory (MeshGraphNets cylinder_flow
                       converted with scripts/convert_meshgraphnets.py): pos (N, D, T), fields (N, C, T), node_type
        layout: eagle  the EAGLE dataset as distributed: <name>/splits/{train,valid,test}.txt list the
                       simulation folders, each with an uncompressed sim.npz (pointcloud, mask, VX, VY, PS, PG)

    A sample holds every node. A batch keeps the smallest node count of its samples: a random subset of the
    nodes of each sample in training, a fixed one otherwise (evaluate with batch_size 1 to score every node).
    Coordinates are (1, N, D) when the mesh is fixed over the window, (T, N, D) when nodes move.

    `point_features` adds static, geometry-only features after the coordinates (encoder.grid.point_features is
    read from the data): "node_type" = one-hot of `node_types`, "wall_distance" = exp(-d / 0.01) and
    exp(-d / 0.05), with d the distance to the nearest node of type `wall_type` in the same frame.
    """

    def __init__(self, root: Path, split: str, num_frames: int, window_stride: int = 1, time_stride: int = 1,
                 time_range: Sequence[int] | None = None, normalize: bool = True,
                 fields: Sequence[str] = ("velocity", "pressure"), max_trajectories: int | None = None,
                 point_features: Sequence[str] = (), node_types: Sequence[int] = (0, 4, 5, 6), wall_type: int = 6,
                 layout: str = "h5"):
        unknown = set(point_features) - {"node_type", "wall_distance"}
        if unknown:
            raise ValueError(f"Unknown point_features {sorted(unknown)} (node_type | wall_distance)")
        self.point_features, self.node_types, self.wall_type = list(point_features), list(node_types), wall_type
        self.num_frames, self.field_names, self.random_nodes = num_frames, list(fields), split == "train"
        if layout == "h5":
            files = sorted(p for p in (root / "data" / SPLIT_DIRS[split]).iterdir() if p.suffix in (".h5", ".hdf5"))
            self.trajectories = []
            for path in files:
                with h5py.File(path, "r") as f:
                    keys = sorted(f.keys(), key=lambda k: (len(k), k))[:max_trajectories]
                self.trajectories += [_H5Trajectory(path, k, fields) for k in keys]
        elif layout == "eagle":
            names = (root / "splits" / f"{SPLIT_DIRS[split]}.txt").read_text().split()[:max_trajectories]
            self.trajectories = [_NpzTrajectory(root / n / "sim.npz", fields) for n in names]
        else:
            raise ValueError(f"Unknown mesh layout '{layout}' (h5 | eagle)")
        if not self.trajectories:
            raise FileNotFoundError(f"No trajectories for split '{split}' in {root}")
        self.channels = sum(self.trajectories[0].channels)
        self.windows, self.param_names = [], []
        for i, traj in enumerate(self.trajectories):
            frames = np.arange(traj.length)[slice(*time_range) if time_range else slice(None)][::time_stride]
            self.windows += [(i, frames[s:s + num_frames]) for s in range(0, len(frames) - num_frames + 1, window_stride)]
        self.mean = self.std = None
        if normalize:
            stats = OmegaConf.to_container(OmegaConf.load(root / "stats.yaml"))
            self.mean = torch.tensor(np.concatenate([np.ravel(stats["mean"][n]) for n in self.field_names]), dtype=torch.float32)
            self.std = torch.tensor(np.maximum(np.concatenate([np.ravel(stats["std"][n]) for n in self.field_names]), 1e-6),
                                    dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        i, frames = self.windows[index]
        data = self.trajectories[i].read(frames)
        fields = torch.from_numpy(np.ascontiguousarray(data["fields"], dtype=np.float32))     # (T, N, C)
        if self.mean is not None:
            fields.sub_(self.mean).div_(self.std)
        pos, node_type = data["pos"], data["node_type"]
        static = (pos == pos[:1]).all() and (node_type is None or (node_type == node_type[:1]).all())
        if static:
            pos, node_type = pos[:1], None if node_type is None else node_type[:1]
        coords = torch.from_numpy(np.ascontiguousarray(pos, dtype=np.float32))                 # (1 or T, N, D)
        if self.point_features:
            if node_type is None:
                raise ValueError("point_features need the node types of the mesh")
            coords = torch.cat([coords, self._point_features(torch.from_numpy(node_type.astype(np.int64)), coords)], -1)
        return {"fields": fields, "coords": coords, "index": torch.tensor(index)}

    def _point_features(self, node_type: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """node_type (T, N), pos (T, N, D) -> (T, N, F)."""
        out = []
        if "node_type" in self.point_features:
            out.append((node_type[..., None] == torch.tensor(self.node_types)).float())
        if "wall_distance" in self.point_features:
            d = torch.full((*pos.shape[:2], 1), 1e3)
            for t in range(pos.shape[0]):
                wall = pos[t, node_type[t] == self.wall_type]
                if len(wall):  # exact distances (the matmul shortcut leaves ~1e-4 at the wall itself)
                    d[t] = torch.cdist(pos[t], wall, compute_mode="donot_use_mm_for_euclid_dist").amin(1, keepdim=True)
            out += [torch.exp(-d / 0.01), torch.exp(-d / 0.05)]
        return torch.cat(out, -1)

    def collate(self, samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        n = min(s["coords"].shape[1] for s in samples)
        T = max(s["coords"].shape[0] for s in samples)
        fields, coords = [], []
        for s in samples:
            N = s["coords"].shape[1]
            gen = None if self.random_nodes else torch.Generator().manual_seed(int(s["index"]))
            keep = slice(None) if N == n else torch.randperm(N, generator=gen)[:n].sort().values
            fields.append(s["fields"][:, keep])
            coords.append(s["coords"][:, keep].expand(T, -1, -1))
        return {"fields": torch.stack(fields), "coords": torch.stack(coords)}   # (B, T, n, C), (B, 1 or T, n, D + F)


def build_loaders(data_cfg, loader_cfg, distributed: bool = False, num_frames: int | None = None,
                  splits: Sequence[str] = ("train", "val", "test")) -> dict[str, DataLoader | None]:
    """{"train", "val", "test"} loaders (None for splits that are missing or not requested).

    Training windows start every `window_stride` frames; validation and test windows do not overlap
    and are visited in a fixed random order (so a limited number of batches covers many trajectories).
    """
    data = OmegaConf.to_container(data_cfg, resolve=True) if OmegaConf.is_config(data_cfg) else dict(data_cfg)
    loader = OmegaConf.to_container(loader_cfg, resolve=True) if OmegaConf.is_config(loader_cfg) else dict(loader_cfg)
    if not data.get("root"):
        raise ValueError("data.root is not set (export ECHO_DATA_ROOT or pass data.root=/path/to/datasets)")
    root = Path(data["root"]) / data["name"]
    num_frames = num_frames or data["num_frames"]
    workers = int(loader.get("num_workers", 0))
    loaders = {}
    for split in ("train", "val", "test"):
        mesh_eagle = data.get("format") == "mesh" and data.get("layout") == "eagle"
        found = ((root / "splits" / f"{SPLIT_DIRS[split]}.txt").is_file() if mesh_eagle
                 else (root / "data" / SPLIT_DIRS[split]).is_dir())
        if split not in splits or not found:
            if split == "train" and "train" in splits:
                where = root / "splits" / "train.txt" if mesh_eagle else root / "data" / "train"
                raise FileNotFoundError(f"No training data: {where} does not exist (or is not readable from this node)")
            loaders[split] = None
            continue
        train = split == "train"
        if data.get("format", "well") == "mesh":
            dataset = MeshDataset(root, split, num_frames=num_frames,
                                  window_stride=data.get("window_stride", 1) if train else num_frames,
                                  time_stride=data.get("time_stride", 1), time_range=data.get("time_range"),
                                  normalize=data.get("normalize", True), fields=data.get("fields") or ("velocity", "pressure"),
                                  max_trajectories=data.get("max_trajectories"), point_features=data.get("point_features") or (),
                                  node_types=data.get("node_types") or (0, 4, 5, 6), wall_type=data.get("wall_type", 6),
                                  layout=data.get("layout", "h5"))
        else:
            dataset = WellDataset(root, split, num_frames=num_frames,
                                  window_stride=data.get("window_stride", 1) if train else num_frames,
                                  time_stride=data.get("time_stride", 1), space_stride=data.get("space_stride", 1),
                                  time_range=data.get("time_range"), normalize=data.get("normalize", True),
                                  params=data.get("params") or [], log_params=data.get("log_params") or [],
                                  max_trajectories=data.get("max_trajectories"), sphere=data.get("sphere", False))
        if distributed:
            sampler = DistributedSampler(dataset, shuffle=True, seed=0)
        elif train:
            sampler = None
        else:
            sampler = np.random.default_rng(0).permutation(len(dataset)).tolist()
        loaders[split] = DataLoader(
            dataset, batch_size=int(loader.get("batch_size", 1)), shuffle=train and sampler is None, sampler=sampler,
            drop_last=train, collate_fn=dataset.collate, num_workers=workers,
            pin_memory=bool(loader.get("pin_memory", torch.cuda.is_available())),
            persistent_workers=bool(loader.get("persistent_workers", True)) and workers > 0,
            prefetch_factor=loader.get("prefetch_factor", 2) if workers > 0 else None)
    return loaders


def unpack(batch: dict[str, torch.Tensor], device) -> tuple:
    """Batch dict -> u (B, T, *space, C), coords (B, T, *space, D) or None, params (B, P) or None, on `device`.

    A coordinate grid shared by the batch, (1, 1, *space, D), is expanded without copying.
    """
    u = batch["fields"].to(device, non_blocking=True)
    coords = batch.get("coords")
    if coords is not None:
        coords = coords.to(device, non_blocking=True)
        if coords.shape[:2] != u.shape[:2]:
            coords = coords.expand(*u.shape[:2], *coords.shape[2:])
    params = batch.get("params")
    if params is not None:
        params = params.to(device, non_blocking=True).float()
    return u, coords, params


def subsample_points(u: torch.Tensor, coords: torch.Tensor, in_ratio: Sequence[float], out_ratio: Sequence[float]):
    """Random subsets of spatial points (shared by the whole batch) for training on irregular points.

    The fraction kept is drawn log-uniformly in [ratio[0], ratio[1]], so every density in a wide range
    (e.g. [0.01, 1]) is seen equally often. Returns (u_in, coords_in, u_out, coords_out), space flattened.
    """
    u, coords = u.flatten(2, -2), coords.flatten(2, -2)
    N = u.shape[2]

    def draw(ratio):
        lo, hi = float(ratio[0]), float(ratio[1])
        if lo >= 1.0:
            return slice(None)
        if lo <= 0:
            raise ValueError(f"subsample ratios must be > 0, got {ratio}")
        n = max(1, int(N * lo * (hi / lo) ** torch.rand(()).item()))
        return torch.randperm(N, device=u.device)[:n].sort().values

    i, o = draw(in_ratio), draw(out_ratio)
    if coords.stride(0) == 0 and coords.stride(1) == 0:                  # shared grid: index it once
        shared, shape = coords[:1, :1], (*u.shape[:2], -1, -1)
        return u[:, :, i], shared[:, :, i].expand(shape), u[:, :, o], shared[:, :, o].expand(shape)
    return u[:, :, i], coords[:, :, i], u[:, :, o], coords[:, :, o]


def latent_loader(latents: torch.Tensor, params: torch.Tensor | None, batch_size: int) -> DataLoader:
    """Loader over pre-encoded latent windows (and their parameters).

    In multi-GPU runs every process encodes its own shard of the training set, so no extra
    distributed sampler is needed here.
    """
    tensors = (latents,) if params is None else (latents, params)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True, drop_last=True)

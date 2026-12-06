"""Convert a MeshGraphNets dataset (e.g. cylinder_flow) from TFRecord to the HDF5 layout of echo.data.MeshDataset.

    bash download_dataset.sh cylinder_flow /tmp/meshgraphnets      # from google-deepmind/deepmind-research
    python scripts/convert_meshgraphnets.py --source /tmp/meshgraphnets/cylinder_flow \\
        --out $ECHO_DATA_ROOT/cylinder_flow --time-stride 10

Each trajectory becomes one HDF5 group with `pos` (N, 2, T), `velocity` (N, 2, T), `pressure` (N, 1, T),
`node_type` (N, 1, T) and `cells` (triangles); the train split also gives <out>/stats.yaml. The TFRecord files
are read directly (no TensorFlow needed); `meta.json` gives the shape and type of every feature.
"""

import argparse
import json
import struct
from pathlib import Path

import h5py
import numpy as np
import yaml

SPLITS = {"train": "train", "valid": "valid", "test": "test"}


def records(path: Path):
    """Raw records of a TFRecord file (length, CRC, data, CRC)."""
    with open(path, "rb") as f:
        while header := f.read(12):
            (length,) = struct.unpack("<Q", header[:8])
            yield f.read(length)
            f.read(4)


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[i]
        value |= (b & 0x7F) << shift
        i, shift = i + 1, shift + 7
        if b < 0x80:
            return value, i


def _fields(buf: bytes):
    """Length-delimited fields (number, payload) of a protobuf message; MeshGraphNets uses no other kind."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        if key & 7 != 2:
            raise ValueError("unexpected protobuf wire type")
        n, i = _varint(buf, i)
        yield key >> 3, buf[i:i + n]
        i += n


def parse_example(buf: bytes) -> dict[str, bytes]:
    """tf.train.Example whose features each hold one bytes value -> {name: bytes}."""
    out = {}
    for _, features in _fields(buf):                       # Example.features
        for _, entry in _fields(features):                 # Features.feature: map<string, Feature>
            name = value = None
            for num, payload in _fields(entry):
                if num == 1:
                    name = payload.decode()
                else:                                      # Feature -> BytesList -> its single value
                    bytes_list = next(_fields(payload))[1]
                    value = next(_fields(bytes_list))[1]
            out[name] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, type=Path, help="folder with meta.json and {train,valid,test}.tfrecord")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--time-stride", type=int, default=1, help="keep every n-th frame (cylinder_flow: 600 frames)")
    p.add_argument("--max-trajectories", type=int)
    args = p.parse_args()

    meta = json.loads((args.source / "meta.json").read_text())
    feats = meta["features"]
    sums = {}
    for split, folder in SPLITS.items():
        out = args.out / "data" / folder
        out.mkdir(parents=True, exist_ok=True)
        count = 0
        with h5py.File(out / f"{args.source.name}_{folder}.h5", "w") as h5:
            for k, rec in enumerate(records(args.source / f"{split}.tfrecord")):
                if args.max_trajectories and k >= args.max_trajectories:
                    break
                count += 1
                raw = parse_example(rec)
                arrays = {}
                for name, spec in feats.items():
                    a = np.frombuffer(raw[name], dtype=spec["dtype"]).reshape(spec["shape"])     # (T or 1, N, C)
                    arrays[name] = a[::args.time_stride] if spec["type"] == "dynamic" else a
                T = next(a.shape[0] for n, a in arrays.items() if feats[n]["type"] == "dynamic")
                g = h5.create_group(str(k))
                for name, a in arrays.items():
                    if name == "cells":
                        g["cells"] = a[0]
                        continue
                    a = np.broadcast_to(a, (T, *a.shape[1:])).transpose(1, 2, 0)                # (N, C, T)
                    g["pos" if name == "mesh_pos" else name] = a
                    if split == "train" and feats[name]["type"] == "dynamic":
                        s = sums.setdefault(name, [0.0, 0.0, 0])
                        s[0] = s[0] + a.astype(np.float64).sum((0, 2))
                        s[1] = s[1] + np.square(a.astype(np.float64)).sum((0, 2))
                        s[2] += a.shape[0] * a.shape[2]
        print(f"{split}: {count} trajectories -> {out}")
    stats = {"mean": {n: (s / c).tolist() for n, (s, _, c) in sums.items()},
             "std": {n: np.sqrt(sq / c - (s / c) ** 2).tolist() for n, (s, sq, c) in sums.items()}}
    (args.out / "stats.yaml").write_text(yaml.safe_dump(stats))
    print(stats)


if __name__ == "__main__":
    main()

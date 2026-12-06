"""Convert the DINo shallow-water data (https://doi.org/10.6084/m9.figshare.21298179) to The Well layout.

    python scripts/convert_shallow_water.py --source <folder with the .h5 files> --out $ECHO_DATA_ROOT/shallow_water

The source holds shallow_water_16_160_128_256_train.h5 and shallow_water_2_160_128_256_test.h5, each with
`height` and `vorticity` of shape (trajectories, 160 hourly frames, 256 longitudes, 128 latitudes). The grid is the
Dedalus sphere grid of the simulations: evenly spaced longitudes and Gauss-Legendre colatitudes (south to north).
The output has <out>/data/{train,test}/*.hdf5 and <out>/stats.yaml; there is no validation split (use last.pt).
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import yaml

FIELDS = ("height", "vorticity")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    lon = np.arange(256) * 2 * np.pi / 256
    colat = np.arccos(np.polynomial.legendre.leggauss(128)[0])          # descending: from the south pole up
    sums = {f: [0.0, 0.0, 0] for f in FIELDS}
    for split, name in (("train", "shallow_water_16_160_128_256_train.h5"), ("test", "shallow_water_2_160_128_256_test.h5")):
        out = args.out / "data" / split
        out.mkdir(parents=True, exist_ok=True)
        with h5py.File(args.source / name, "r") as src, h5py.File(out / f"shallow_water_{split}.hdf5", "w") as dst:
            dst.attrs["n_spatial_dims"] = 2
            dims = dst.create_group("dimensions")
            dims.attrs["spatial_dims"] = ["lon", "colat"]
            dims["lon"], dims["colat"] = lon, colat
            dims["time"] = np.arange(src[FIELDS[0]].shape[1], dtype=np.float64)                     # hours
            group = dst.create_group("t0_fields")
            for f in FIELDS:
                data = src[f][()].astype(np.float32)
                group.create_dataset(f, data=data, chunks=(1, 1, *data.shape[2:]))
                if split == "train":
                    sums[f][0] += data.astype(np.float64).sum()
                    sums[f][1] += np.square(data.astype(np.float64)).sum()
                    sums[f][2] += data.size
        print(f"{split}: {out}")
    stats = {"mean": {f: float(s / n) for f, (s, _, n) in sums.items()},
             "std": {f: float(np.sqrt(sq / n - (s / n) ** 2)) for f, (s, sq, n) in sums.items()}}
    (args.out / "stats.yaml").write_text(yaml.safe_dump(stats))
    print(stats)


if __name__ == "__main__":
    main()

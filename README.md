<div align="center">

# ECHO

**Efficient Generative Transformer Operators for Million-Point PDEs**

NeurIPS 2026

Armand Kassaï Koupaï\*, Lise Le Boudec\*, Patrick Gallinari<br>
<sub>Sorbonne Université, CNRS, ISIR · Criteo AI Lab · \*equal contribution</sub>

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6f42c1)](https://neurips.cc/virtual/2026/loc/paris/poster/153950)
[![Paper](https://img.shields.io/badge/arXiv-2512.04974-b31b1b)](https://arxiv.org/abs/2512.04974)
[![OpenReview](https://img.shields.io/badge/OpenReview-HLXxp5Wo4y-8c1b13)](https://openreview.net/forum?id=HLXxp5Wo4y)
[![Project page](https://img.shields.io/badge/Project-page-2ea44f)](https://echo-pde.github.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<img src="assets/architecture.jpg" width="900" alt="ECHO: tasks, encoder-decoder and generative process">

<sub>(A) One model covers forward and backward prediction, interpolation and generation by choosing which
latent frames are known. (B) Continuous convolutions move fields from any points onto a grid, which a
hierarchical encoder compresses into latent tokens. (C) A diffusion transformer generates the unknown tokens.</sub>

</div>

## Overview

ECHO learns PDE dynamics in two stages:

1. An **autoencoder** compresses windows of fields into small latent videos. Fields on meshes or point
   clouds first go onto a regular grid through continuous convolutions.
2. A **transformer** is trained with masked flow matching on these latents. The same model forecasts,
   predicts backward in time, interpolates and generates new trajectories.

## Installation

```bash
git clone https://github.com/itsakk/ECHO.git && cd ECHO
pip install -e .
```

## Quick start

Download a dataset from [The Well](https://github.com/PolymathicAI/the_well) and tell ECHO where it is:

```bash
pip install the_well
the-well-download --base-path /path/to/datasets --dataset gray_scott_reaction_diffusion
export ECHO_DATA_ROOT=/path/to/datasets
```

Then train and evaluate:

```bash
# 1. autoencoder
echo-train-encoder data=gray_scott_reaction_diffusion

# 2. ECHO, in the latent space of the autoencoder
echo-train data=gray_scott_reaction_diffusion autoencoder=runs/autoencoder/gray_scott_reaction_diffusion/<run>/best.pt

# 3. evaluation: forecast 80 frames with 8 samples per trajectory
echo-evaluate --checkpoint runs/echo/gray_scott_reaction_diffusion/<run>/best.pt --num-frames 80 --members 8
```

Runs are saved in `runs/` (or `$ECHO_RUNS`).

## Tasks

One model is trained on all tasks at once. At evaluation, `--task` picks one:

| Task | What the model is given | Example |
| --- | --- | --- |
| `forecast` | the first frames | `--task forecast --known-frames 5` |
| `backward` | the last frames | `--task backward --known-frames 5` |
| `interpolation` | every few frames | `--task interpolation` |
| `generation` | nothing | `--task generation` |

`--known-frames` counts physical frames. With the default time compression of 2, a forecast can use an
odd number of them (1, 3, 5, ...), so 4 given frames use 3. Train a forecaster only with
`tasks=[forecast]`, which is faster.

## Evaluation

- Scores are computed on the frames that were not given, in raw physical units.
- Known frames are encoded without the frames to predict, so the model never sees the answer.
- Results are saved as JSON next to the checkpoint:
  - relative L2 error of each sample and of the ensemble mean;
  - CRPS, spread-skill ratio and rank calibration error (with `--members` > 1);
  - the autoencoder's own error on the same frames;
  - for generation: mean, standard deviation and power spectrum of the generated fields against the data.

## Datasets

The data configs are in `src/echo/configs/data/`.

| Dataset | Domain | Configs | Source |
| --- | --- | --- | --- |
| Gray-Scott, Active Matter, Rayleigh-Bénard, Acoustic scattering | 2D grid | `data=gray_scott_reaction_diffusion`, `active_matter`, `rayleigh_benard`, `acoustic_scattering_maze` | [The Well](https://github.com/PolymathicAI/the_well) |
| MHD, Turbulence gravity cooling | 3D grid | `data=MHD_64` or `turbulence_gravity_cooling`, with `encoder=regular3d` | [The Well](https://github.com/PolymathicAI/the_well) |
| Vorticity, 1024 × 1024 | 2D grid | copy a data config and set `name` | ours |
| Shallow-Water | sphere | `data=shallow_water encoder=shallow_water` | [DINo](https://arxiv.org/abs/2209.14855), [data](https://doi.org/10.6084/m9.figshare.21298179) |
| Cylinder Flow | 2D mesh | `data=cylinder_flow encoder=cylinder_flow` | [MeshGraphNets](https://arxiv.org/abs/2010.03409), [data](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) |
| EAGLE | 2D mesh, moving | `data=eagle encoder=eagle` | [EAGLE](https://arxiv.org/abs/2302.10803), [data](https://datasets.liris.cnrs.fr/eagle-version1) |

Any other dataset in The Well format works by copying a config and changing `name`. Other formats need
a PyTorch loader that returns `fields`, `coords` and optionally `params` (see `src/echo/data.py`).

### Meshes and the sphere

Some datasets need one preparation step:

```bash
# Cylinder Flow: MeshGraphNets TFRecords to HDF5 (no TensorFlow needed), every 10th of the 600 frames
python scripts/convert_meshgraphnets.py --source <meshgraphnets>/cylinder_flow \
    --out $ECHO_DATA_ROOT/cylinder_flow --time-stride 10

# Shallow-Water: DINo files to The Well layout
python scripts/convert_shallow_water.py --source <dino>/shallow_water --out $ECHO_DATA_ROOT/shallow_water

# EAGLE: unpack it as $ECHO_DATA_ROOT/eagle, then compute its normalisation statistics
python scripts/mesh_stats.py --root $ECHO_DATA_ROOT/eagle --layout eagle --fields VX VY PS PG --time-stride 10
```

Good to know:

- On meshes, the data configs give the model each node's type and its distance to the nearest wall.
- Evaluate meshes with `--batch-size 1` so that every node is scored.
- Shallow-Water has no validation split: use `last.pt` instead of `best.pt`.
- EAGLE is read in place. Keep it on fast storage, since every sample reads scattered frames.

To try the mesh encoder on a regular grid, feed it random subsets of the points:

```bash
echo-train-encoder data=gray_scott_reaction_diffusion encoder=irregular encoder.grid.size=[128,128] \
    subsample.in_ratio=[0.05,0.5] subsample.out_ratio=[0.25,0.25]
```

## Options

- Change any config value on the command line, for example `train.epochs=50 loader.batch_size=8`.
  Every option is listed with a comment in `src/echo/configs/`.
- Resume a stopped run with `train.resume=<run>/last.pt`.
- Train on several GPUs:

```bash
torchrun --nproc_per_node=4 -m echo.train_echo data=gray_scott_reaction_diffusion autoencoder=<ckpt>

# SLURM
mkdir -p slurm_logs && sbatch --nodes=2 scripts/slurm.sh echo-train data=gray_scott_reaction_diffusion autoencoder=<ckpt>
```

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## Citation

```bibtex
@inproceedings{koupai2026efficient,
  title={Efficient Generative Transformer Operators for Million-Point {PDE}s},
  author={Armand Kassa{\"\i} Koupa{\"\i} and Lise Le Boudec and Patrick Gallinari},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=HLXxp5Wo4y}
}
```

## License

MIT

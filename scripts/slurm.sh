#!/bin/bash
# Multi-GPU / multi-node training with SLURM: one task per GPU; torch.distributed is set up from the
# SLURM variables (see echo.utils.init_distributed). Adapt the resources and environment to your cluster:
#   mkdir -p slurm_logs && sbatch --nodes=2 scripts/slurm.sh echo-train data=active_matter autoencoder=<ckpt>
#SBATCH --job-name=echo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
set -euo pipefail

# activate your environment here, e.g. `module load pytorch` or `conda activate echo`

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-29500}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun "$@"

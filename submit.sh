#!/bin/bash
#SBATCH -p all
#SBATCH --array=0,5,10,15,20,25,30,35,40,45,50,55
#SBATCH -J odna_full
#SBATCH -N 1
#SBATCH -n 24
#SBATCH -c 1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%A_%a.log
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONBIN="${PYTHONBIN:-python}"
test -f .fresh || { echo "Use fresh.sh in the package root"; exit 2; }
srun --kill-on-bad-exit=1 bash -c '"$PYTHONBIN" -u run.py "$SLURM_ARRAY_TASK_ID" "$SLURM_PROCID"'
"$PYTHONBIN" -u run.py "$SLURM_ARRAY_TASK_ID" -1

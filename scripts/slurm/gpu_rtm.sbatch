#!/bin/bash
# Marmousi RTM, shots split over all GPUs of N nodes, one MPI rank per GPU.
#SBATCH --job-name=wavegpu-rtm
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
##SBATCH --account=<project>
##SBATCH --partition=<gpu partition>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# module load gcc openmpi cuda   # site specific

srun ./build/wavegpu rtm --model data/vp_marmousi_bi --nx 1601 --nz 401 --dx 7.5 \
    --vscale 1000 --f0 10 --tmax 3.5 --sz 15 --rec-z 15 --nshots 64 \
    --snap-every 6 --smooth 20 --out "out/rtm-${SLURM_JOB_ID}"

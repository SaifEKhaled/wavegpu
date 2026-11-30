#!/bin/bash
# One Marmousi shot over all GPUs of N nodes, one MPI rank per GPU.
#SBATCH --job-name=wavegpu-shot
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
##SBATCH --account=<project>
##SBATCH --partition=<gpu partition>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# module load gcc openmpi cuda   # site specific

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
srun ./build/wavegpu forward --backend naive --model data/vp_marmousi_bi --nx 1601 --nz 401 \
    --dx 7.5 --vscale 1000 --f0 10 --tmax 3.5 --sx 6000 --sz 15 --rec-z 15 \
    --boundary cpml --nb 15 --out "out/shot-${SLURM_JOB_ID}"

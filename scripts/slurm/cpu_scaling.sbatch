#!/bin/bash
# Strong and weak scaling on CPU nodes: one rank per core, then hybrid ranks x threads.
#SBATCH --job-name=wavegpu-scaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
##SBATCH --account=<project>
##SBATCH --partition=<cpu partition>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# module load gcc openmpi   # site specific

export OMP_NUM_THREADS=1
echo "ranks,kind,result"
for n in 1 2 4 8 16 24 48; do
    [ "$n" -le "$SLURM_NTASKS" ] || continue
    s=$(srun -n "$n" --cpu-bind=cores ./build/wavegpu bench --backend cpu --n 4096 --steps 50)
    w=$(srun -n "$n" --cpu-bind=cores ./build/wavegpu bench --backend cpu --nx $((512 * n)) \
        --nz 4096 --steps 50)
    echo "$n,strong,$s"
    echo "$n,weak,$w"
done

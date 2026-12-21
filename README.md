# wavegpu

[![ci](https://github.com/SaifEKhaled/wavegpu/actions/workflows/ci.yml/badge.svg)](https://github.com/SaifEKhaled/wavegpu/actions/workflows/ci.yml)

2D acoustic wave propagation on the GPU, and reverse-time migration (RTM) of the
Marmousi model on top of it. C++17/CUDA, with an OpenMP CPU reference that every
kernel is checked against.

I started this after the FEM wave-equation project for Numerical Methods for PDEs
([nmpde-project](https://github.com/SaifEKhaled/nmpde-project)), mostly to find out
what actually limits a stencil code on a GPU. The short answer is memory bandwidth.
The longer answer is in the benchmarks below.

**At a glance**

- Seven CUDA kernels plus an OpenMP reference; the fp32 kernel runs at 98% of
  measured DRAM bandwidth, and fp16 storage reaches 1.7x that throughput.
- MPI domain decomposition, bit-identical to one process; 5.0x strong scaling on
  6 ranks. RTM shots spread over ranks/GPUs. SLURM job scripts included.
- CPML absorbing boundary: 15x less reflection than a sponge 6x thicker.
- Checked against an exact solution (second-order convergence) and every GPU
  kernel against the CPU; CI runs the CPU and MPI tests and compiles the CUDA code.

![RTM image of Marmousi](docs/img/rtm_marmousi.png)

*64 shots, 10 Hz Ricker, 7.5 m grid (1601 x 401), 3.5 s records. 117 s total on an
RTX 3050 Laptop GPU (95 s with two MPI ranks sharing it).*

![one shot through Marmousi](docs/img/marmousi_shot.gif)

*A single shot propagating through the model (15 m grid, display gain ∝ t).*

## What it does

- Solves `p_tt = v² ∇²p + s` with 8th-order central differences in space and
  leapfrog in time. Edges absorb with a quadratic sponge or a CPML (`--boundary cpml`).
- Has eight interchangeable backends behind one `Propagator` interface:
  `cpu` (OpenMP); four fp32/fp64 CUDA kernels: `naive`, `shared` (shared-memory
  tiles), `stream` (register streaming along x), `fused` (two time steps per launch);
  and three mixed-precision ones that store data in fp16 but compute in fp32:
  `halfv` (velocity only), `half` (everything, `__half2` vectorised) and `halfd`
  (p and p^n − p^{n−1}).
- Runs on several processes with MPI (`mpirun -n 4 wavegpu forward ...`): x-slab
  decomposition with halo exchange, bit-identical to a single process.
- Can replay the time loop as CUDA graphs (`--graphs`), 32 steps per graph.
- Runs RTM. Each shot is modelled on the true model and on a smoothed migration
  model, and subtracting the two removes the direct wave. The residual is then
  back-propagated and cross-correlated with the stored source wavefield. Snapshots
  live in pinned host memory: 2 GB for the run above.

## Is it correct?

`tests/test_analytic.py` compares traces against the exact 2D Green's function
for a point source (convolved with the Ricker wavelet; the 1/√ singularity goes
away with τ = (r/c)·cosh s). Source in a homogeneous 2000 m/s medium, receivers at
400/800/1200 m:

| h | CFL | relative L2 error |
|---|---|---|
| 20 m | 0.5 | 7.8e-2 |
| 10 m | 0.5 | 2.1e-2 |
| 5 m | 0.5 | 5.1e-3 |
| 10 m | 0.25 | 5.1e-3 |
| 5 m | 0.25 | 1.2e-3 |

Halving h at fixed CFL gives about 4x, so second order. Halving dt alone also
gives about 4x. The leapfrog time error dominates; the 8th-order spatial error is
well below it at these resolutions.

`tests/test_backends.py` runs every CUDA kernel in fp32 and fp64 on grid sizes
that don't divide any block size (97x61, 130x257, 301x33) through a layered model
with a dipping interface, and compares against the CPU. fp32 agrees to ~1e-6
relative. fp64 agrees to the float32 rounding of the output files.

## Performance

Hardware: RTX 3050 Laptop (GA107, 16 SMs, 1.5 MB L2, 192 GB/s theoretical) and an
i7-12700H, native Ubuntu 24.04 (driver 620, CUDA 12.6). `wavegpu bandwidth` measures
185 GB/s for a 3-read/1-write triad, the same access mix as one wave update. That's
the ceiling used below.

I first benchmarked under WSL2 ([bench/results_wsl2.csv](bench/results_wsl2.csv)).
Large grids are the same natively; small grids and the CPU are not.

![throughput](docs/img/throughput.png)

Gcell/s at 4096² (full sweep up to 8192² in [bench/results.csv](bench/results.csv)):

| backend | bytes/cell | fp32 compute | % of DRAM limit | fp64 compute |
|---|---|---|---|---|
| cpu, 8 threads | 16 | 2.81 | (CPU DRAM bound, ~45 GB/s) | 1.29 |
| naive | 16 | 11.31 | 98% | 2.12 |
| shared | 16 | 8.69 | 75% | 2.12 |
| stream | 16 | 10.32 | 89% | 2.20 |
| fused | ~10* | 11.06 | (96% at 16 B) | 1.48 |
| halfv | 14 | 12.38 | 94% | n/a |
| half | 8 | **19.37** | 84% | n/a |
| halfd | 10 | 17.84 | **97%** | n/a |

\* compulsory traffic per step; see the temporal blocking note below.

What I learned from these numbers:

**The naive kernel is already at the roofline in fp32.** One update needs 16 bytes
from DRAM (read p, p_prev, v²dt², write p_next), and 11.3 Gcell/s × 16 B = 181 GB/s.
The other 16 neighbour reads per cell hit L1/L2. On Ampere the cache does the job that
shared-memory tiling was invented for, so tiling only adds halo loads and
`__syncthreads()`. Shared tiles came out 23% *slower*. Register streaming (the 2D
version of the 2.5D blocking used in 3D seismic codes) gets closer, but still loses.
I'd expect both to win in 3D, where the neighbours ±4 planes away don't fit in cache.

**fp64 on a GeForce card is compute bound.** GA107 runs fp64 at 1/64 of fp32, so
every kernel tops out far below the bandwidth limit and the laptop GPU is only
about 1.8x the CPU. My first version was stuck at 1.23 Gcell/s. Most of that turned out to be
the per-cell division by (1 + ηdt/2), which in fp64 is a long software sequence.
Skipping it outside the sponge (a uniform branch for almost every warp) gave
1.22 → 2.09 Gcell/s. In this regime the shared/stream kernels catch up with naive,
because issuing fewer load instructions now matters.

**Temporal blocking didn't pay off at large sizes.** The `fused` kernel does two
time steps per launch with overlapped tiles: p^{n+1} stays in shared memory and is
recomputed on a ring of R cells around each tile. That cuts compulsory traffic from
16 to about 10 B/cell-step, yet at 4096² it only ties naive. Tile size mattered a
lot (bench/fused_tiles.csv: 7.2 to 10.7 Gcell/s), and small tiles won, which
points at latency and occupancy rather than bandwidth. My reading is that the
recomputed halo and the extra shared-memory traffic eat the saving. I couldn't
confirm that with Nsight Compute: GPU performance counters are blocked under
WSL2, and on native Linux the driver still restricts them to admin users
(`RmProfilingAdminOnly`).

**The small-grid win was WSL2.** At 256² fused was 2.4x faster than naive under
WSL2 (launches cost ~20 µs there). Natively both run at 8.1 Gcell/s.

**Fewer bytes is the only real way past the wall: fp16 storage.** With fields and
velocity stored as fp16 (arithmetic still fp32) a cell costs 8 bytes instead of 16.
A scalar version only gave +23%: 17 two-byte loads per cell made it
instruction-bound. Updating two cells per thread with `__half2` loads fixed that,
giving 19.8 Gcell/s, 1.75x the fp32 kernel. The catch is numerical. Leapfrog adds
a small increment to p every step, and once that increment is below half an fp16
ulp of p it is rounded away. Against the exact solution at h = 10 m:

| | CFL 0.5 | CFL 0.25 |
|---|---|---|
| fp32 | 2.1e-2 | 5.1e-3 |
| fp16 storage | 2.4e-2 | **0.72** |

So fp16 storage is fine near the stability limit and useless with small time steps.

**Storing p and d = p^n − p^{n−1} (`halfd`) fixes most of that.** With
`2p − p_prev` each rounding error ends up in the velocity and keeps growing;
storing d separately avoids it. 10 B/cell, 17.8 Gcell/s:

| | CFL 0.5 | CFL 0.25 | CFL 0.1 |
|---|---|---|---|
| fp32 | 2.1e-2 | 5.1e-3 | 7.8e-4 |
| `half` | 2.4e-2 | 0.72 | 161 |
| `halfd` | 2.4e-2 | **1.1e-2** | **7.8e-3** |

Below CFL ≈ 0.4 it flattens out around 1e-2 instead of diverging. Carrying p's
rounding error in a third fp16 array only got that to 7.6e-3 at CFL 0.25 and 4.8e-3
at 0.1, at 14 B/cell, which is worse than `halfv` at the same traffic, so I dropped it.
The field is stored scaled by 1024 to keep it out of the fp16 subnormal range;
that part is not the problem. `tests/test_mixed.py` pins down both regimes.
Storing only the velocity in fp16 (`halfv`, 14 B/cell) gives +10%, and its
error is usually close to fp32 (5.1e-3 → 7.3e-3 at CFL 0.25), but not always:

![error vs time step](docs/img/cfl_sweep.png)

Sweeping the time step (`scripts/cfl_sweep.py`, [bench/cfl_sweep.csv](bench/cfl_sweep.csv)):

- **fp32 and fp64 agree to three digits everywhere** and follow the dt² line of
  leapfrog down to 1.7e-4. The 8th-order space error is below that, so on this
  problem double precision buys nothing, and on a GeForce card it costs 5x.
- **fp16 velocity is erratic, not noisy.** What gets rounded is the coefficient
  v²dt². Halving dt multiplies it by exactly 4, which doesn't change its fp16
  mantissa, so CFLs that differ by a factor of 2 round the same way. Here 0.05,
  0.1, 0.2, 0.4 and 0.8 happen to round exactly and sit on fp32's curve; 0.15,
  0.3 and 0.6 all round v²dt² up by 0.035%, a wave speed 0.018% too fast. That
  is a 0.1 ms travel-time error at 1.2 km, and it adds the same ~6e-3 to the
  misfit at all three (4.6x the fp32 error at CFL 0.15).
- **fp16 fields work only above CFL ≈ 0.4** and diverge (error 161, then NaN)
  below 0.15: the regime where most of the update is rounded away.

**CUDA graphs** (32 steps per graph) took a 256² step from 31 to 9.8 µs under
WSL2 ([bench/graphs_wsl2.csv](bench/graphs_wsl2.csv)). Natively it's 10.7 vs
10.4 µs ([bench/graphs.csv](bench/graphs.csv)), so they mostly fixed a WSL2
problem. Output is bitwise identical either way.

**CPU:** best at 12 threads (4.2 Gcell/s at 2048²). All 20 threads give 1.9 to
3.0 Gcell/s because of the P/E-core mix; under WSL2 it was 0.3.

**8192²** didn't fit under WSL2 (~640 MB per process). Naive fp32 drops to 10.4
Gcell/s there, probably L2 misses on the x-neighbours (one row is 32 KB).

## MPI

Each rank owns a slab of columns plus 4 halo columns per side. The layout is
x-major, so a halo is one contiguous block and each step needs two
`MPI_Sendrecv` calls. Ranks run the same kernels (`cpu`, `naive`, `shared`,
`stream`) and only need their global x-offset so the sponge or CPML stays on the
outer edges. On GPUs, halos are staged through the host and each rank picks a
device by its node-local rank.

Results are the same bits as one process for 2 to 4 ranks, CPU and GPU, sponge
and CPML (`tests/test_mpi.py`, also run in CI).

![MPI scaling](docs/img/mpi_scaling.png)

On this laptop (one rank per P-core, [bench/mpi_scaling.csv](bench/mpi_scaling.csv)):
strong scaling at 2048² reaches 5.0x on 6 ranks, and weak scaling stays at 99%
up to 4 ranks, then drops to 73% at 6 as the ranks start sharing DRAM bandwidth.
Halo exchange is 3-6% of the time. Adding ranks on the E-cores makes it slower:
the slabs are equal, so the fast ranks wait for the slow ones in `MPI_Sendrecv`.

RTM is parallel over shots instead, which is how production migration runs:
`mpirun -n 8 wavegpu rtm ...` deals the shots round-robin to the ranks (one GPU
each), and the partial images and illumination are summed on rank 0 with
`MPI_Reduce`. The image matches one process to 1e-5 relative (the sum order
changes, so not bit for bit). With two ranks on this one GPU the 64-shot
Marmousi run goes from 117 s to 95 s, because one rank's snapshot copies to host
overlap the other's kernels. More ranks don't fit: each holds 2.1 GB of snapshots.

I only have one GPU, so multi-GPU scaling isn't measured.
[scripts/slurm](scripts/slurm) has job scripts for a GPU and a CPU cluster
(not run on a cluster yet).

## Absorbing boundaries

The sponge needs a thick layer. Comparing traces against the same shot in a box
large enough that nothing comes back (relative L2, homogeneous 2000 m/s, 15 Hz):

| layer | 5 cells | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|
| sponge | 26% | 11% | 3.9% | 1.7% | 0.78% |
| CPML | 0.23% | **0.052%** | 0.022% | 0.013% | |

The CPML is the second-order form from Pasalic & McGarry (2010): two memory
variables per direction, updated by separate kernels on the boundary strips
only, so the interior kernels don't change and it works with `cpu`, `naive`,
`shared`, `stream` and CUDA graphs. On a Marmousi-sized grid (1601 x 401) a
10-cell CPML costs 92 µs per step against 85 µs for a 60-cell sponge, so it's
a bit slower for 15x less reflection. 20 s runs at CFL 0.9 stay stable.

## Two bugs worth writing down

- **Denormals.** The first CPU version ran at 16 Mcell/s on 20 threads. The Ricker
  tails and the sponge fill the grid with subnormal floats, and each one costs
  around 100 cycles on x86. Setting FTZ/DAZ (what the GPU does by default in fp32),
  and precomputing the sponge profile so the inner loop vectorises, made a real
  shot 4.4x faster.
- **`std::to_string(double)`** prints 6 decimals. `dt = 0.00069337` went into the
  metadata as `0.000693`, so the analytic comparison drifted in time, and the error
  *grew* as I refined dt. That looked like a broken scheme until I measured the
  shift. Metadata is now written with `%.17g`.

## Build and run

Needs CMake ≥ 3.20, a C++17 compiler with OpenMP, and optionally the CUDA toolkit
(tested with 12.6) and MPI (tested with Open MPI 5).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
# CPU only: add -DWAVE_ENABLE_CUDA=OFF

./scripts/get_marmousi.sh
python -m pytest tests/

# one shot, with wavefield snapshots
./build/wavegpu forward --model data/vp_marmousi_bi --nx 1601 --nz 401 --dx 7.5 \
    --vscale 1000 --f0 10 --tmax 3 --sx 4000 --sz 15 --rec-z 15 \
    --backend naive --snap-every 400 --out out/shot

# the RTM image above
./build/wavegpu rtm --model data/vp_marmousi_bi --nx 1601 --nz 401 --dx 7.5 \
    --vscale 1000 --f0 10 --tmax 3.5 --sz 15 --rec-z 15 --nshots 64 \
    --snap-every 6 --smooth 20 --out out/rtm_full
python scripts/plot_rtm.py out/rtm_full --save docs/img

# animation
./build/wavegpu forward --model data/vp_marmousi_bi --nx 1601 --nz 401 --dx 7.5 \
    --vscale 1000 --decimate 2 --f0 6 --tmax 3 --sx 6000 --sz 15 --rec-z 15 \
    --snap-every 30 --out out/anim
python scripts/animate.py out/anim --model data/vp_marmousi_bi --vscale 1000 \
    --decimate 2 --save docs/img/marmousi_shot.gif

# benchmarks
./build/wavegpu bandwidth
python scripts/bench.py && python scripts/plot_bench.py bench/results.csv --triad-gbs 184.8
./build/wavegpu bench --backend half --n 4096 --steps 300
./build/wavegpu bench --backend halfd --n 4096 --steps 300
./build/wavegpu bench --backend naive --n 256 --steps 2000 --graphs
python scripts/cfl_sweep.py        # accuracy vs time step, all precisions (~1 min)

# MPI (needs MPI found at configure time)
mpirun -n 4 ./build/wavegpu forward --backend cpu --constant 2000 --nx 2001 --nz 801 --out out/mpi
mpirun -n 2 ./build/wavegpu rtm ...   # same options as above, shots split over ranks
python scripts/mpi_scaling.py
```

CI builds the CPU version and runs the analytic tests on GitHub's runners, which
have no GPU. A second job compiles the CUDA code for sm_80/86/90 in the
`nvidia/cuda` container.

## Layout

```
include/wave/   grid layout, stencil coefficients, Problem/Model, Propagator interface
src/            CPU reference, model handling, CLI, parallel.cpp (MPI slabs, halo exchange)
src/cuda/       kernels.cuh (fp32/fp64 kernels), half_propagator.cu (fp16 storage, delta form),
                pml.cuh (CPML), propagator + CUDA graphs, RTM, bandwidth probe
tests/          analytic Green's function test, CUDA-vs-CPU, graphs, fp16, CPML, MPI (incl. RTM)
scripts/        benchmark sweeps, plots, data download; slurm/ job scripts
```

## Limitations and what I'd do next

- Fuse the four CPML kernels into one; they're most of its cost on small grids.
- RTM stores every k-th snapshot. Checkpointing, or saving only the boundary and
  reconstructing the source wavefield backwards, would remove the memory cost.
- Overlap the halo exchange with the interior update, use CUDA-aware MPI to skip
  the host copies, and measure on a multi-GPU node.
- A 3D version, where the blocking kernels should finally beat the naive one.
- Profile the fused kernel with Nsight Compute (needs `NVreg_RestrictProfilingToAdminUsers=0`).

## References

- Micikevicius, *3D finite difference computation on GPUs using CUDA*, GPGPU-2 (2009)
- Baysal, Kosloff, Sherwood, *Reverse time migration*, Geophysics 48 (1983)
- Pasalic, McGarry, *Convolutional perfectly matched layer for isotropic and
  anisotropic acoustic wave equations*, SEG Expanded Abstracts (2010)
- Cerjan et al., *A nonreflecting boundary condition for discrete acoustic and
  elastic wave equations*, Geophysics 50 (1985)
- Versteeg, *The Marmousi experience*, The Leading Edge 13 (1994). Model file
  from the [Devito data repository](https://github.com/devitocodes/data).

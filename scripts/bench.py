"""Throughput sweep over grid sizes, backends and precisions.

    python scripts/bench.py [--out bench/results.csv] [--cpu-threads 8]

Writes one CSV row per run (median of --repeat runs).
"""

import argparse
import csv
import os
import statistics
import subprocess

import wavedata

# 8192^2 needs ~0.8 GB; WSL2 on the test laptop only lets one process allocate ~640 MB.
SIZES = (256, 512, 1024, 2048, 4096)
BACKENDS = ("cpu", "naive", "shared", "stream", "fused", "halfv", "half")


def one(backend, n, double, steps, env):
    out = subprocess.run(
        [wavedata.find_binary(), "bench", "--backend", backend, "--n", str(n),
         "--steps", str(steps)] + (["--double"] if double else []),
        capture_output=True, text=True, env=env, check=True).stdout.strip()
    f = out.split(",")
    return float(f[5]), float(f[6]), float(f[7])  # seconds, Mcell/s, GB/s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(wavedata.ROOT, "bench", "results.csv"))
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-cpu-n", type=int, default=4096)
    args = ap.parse_args()

    env = dict(os.environ, OMP_NUM_THREADS=str(args.cpu_threads), OMP_PROC_BIND="close")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["backend", "precision", "n", "steps", "seconds", "mcells_per_s", "gb_per_s"])
        for double in (False, True):
            for backend in BACKENDS:
                for n in SIZES:
                    if backend == "cpu" and n > args.max_cpu_n:
                        continue
                    if double and backend in ("half", "halfv"):
                        continue
                    steps = max(20, min(4000, int(3e9 / (n * n))))
                    if backend == "cpu" or double:
                        steps = max(10, steps // 10)
                    runs = [one(backend, n, double, steps, env) for _ in range(args.repeat)]
                    secs, mc, gb = (statistics.median(r[i] for r in runs) for i in range(3))
                    prec = "fp64" if double else "fp32"
                    w.writerow([backend, prec, n, steps, f"{secs:.5f}", f"{mc:.1f}", f"{gb:.1f}"])
                    fh.flush()
                    print(f"{backend:7s} {prec} n={n:5d}  {mc:9.1f} Mcell/s  {gb:6.1f} GB/s")


if __name__ == "__main__":
    main()

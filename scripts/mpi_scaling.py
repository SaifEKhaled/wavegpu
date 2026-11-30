"""Strong and weak scaling of the MPI decomposition (CPU backend, 1 thread per rank).

    python scripts/mpi_scaling.py [--ranks 1 2 4 6] [--mpirun "mpirun --bind-to core"]

Writes bench/mpi_scaling.csv and docs/img/mpi_scaling.png.
"""

import argparse
import csv
import os
import shlex
import subprocess

import wavedata

N_STRONG = 2048
NX_PER_RANK = 512


def bench(mpirun, ranks, nx, nz, steps=40, repeat=3):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = shlex.split(mpirun) + ["--oversubscribe", "-n", str(ranks), wavedata.find_binary(),
                                 "bench", "--backend", "cpu", "--nx", str(nx), "--nz", str(nz),
                                 "--steps", str(steps)]
    best = None
    for _ in range(repeat):
        f = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           check=True).stdout.strip().split(",")
        secs, halo = float(f[5]), float(f[9]) if len(f) > 9 else 0.0
        if best is None or secs < best[0]:
            best = (secs, float(f[6]), halo)
    return best


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey = "#257de0", "#999999"
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, kind in zip(axs, ("strong", "weak")):
        r = [x for x in rows if x["kind"] == kind]
        n = [x["ranks"] for x in r]
        t1 = r[0]["seconds"]
        if kind == "strong":
            y = [t1 / x["seconds"] for x in r]
            ax.plot(n, n, color=grey, ls=":", lw=1, label="ideal")
            ax.set_ylabel("speedup")
            ax.set_title(f"Strong scaling, {N_STRONG}²", loc="left")
        else:
            y = [100 * t1 / x["seconds"] for x in r]
            ax.axhline(100, color=grey, ls=":", lw=1, label="ideal")
            ax.set_ylim(0, 110)
            ax.set_ylabel("efficiency (%)")
            ax.set_title(f"Weak scaling, {NX_PER_RANK} x 2048 per rank", loc="left")
        ax.plot(n, y, color=blue, marker="o", lw=2, label="measured")
        for xi, yi, row in zip(n, y, r):
            if row["halo_fraction"] > 0:
                ax.annotate(f"{row['halo_fraction']:.0%} halo", (xi, yi), xytext=(4, -12),
                            textcoords="offset points", fontsize=8, color="#666666")
        ax.set_xlabel("MPI ranks (1 core each)")
        ax.set_xticks(n)
        ax.grid(color="#e6e6e6")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper left" if kind == "strong" else "lower left")
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 6])
    ap.add_argument("--mpirun", default="mpirun --bind-to core")
    args = ap.parse_args()

    rows = []
    for kind in ("strong", "weak"):
        for n in args.ranks:
            nx = N_STRONG if kind == "strong" else NX_PER_RANK * n
            secs, mc, halo = bench(args.mpirun, n, nx, 2048 if kind == "weak" else N_STRONG)
            rows.append({"kind": kind, "ranks": n, "nx": nx, "seconds": secs,
                         "mcells_per_s": mc, "halo_fraction": halo})
            print(f"{kind:6s} ranks={n:2d}  {mc:7.0f} Mcell/s  halo {halo:.1%}", flush=True)

    with open(os.path.join(wavedata.ROOT, "bench", "mpi_scaling.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, os.path.join(wavedata.ROOT, "docs", "img", "mpi_scaling.png"))


if __name__ == "__main__":
    main()

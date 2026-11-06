"""Error against the exact solution as a function of the time step.

For each precision, run the homogeneous point-source case at h = 10 m with
dt = cfl * dt_max and measure the worst relative L2 misfit over three
receivers. Writes bench/cfl_sweep.csv and docs/img/cfl_sweep.png.

    python scripts/cfl_sweep.py [--backend stream]
"""

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_analytic import misfit  # noqa: E402

YMAX = 10.0
CFLS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def sweep(backend):
    runs = [
        ("fp64", dict(backend=backend, double=True)),
        ("fp32", dict(backend=backend)),
        ("fp16 velocity", dict(backend="halfv")),
        ("fp16 fields", dict(backend="half")),
        ("fp16 fields, delta form", dict(backend="halfd")),
    ]
    rows = []
    for name, kw in runs:
        for cfl in CFLS:
            err = misfit(kw["backend"], 10.0, cfl=cfl, double=kw.get("double", False))
            rows.append({"precision": name, "cfl": cfl, "rel_l2": err})
            print(f"{name:14s} cfl={cfl:4.2f}  err={err:.3e}", flush=True)
    return rows


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"fp64": "#191919", "fp32": "#257de0", "fp16 velocity": "#8a63d2",
              "fp16 fields": "#f47230", "fp16 fields, delta form": "#00a37a"}
    styles = {"fp64": dict(lw=1.2, ls="--"), "fp32": dict(lw=2),
              "fp16 velocity": dict(lw=2), "fp16 fields": dict(lw=2),
              "fp16 fields, delta form": dict(lw=2)}
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for name in colors:
        r = [x for x in rows if x["precision"] == name]
        cfl = np.array([x["cfl"] for x in r])
        err = np.array([x["rel_l2"] for x in r])
        # fp16 fields diverge at small dt; show where, without stretching the axis
        bad = ~np.isfinite(err) | (err > YMAX)
        if bad.any():
            worst = cfl[bad].max()
            ax.annotate(f"diverges below cfl {worst:g}", (worst, YMAX), xytext=(0.06, 3),
                        fontsize=9, color="#191919",
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8))
        ax.plot(cfl[~bad], err[~bad], marker="o", ms=4, color=colors[name], label=name,
                **styles[name])
    # reference slope, offset below the curves: leapfrog error is O(dt^2)
    c = np.array([0.1, 0.9])
    ax.plot(c, 0.35 * 2.1e-2 * (c / 0.5) ** 2, color="#999999", lw=1, ls=":")
    ax.text(0.3, 0.35 * 2.1e-2 * (0.3 / 0.5) ** 2 / 1.9, "slope dt²", color="#666666",
            fontsize=9, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(None, YMAX)
    ticks = (0.05, 0.1, 0.2, 0.4, 0.8)
    ax.set_xticks(ticks, [f"{c:g}" for c in ticks])
    ax.minorticks_off()
    ax.set_xlabel("time step as a fraction of the stability limit")
    ax.set_ylabel("relative L2 error vs exact solution")
    ax.set_title("Accuracy vs time step, h = 10 m", loc="left")
    ax.grid(color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="stream")
    args = ap.parse_args()
    rows = sweep(args.backend)
    os.makedirs(os.path.join(ROOT, "bench"), exist_ok=True)
    with open(os.path.join(ROOT, "bench", "cfl_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["precision", "cfl", "rel_l2"])
        w.writeheader()
        w.writerows(rows)
    plot(rows, os.path.join(ROOT, "docs", "img", "cfl_sweep.png"))


if __name__ == "__main__":
    main()

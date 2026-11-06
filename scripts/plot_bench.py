"""Throughput vs grid size, one panel per precision.

    python scripts/plot_bench.py bench/results.csv --triad-gbs 184.8 --save docs/img
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt

# Fixed series order, never re-coloured when a backend is missing.
SERIES = [
    ("cpu", "CPU, 8 threads", "#257de0"),
    ("naive", "naive", "#f47230"),
    ("shared", "shared tiles", "#00b894"),
    ("stream", "register streaming", "#f2a600"),
    ("fused", "fused 2-step", "#ee7fac"),
    ("half", "fp16 storage", "#008a17"),
    ("halfd", "fp16, delta form", "#8a63d2"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--triad-gbs", type=float, required=True,
                    help="measured triad bandwidth from `wavegpu bandwidth`")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    data = defaultdict(list)
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            data[(r["backend"], r["precision"])].append((int(r["n"]), float(r["mcells_per_s"]) / 1e3))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, prec in zip(axs, ("fp32", "fp64")):
        bytes_per_cell = 16 if prec == "fp32" else 32
        roof = args.triad_gbs / bytes_per_cell  # Gcell/s if only DRAM limited
        ax.hlines(roof, 200, 9500, color=TEXT2, lw=1.2, ls=(0, (4, 3)))
        ax.text(256, roof * 1.02, f"GPU DRAM limit, {bytes_per_cell} B/cell at {args.triad_gbs:.0f} GB/s",
                color=TEXT2, fontsize=9, va="bottom")
        ends = []
        top = roof
        for key, label, color in SERIES:
            pts = sorted(data.get((key, prec), []))
            if not pts:
                continue
            xs, ys = zip(*pts)
            top = max(top, max(ys))
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, label=label,
                    markeredgecolor="white", markeredgewidth=1)
            ends.append([ys[-1], xs[-1], label])
        # fp32 lines end well apart: label them directly. fp64 lines overlap,
        # so that panel gets a legend instead.
        if prec == "fp32":
            ends.sort()
            min_gap = top * 1.15 * 0.06
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
            for y, x, label in ends:
                ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=9, color=TEXT)
        else:
            ax.legend(frameon=False, loc="center right", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([256, 512, 1024, 2048, 4096, 8192])
        ax.set_xticklabels(["256²", "512²", "1024²", "2048²", "4096²", "8192²"])
        ax.set_xlim(200, 18000)
        ax.set_ylim(0, top * 1.15 if prec == "fp32" else roof * 1.22)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("grid size")
        ax.set_title(f"{prec} arithmetic", loc="left", fontsize=11, color=TEXT)
    axs[0].set_ylabel("throughput (Gcell/s)")
    fig.suptitle("2D acoustic update, 8th order, RTX 3050 Laptop vs i7-12700H",
                 x=0.01, ha="left", fontsize=12, color=TEXT)

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        fig.savefig(os.path.join(args.save, "throughput.png"), dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()

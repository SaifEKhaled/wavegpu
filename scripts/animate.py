"""GIF of a shot propagating through the model.

    wavegpu forward ... --snap-every 60 --out out/anim
    python scripts/animate.py out/anim --model data/vp_marmousi_bi --vscale 1000 \
        --save docs/img/marmousi_shot.gif
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import wavedata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--vscale", type=float, default=1.0)
    ap.add_argument("--model-shape", default="1601x401", help="nx x nz of the model file")
    ap.add_argument("--decimate", type=int, default=1, help="same value as given to wavegpu")
    ap.add_argument("--save", required=True)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    import json
    with open(os.path.join(args.run, "meta.json")) as f:
        m = json.load(f)
    nx, nz, dx, dt = m["nx"], m["nz"], m["dx"], m["dt"]
    mnx, mnz = (int(x) for x in args.model_shape.split("x"))
    v = np.fromfile(args.model, np.float32).reshape(mnx, mnz)[::args.decimate, ::args.decimate]
    v = v * args.vscale
    assert v.shape == (nx, nz), f"model {v.shape} does not match run {(nx, nz)}"

    steps = sorted(int(os.path.basename(p)[5:10]) for p in glob.glob(os.path.join(args.run, "snap_*.bin")))
    # Display gain proportional to t, the usual seismic trick: it offsets
    # geometric spreading so reflections stay visible as the front expands.
    snaps = [wavedata.load_snap(args.run, s, m) * (s * dt) for s in steps]
    clip = np.percentile(np.abs(np.stack(snaps[len(snaps) // 4:])), 99.5)

    ext = [0, (nx - 1) * dx / 1e3, (nz - 1) * dx / 1e3, 0]
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=90, constrained_layout=True)
    ax.imshow(v.T / 1e3, extent=ext, aspect="auto", cmap="gray", alpha=0.9)
    wave = ax.imshow(np.zeros((nz, nx)), extent=ext, aspect="auto", cmap="seismic",
                     vmin=-clip, vmax=clip)
    title = ax.set_title("", loc="left", fontsize=10)
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("depth (km)")

    def frame(k):
        s = snaps[k]
        a = np.clip(np.abs(s) / clip, 0, 1)
        wave.set_data(s.T)
        wave.set_alpha(np.sqrt(a.T))
        title.set_text(f"t = {steps[k] * dt:.2f} s")
        return wave, title

    anim = FuncAnimation(fig, frame, frames=len(snaps), blit=False)
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    anim.save(args.save, writer=PillowWriter(fps=args.fps))
    print(f"{len(snaps)} frames -> {args.save} ({os.path.getsize(args.save) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

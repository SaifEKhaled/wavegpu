"""Figures for an `wavegpu rtm` run.

    python scripts/plot_rtm.py out/rtm [--save docs/img]
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import laplace


def load(d, name, shape):
    return np.fromfile(os.path.join(d, name), np.float32).reshape(shape)


def process(image, illum, eps_frac=1e-3):
    """Illumination-normalised image with a Laplacian filter.

    Zero-lag cross-correlation picks up strong low-wavenumber energy where
    the source and receiver wavefields travel together (diving waves,
    back-scattering at sharp contrasts). The Laplacian acts as a k^2 high-pass
    that removes most of it; the sign flip keeps reflector polarity.
    """
    img = image / (illum + eps_frac * illum.max())
    return -laplace(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--save", default=None, help="folder for PNGs (default: show)")
    ap.add_argument("--clip", type=float, default=98.0, help="percentile clip")
    args = ap.parse_args()

    with open(os.path.join(args.run, "meta.json")) as f:
        m = json.load(f)
    shape = (m["nx"], m["nz"])
    ext = [0, (m["nx"] - 1) * m["dx"] / 1e3, (m["nz"] - 1) * m["dz"] / 1e3, 0]

    v = load(args.run, "v_true.bin", shape)
    vs = load(args.run, "v_smooth.bin", shape)
    img = process(load(args.run, "image.bin", shape), load(args.run, "illum.bin", shape))
    # Mute the water column: nothing to image there, only source/receiver noise.
    water = v <= v[:, :1] * 1.001
    img[np.cumprod(water, axis=1).astype(bool)] = 0

    clip = np.percentile(np.abs(img), args.clip)
    fig, axs = plt.subplots(3, 1, figsize=(10, 9.5), constrained_layout=True)
    for ax, data, title, kw in (
        (axs[0], v.T / 1e3, "True velocity (km/s)", dict(cmap="viridis")),
        (axs[1], vs.T / 1e3, "Migration velocity: smoothed (km/s)", dict(cmap="viridis")),
        (axs[2], img.T, f"RTM image, {m['nshots']} shots, {m['f0']:g} Hz Ricker",
         dict(cmap="gray", vmin=-clip, vmax=clip)),
    ):
        im = ax.imshow(data, extent=ext, aspect="auto", **kw)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("depth (km)")
        if kw.get("cmap") == "viridis":
            fig.colorbar(im, ax=ax, pad=0.01)
        else:
            fig.colorbar(im, ax=ax, pad=0.01).set_ticks([])
    axs[2].set_xlabel("distance (km)")

    # middle shot: observed vs residual (direct wave removed)
    nt, nr = m["nt"], m["n_rec"]
    obs = load(args.run, "shot_obs.bin", (nt, nr))
    res = load(args.run, "shot_residual.bin", (nt, nr))
    fig2, ax2 = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True, sharey=True)
    text = [0, (nr - 1) * m["dx"] / 1e3, (nt - 1) * m["dt"], 0]
    for ax, d, t in ((ax2[0], obs, "observed shot"), (ax2[1], res, "residual (direct wave removed)")):
        c = np.percentile(np.abs(d), 99)
        ax.imshow(d, extent=text, aspect="auto", cmap="gray", vmin=-c, vmax=c)
        ax.set_title(t, loc="left", fontsize=11)
        ax.set_xlabel("receiver position (km)")
    ax2[0].set_ylabel("time (s)")

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        fig.savefig(os.path.join(args.save, "rtm_marmousi.png"), dpi=130)
        fig2.savefig(os.path.join(args.save, "shot_gather.png"), dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()

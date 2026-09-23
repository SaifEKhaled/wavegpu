"""Helpers for reading wavegpu output directories."""

import json
import os
import subprocess

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_binary():
    for d in ("build", "build-cpu"):
        p = os.path.join(ROOT, d, "wavegpu")
        if os.path.exists(p):
            return p
    raise FileNotFoundError("wavegpu binary not found; build it first (see README)")


def run(cmd, *args, **opts):
    """Run `wavegpu cmd --k v ...` and return stdout."""
    argv = [find_binary(), cmd, *args]
    for k, v in opts.items():
        k = "--" + k.replace("_", "-")
        if v is True:
            argv.append(k)
        elif v is not None and v is not False:
            argv += [k, str(v)]
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)}\n{res.stderr}")
    return res.stdout


def load(outdir):
    with open(os.path.join(outdir, "meta.json")) as f:
        meta = json.load(f)
    seis = np.fromfile(os.path.join(outdir, "seis.bin"), dtype=np.float32)
    seis = seis.reshape(meta["nt"], meta["n_rec"])
    return meta, seis


def load_snap(outdir, it, meta):
    a = np.fromfile(os.path.join(outdir, f"snap_{it:05d}.bin"), dtype=np.float32)
    return a.reshape(meta["nx"], meta["nz"])

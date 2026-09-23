"""Compare modelled traces against the exact 2D Green's function.

Run with pytest, or directly:  python tests/test_analytic.py [backend]
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from analytic import green2d_ricker  # noqa: E402
import wavedata  # noqa: E402

C = 2000.0
F0 = 10.0
L = 4000.0  # model size [m]
TMAX = 1.0
OFFSETS = (400.0, 800.0, 1200.0)


def model_traces(backend, h, double=False, cfl=0.5):
    """Source in the centre, receivers along a horizontal line through it."""
    n = int(round(L / h)) + 1
    with tempfile.TemporaryDirectory() as out:
        wavedata.run(
            "forward", backend=backend, nx=n, nz=n, dx=h, constant=C, f0=F0, tmax=TMAX,
            sx=L / 2, sz=L / 2, rec_z=L / 2, rec_dx=h, cfl=cfl, nb=60,
            double=double, out=out)
        meta, seis = wavedata.load(out)
    t = np.arange(meta["nt"]) * meta["dt"]
    traces = {}
    for off in OFFSETS:
        ir = int(round((L / 2 + off) / h))
        traces[off] = seis[:, ir]
    return t, traces


def misfit(backend, h, **kw):
    """Worst relative L2 error over the receivers."""
    t, traces = model_traces(backend, h, **kw)
    errs = []
    for off, tr in traces.items():
        ref = green2d_ricker(off, t, C, F0)
        errs.append(np.linalg.norm(tr - ref) / np.linalg.norm(ref))
    return max(errs)


def test_matches_green_function(backend=os.environ.get("WAVE_BACKEND", "cpu")):
    err = misfit(backend, 10.0, cfl=0.25)
    print(f"{backend}: relative L2 error at h=10 m, cfl=0.25: {err:.2e}")
    assert err < 0.01


def test_second_order_convergence(backend=os.environ.get("WAVE_BACKEND", "cpu")):
    # dt is tied to h through the CFL number, so the leapfrog error O(dt^2)
    # dominates the 8th-order spatial error and we expect order ~2.
    e1 = misfit(backend, 20.0)
    e2 = misfit(backend, 10.0)
    order = np.log2(e1 / e2)
    print(f"{backend}: err(20m)={e1:.2e} err(10m)={e2:.2e} observed order {order:.2f}")
    assert 1.7 < order < 2.3


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    test_matches_green_function(be)
    test_second_order_convergence(be)

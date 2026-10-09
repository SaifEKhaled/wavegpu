"""Every CUDA kernel must reproduce the CPU reference.

Grid sizes are deliberately awkward (not multiples of any block size) so
that tile edges, the pitch padding and the last partial x-chunk all get hit.
Skipped automatically if the binary was built without CUDA.
"""

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import wavedata  # noqa: E402

GPU_BACKENDS = ("naive", "shared", "stream", "fused")
SIZES = ((97, 61), (130, 257), (301, 33))


def has_cuda():
    try:
        out = wavedata.run("bandwidth", mb=1, reps=1)
        return "device" in out
    except Exception:
        return False


def layered(nx, nz, path):
    """Three layers plus a dipping interface, written as float32 m/s."""
    x, z = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    v = np.full((nx, nz), 1500.0, np.float32)
    v[z > nz // 3] = 2200.0
    v[z > nz // 2 + x // 4] = 3000.0
    v.tofile(path)


def shot(backend, nx, nz, model, out, double=False, graphs=False):
    wavedata.run("forward", backend=backend, model=model, nx=nx, nz=nz, dx=10, f0=8,
                 tmax=0.6, nb=17, sx=nx * 5, sz=30, rec_z=30, rec_dx=10, double=double,
                 snap_every=40, graphs=graphs, out=out)
    meta, seis = wavedata.load(out)
    snap = wavedata.load_snap(out, 40, meta)
    return seis, snap


@pytest.mark.skipif(not has_cuda(), reason="built without CUDA")
@pytest.mark.parametrize("nx,nz", SIZES)
@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("double", (False, True))
def test_matches_cpu(backend, nx, nz, double):
    with tempfile.TemporaryDirectory() as d:
        model = os.path.join(d, "v.bin")
        layered(nx, nz, model)
        ref_seis, ref_snap = shot("cpu", nx, nz, model, os.path.join(d, "cpu"), double)
        seis, snap = shot(backend, nx, nz, model, os.path.join(d, backend), double)

    # Output files are float32 either way, so fp64 runs can only agree to
    # float32 rounding; fp32 runs also differ in FMA contraction and summation order.
    tol = 1e-7 if double else 1e-5
    assert np.abs(seis - ref_seis).max() <= tol * np.abs(ref_seis).max()
    assert np.abs(snap - ref_snap).max() <= tol * np.abs(ref_snap).max()


@pytest.mark.skipif(not has_cuda(), reason="built without CUDA")
@pytest.mark.parametrize("backend", ("naive", "stream"))
def test_graphs_bitwise_identical(backend):
    """Graph replay launches the same kernels in the same order: results must
    match the plain launches exactly, including source and receiver timing.
    snap_every=40 is not a multiple of the 32-step graph, so the remainder
    path between graph launches is exercised too."""
    nx, nz = 130, 257
    with tempfile.TemporaryDirectory() as d:
        model = os.path.join(d, "v.bin")
        layered(nx, nz, model)
        a = shot(backend, nx, nz, model, os.path.join(d, "plain"))
        b = shot(backend, nx, nz, model, os.path.join(d, "graph"), graphs=True)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])

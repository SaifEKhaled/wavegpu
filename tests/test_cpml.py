import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import wavedata  # noqa: E402
from test_backends import has_cuda, layered  # noqa: E402

C, H, F0, TMAX = 2000.0, 10.0, 15.0, 0.9
BOX, PAD = 1200.0, 1000.0


def line(backend, L, nb, sx, sz, boundary):
    n = int(round(L / H)) + 1
    with tempfile.TemporaryDirectory() as out:
        wavedata.run("forward", backend=backend, nx=n, nz=n, dx=H, constant=C, f0=F0,
                     tmax=TMAX, sx=sx, sz=sz, rec_z=sz, rec_dx=H, cfl=0.5, nb=nb,
                     boundary=boundary, out=out)
        return wavedata.load(out)[1]


def reflection(backend, nb, boundary):
    # same shot in a box big enough that nothing comes back within TMAX
    ref = line(backend, BOX + 2 * PAD, 20, PAD + 300, PAD + BOX / 2, "sponge")
    ref = ref[:, int(PAD / H):int((PAD + BOX) / H) + 1]
    s = line(backend, BOX, nb, 300, BOX / 2, boundary)
    return np.linalg.norm(s - ref) / np.linalg.norm(ref)


def test_cpml_beats_a_much_wider_sponge():
    cpml = reflection("cpu", 10, "cpml")
    sponge = reflection("cpu", 40, "sponge")
    assert cpml < 1e-3
    assert cpml < sponge / 10


@pytest.mark.skipif(not has_cuda(), reason="built without CUDA")
@pytest.mark.parametrize("backend", ["naive", "shared", "stream"])
@pytest.mark.parametrize("graphs", [False, True])
def test_gpu_cpml_matches_cpu(backend, graphs):
    nx, nz = 97, 61
    with tempfile.TemporaryDirectory() as d:
        model = os.path.join(d, "v.bin")
        layered(nx, nz, model)
        seis = {}
        for be in ("cpu", backend):
            out = os.path.join(d, be)
            wavedata.run("forward", backend=be, model=model, nx=nx, nz=nz, dx=10, f0=8,
                         tmax=0.6, nb=9, sx=nx * 5, sz=30, rec_z=30, rec_dx=10,
                         boundary="cpml", graphs=graphs and be != "cpu", out=out)
            seis[be] = wavedata.load(out)[1]
    err = np.linalg.norm(seis[backend] - seis["cpu"]) / np.linalg.norm(seis["cpu"])
    assert err < 1e-5


@pytest.mark.skipif(not has_cuda(), reason="built without CUDA")
@pytest.mark.parametrize("backend", ["fused", "half", "halfv", "halfd"])
def test_unsupported_backends_refuse(backend):
    with pytest.raises(RuntimeError, match="cpml"):
        line(backend, 400.0, 10, 200, 200, "cpml")

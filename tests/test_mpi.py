import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import wavedata  # noqa: E402

MPIRUN = shutil.which("mpirun")


def features():
    try:
        return wavedata.run("features").split()
    except Exception:
        return []


pytestmark = pytest.mark.skipif(MPIRUN is None or "mpi" not in features(),
                                reason="built without MPI or no mpirun")

BACKENDS = ["cpu"] + (["naive", "stream"] if "cuda" in features() else [])
OPTS = dict(constant=2000, nx=157, nz=83, dx=10, f0=12, tmax=0.5, nb=15, sx=300, sz=400,
            rec_z=200, rec_dx=10, snap_every=100)


def forward(ranks, out, **kw):
    argv = [wavedata.find_binary(), "forward"]
    for k, v in {**OPTS, **kw}.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    argv += ["--out", out]
    if ranks > 1:
        argv = [MPIRUN, "--oversubscribe", "-n", str(ranks)] + argv
    env = dict(os.environ, OMP_NUM_THREADS="1")
    return subprocess.run(argv, capture_output=True, text=True, env=env)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("boundary", ["sponge", "cpml"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_same_bits_as_one_process(backend, boundary, ranks):
    with tempfile.TemporaryDirectory() as d:
        ref, par = os.path.join(d, "ref"), os.path.join(d, "par")
        assert forward(1, ref, backend=backend, boundary=boundary).returncode == 0
        res = forward(ranks, par, backend=backend, boundary=boundary)
        assert res.returncode == 0, res.stderr
        for f in ("seis.bin", "snap_00100.bin"):
            a = np.fromfile(os.path.join(ref, f), np.float32)
            b = np.fromfile(os.path.join(par, f), np.float32)
            assert np.array_equal(a, b), f


def test_too_many_ranks_is_an_error():
    with tempfile.TemporaryDirectory() as d:
        res = forward(4, d, backend="cpu", boundary="cpml", nx=60)
        assert res.returncode != 0
        assert "too many ranks" in res.stderr


@pytest.mark.skipif("cuda" not in features(), reason="rtm needs CUDA")
@pytest.mark.parametrize("ranks", [2, 3])
def test_rtm_shots_split_over_ranks(ranks):
    with tempfile.TemporaryDirectory() as d:
        v = np.full((160, 80), 1.5, np.float32)
        v[:, 40:] = 2.5
        v.tofile(os.path.join(d, "m.bin"))
        argv = [wavedata.find_binary(), "rtm", "--model", os.path.join(d, "m.bin"),
                "--nx", "160", "--nz", "80", "--dx", "10", "--dz", "10", "--vscale", "1000",
                "--f0", "15", "--tmax", "0.6", "--nb", "20", "--sz", "20", "--rec-z", "20",
                "--rec-dx", "10", "--nshots", "5", "--smooth", "5"]
        images = []
        for n in (1, ranks):
            out = os.path.join(d, f"r{n}")
            cmd = argv + ["--out", out]
            if n > 1:
                cmd = [MPIRUN, "--oversubscribe", "-n", str(n)] + cmd
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, res.stderr
            images.append(np.fromfile(os.path.join(out, "image.bin"), np.float32))
        a, b = images
        assert np.abs(a).max() > 0
        # partial images are summed in a different order: not bit-identical
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max()

"""fp16 storage backends: where they are accurate and where they are not."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_analytic import misfit  # noqa: E402
from test_backends import has_cuda  # noqa: E402

pytestmark = pytest.mark.skipif(not has_cuda(), reason="built without CUDA")


def test_fp16_velocity_is_harmless():
    # v^2 dt^2 rounded to 11 bits shifts travel times slightly; small next to
    # the discretisation error.
    assert misfit("halfv", 10.0, cfl=0.25) < 1e-2


def test_fp16_fields_near_stability_limit():
    # At CFL 0.5 the per-step change in p is large enough to survive fp16
    # rounding: error stays close to the fp32 value (2.1e-2).
    assert misfit("half", 10.0, cfl=0.5) < 3e-2


def test_fp16_fields_break_down_at_small_dt():
    # Documented failure: with a small time step the increment
    # 2p - p_prev + v^2 dt^2 lap(p) - p is below half an fp16 ulp of p and is
    # rounded away. If this ever passes with a small error, the README is wrong.
    assert misfit("half", 10.0, cfl=0.25) > 0.2


@pytest.mark.parametrize("cfl, bound", [(0.5, 3e-2), (0.25, 2e-2), (0.1, 1.5e-2)])
def test_delta_form_survives_small_dt(cfl, bound):
    assert misfit("halfd", 10.0, cfl=cfl) < bound

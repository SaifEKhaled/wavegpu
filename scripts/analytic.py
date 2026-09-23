"""Exact solution for a point source in a homogeneous 2D medium.

The solver integrates  p_tt = c^2 lap(p) + c^2 f(t) delta(x - xs)
(the source is scaled by v^2 dt^2 / (dx dz) on the grid). With the 2D
Green's function  G = H(ct - r) / (2 pi c sqrt(c^2 t^2 - r^2))  the response is

    p(r, t) = c^2 * int_0^t f(t - tau) G(r, tau) dtau

Substituting tau = (r/c) cosh(s) removes the 1/sqrt singularity:

    p(r, t) = 1/(2 pi) * int_0^{acosh(ct/r)} f(t - (r/c) cosh s) ds
"""

import numpy as np


def ricker(t, f0):
    t0 = 1.5 / f0
    a = (np.pi * f0 * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def green2d_ricker(r, t, c, f0, n_quad=4000):
    """Pressure at distance r for times t (array)."""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t)
    arrived = c * t > r
    smax = np.arccosh(c * t[arrived] / r)
    # Midpoint rule on [0, smax] for every time sample at once. The integrand
    # is smooth after the substitution, so this converges quickly.
    u = (np.arange(n_quad) + 0.5) / n_quad
    s = smax[:, None] * u[None, :]
    tau = (r / c) * np.cosh(s)
    vals = ricker(t[arrived][:, None] - tau, f0)
    out[arrived] = vals.mean(axis=1) * smax / (2.0 * np.pi)
    return out

#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define WAVE_HD __host__ __device__ __forceinline__
#else
#define WAVE_HD inline
#endif

namespace wave {

// Half-width of the spatial stencil. 8th order central differences need 4
// neighbours on each side.
constexpr int R = 4;

// Second-derivative coefficients for the 8th order central stencil:
//   f''(x) ~ (1/h^2) * [c0 f(x) + sum_k ck (f(x+kh) + f(x-kh))]
constexpr double C0 = -205.0 / 72.0;
constexpr double C1 = 8.0 / 5.0;
constexpr double C2 = -1.0 / 5.0;
constexpr double C3 = 8.0 / 315.0;
constexpr double C4 = -1.0 / 560.0;
constexpr double COEF[R + 1] = {C0, C1, C2, C3, C4};

// 8th order first derivative: f'(x) ~ (1/h) sum dk (f(x+kh) - f(x-kh))
constexpr double D1[R + 1] = {0.0, 4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0};

// Largest eigenvalue magnitude of the 1D stencil (its symbol at k*h = pi).
// Leapfrog is stable when dt^2 * v^2 * lambda_max <= 4.
inline double stencil_symbol_max() {
    double s = C0;
    for (int k = 1; k <= R; ++k) s += 2.0 * COEF[k] * ((k % 2) ? -1.0 : 1.0);
    return std::fabs(s);
}

// Largest stable time step for a given max velocity and grid spacing.
inline double dt_max(double vmax, double dx, double dz) {
    const double lam = stencil_symbol_max() * (1.0 / (dx * dx) + 1.0 / (dz * dz));
    return 2.0 / (vmax * std::sqrt(lam));
}

// Damping coefficient eta(i) for a sponge layer of nb cells next to the halo.
// Quadratic ramp: zero in the interior, eta_max at the outer edge.
// n is the padded size of this dimension (halo included).
WAVE_HD float sponge_1d(int i, int n, int nb) {
    int d = 0;
    if (i < R + nb) d = R + nb - i;
    else if (i >= n - R - nb) d = i - (n - R - nb - 1);
    const float r = static_cast<float>(d) / static_cast<float>(nb);
    return r * r;
}

}  // namespace wave

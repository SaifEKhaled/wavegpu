#pragma once

#include <cmath>
#include <vector>

namespace wave {

// Ricker wavelet with peak frequency f0, delayed by t0 = 1.5/f0 so it starts
// (numerically) at zero.
inline double ricker(double t, double f0) {
    const double t0 = 1.5 / f0;
    const double a = M_PI * f0 * (t - t0);
    return (1.0 - 2.0 * a * a) * std::exp(-a * a);
}

inline std::vector<float> ricker_trace(int nt, double dt, double f0) {
    std::vector<float> w(nt);
    for (int i = 0; i < nt; ++i) w[i] = static_cast<float>(ricker(i * dt, f0));
    return w;
}

}  // namespace wave

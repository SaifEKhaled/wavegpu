#pragma once

#include "wave/stencil.hpp"

namespace wave {

template <typename T>
struct PmlParams {
    T c[R + 1];   // second derivative coefficients along this direction
    T d1[R + 1];  // first derivative coefficients
    int pitch, nx_pad, nz_pad;
    int w;        // band width on each side: nb + R
};

// x bands: threadIdx.x runs along z (coalesced). z bands: threadIdx.x runs across the band.
template <int DIR, typename T>
__device__ __forceinline__ bool band_cell(const PmlParams<T>& Q, int& ix, int& iz) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    const int t = DIR == 0 ? u : v, j = DIR == 0 ? v : u;
    const int w = Q.w, nx_pad = Q.nx_pad, nz_pad = Q.nz_pad;
    const int n = DIR == 0 ? nx_pad : nz_pad;
    if (j >= 2 * w) return false;
    const int c = j < w ? R + j : n - R - 2 * w + j;
    if (j >= w && c < R + w) return false;  // narrow grid: bands overlap
    if (DIR == 0) {
        ix = c;
        iz = t + R;
        return iz < nz_pad - R;
    }
    iz = c;
    ix = t + R;
    return ix < nx_pad - R;
}

template <typename T, int DIR>
__global__ void pml_psi(const T* __restrict__ p, T* __restrict__ psi,
                        const float* __restrict__ a, const float* __restrict__ b,
                        PmlParams<T> Q) {
    int ix, iz;
    if (!band_cell<DIR>(Q, ix, iz)) return;
    const int c = DIR == 0 ? ix : iz;
    if (a[c] == 0.0f) return;
    const int s = DIR == 0 ? Q.pitch : 1;
    const std::size_t i = static_cast<std::size_t>(ix) * Q.pitch + iz;
    T d = 0;
#pragma unroll
    for (int k = 1; k <= R; ++k) d += Q.d1[k] * (p[i + k * s] - p[i - k * s]);
    psi[i] = static_cast<T>(b[c]) * psi[i] + static_cast<T>(a[c]) * d;
}

template <typename T, int DIR>
__global__ void pml_corr(const T* __restrict__ p, T* __restrict__ q, const T* __restrict__ v,
                         const T* __restrict__ psi, T* __restrict__ zeta,
                         const float* __restrict__ a, const float* __restrict__ b,
                         PmlParams<T> Q) {
    int ix, iz;
    if (!band_cell<DIR>(Q, ix, iz)) return;
    const int c = DIR == 0 ? ix : iz;
    const int s = DIR == 0 ? Q.pitch : 1;
    const std::size_t i = static_cast<std::size_t>(ix) * Q.pitch + iz;
    T pdd = Q.c[0] * p[i], dpsi = 0;
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        pdd += Q.c[k] * (p[i + k * s] + p[i - k * s]);
        dpsi += Q.d1[k] * (psi[i + k * s] - psi[i - k * s]);
    }
    T z = 0;
    if (a[c] != 0.0f) {
        z = static_cast<T>(b[c]) * zeta[i] + static_cast<T>(a[c]) * (pdd + dpsi);
        zeta[i] = z;
    }
    q[i] += v[i] * (dpsi + z);
}

}  // namespace wave

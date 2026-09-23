#pragma once

// Update kernels. All three compute exactly the same thing as the CPU
// reference; they differ only in how p^n reaches the arithmetic units.
//
// Layout reminder: index = ix * pitch + iz, z contiguous. Threads are mapped
// with threadIdx.x along z so warps read contiguous memory.

#include "wave/stencil.hpp"

namespace wave {

template <typename T>
struct StepParams {
    T cz[R + 1];   // ck / dz^2
    T cx[R + 1];   // ck / dx^2
    T half_eta_dt; // eta_max * dt / 2
    int pitch, nx_pad, nz_pad, nb;
};

template <typename T>
__device__ __forceinline__ T damping(int ix, int iz, const StepParams<T>& P) {
    return P.half_eta_dt *
           static_cast<T>(sponge_1d(ix, P.nx_pad, P.nb) + sponge_1d(iz, P.nz_pad, P.nb));
}

// (1 + e) p^{n+1} = 2 p^n - (1 - e) p^{n-1} + v^2 dt^2 lap(p^n),  e = eta dt / 2
//
// Outside the sponge e == 0 and the division drops out. The branch is
// uniform for almost every warp, and it matters: fp64 division is a long
// software sequence, and on GeForce parts fp64 runs at 1/64 rate.
template <typename T>
__device__ __forceinline__ T leapfrog(T p, T q, T v, T lap, T e) {
    if (e == T(0)) return T(2) * p - q + v * lap;
    return (T(2) * p - (T(1) - e) * q + v * lap) / (T(1) + e);
}

// ---------------------------------------------------------------------------
// v1: one thread per cell, every neighbour straight from global memory.
// Neighbours along z are shared within a warp and hit L1; neighbours along x
// are 4 rows away and only get reuse through L1/L2 if the tile fits.

template <typename T>
__global__ void __launch_bounds__(256)
step_naive(const T* __restrict__ p, T* __restrict__ q, const T* __restrict__ v,
           StepParams<T> P) {
    const int iz = blockIdx.x * blockDim.x + threadIdx.x + R;
    const int ix = blockIdx.y * blockDim.y + threadIdx.y + R;
    if (iz >= P.nz_pad - R || ix >= P.nx_pad - R) return;

    const std::size_t i = static_cast<std::size_t>(ix) * P.pitch + iz;
    T lap = (P.cz[0] + P.cx[0]) * p[i];
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        lap += P.cz[k] * (p[i + k] + p[i - k]);
        lap += P.cx[k] * (p[i + k * P.pitch] + p[i - k * P.pitch]);
    }
    q[i] = leapfrog(p[i], q[i], v[i], lap, damping(ix, iz, P));
}

// ---------------------------------------------------------------------------
// v2: classic shared-memory tiling. A (BX + 2R) x (BZ + 2R) tile of p is
// staged once per block, then every stencil read comes from shared memory.
// The halo costs (BX+2R)(BZ+2R)/(BX*BZ) extra global reads: 1.88x for 16x32.

template <typename T, int BZ, int BX>
__global__ void __launch_bounds__(BZ * BX)
step_shared(const T* __restrict__ p, T* __restrict__ q, const T* __restrict__ v,
            StepParams<T> P) {
    constexpr int TZ = BZ + 2 * R;
    constexpr int TX = BX + 2 * R;
    __shared__ T tile[TX][TZ];

    const int z0 = blockIdx.x * BZ;  // tile origin, halo included
    const int x0 = blockIdx.y * BX;
    const int tid = threadIdx.y * BZ + threadIdx.x;

    for (int t = tid; t < TX * TZ; t += BZ * BX) {
        const int r = t / TZ, c = t % TZ;
        const int gx = x0 + r, gz = z0 + c;
        tile[r][c] = (gx < P.nx_pad && gz < P.pitch)
                         ? p[static_cast<std::size_t>(gx) * P.pitch + gz]
                         : T(0);
    }
    __syncthreads();

    const int iz = z0 + threadIdx.x + R;
    const int ix = x0 + threadIdx.y + R;
    if (iz >= P.nz_pad - R || ix >= P.nx_pad - R) return;

    const int tz = threadIdx.x + R, tx = threadIdx.y + R;
    const T c = tile[tx][tz];
    T lap = (P.cz[0] + P.cx[0]) * c;
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        lap += P.cz[k] * (tile[tx][tz + k] + tile[tx][tz - k]);
        lap += P.cx[k] * (tile[tx + k][tz] + tile[tx - k][tz]);
    }
    const std::size_t i = static_cast<std::size_t>(ix) * P.pitch + iz;
    q[i] = leapfrog(c, q[i], v[i], lap, damping(ix, iz, P));
}

// ---------------------------------------------------------------------------
// v3: register streaming. A block of BZ threads owns a strip of BZ z-values
// and marches along x over NX rows. Each thread keeps its own 2R+1 values
// along x in registers (a sliding window); only the z-neighbours of the
// current row go through shared memory. Every p value is read from global
// memory about (1 + 2R/NX)(1 + 2R/BZ) times instead of 1.88x.
//
// This is the 2D form of the "2.5D blocking" used for 3D seismic stencils.

template <typename T, int BZ, int NX>
__global__ void __launch_bounds__(BZ)
step_stream(const T* __restrict__ p, T* __restrict__ q, const T* __restrict__ v,
            StepParams<T> P) {
    __shared__ T row[BZ + 2 * R];

    const int tz = threadIdx.x;
    const int iz = blockIdx.x * BZ + tz + R;
    const int xbeg = blockIdx.y * NX + R;
    const int xend = min(xbeg + NX, P.nx_pad - R);
    const bool in_z = iz < P.pitch;  // safe to load
    const bool upd_z = iz < P.nz_pad - R;

    auto load = [&](int x, int z) -> T {
        return z < P.pitch ? p[static_cast<std::size_t>(x) * P.pitch + z] : T(0);
    };

    // window[k] holds p(x - R + k, iz)
    T window[2 * R + 1];
#pragma unroll
    for (int k = 0; k < 2 * R; ++k) window[k] = in_z ? load(xbeg - R + k, iz) : T(0);

    const T ez = P.half_eta_dt * static_cast<T>(sponge_1d(iz, P.nz_pad, P.nb));

    for (int x = xbeg; x < xend; ++x) {
        window[2 * R] = in_z ? load(x + R, iz) : T(0);

        __syncthreads();  // previous row fully consumed
        row[tz + R] = window[R];
        if (tz < R) {
            row[tz] = load(x, iz - R);
            row[tz + BZ + R] = load(x, iz + BZ);
        }
        __syncthreads();

        if (upd_z) {
            const T c = window[R];
            T lap = (P.cz[0] + P.cx[0]) * c;
#pragma unroll
            for (int k = 1; k <= R; ++k) {
                lap += P.cz[k] * (row[tz + R + k] + row[tz + R - k]);
                lap += P.cx[k] * (window[R + k] + window[R - k]);
            }
            const T e = ez + P.half_eta_dt * static_cast<T>(sponge_1d(x, P.nx_pad, P.nb));
            const std::size_t i = static_cast<std::size_t>(x) * P.pitch + iz;
            q[i] = leapfrog(c, q[i], v[i], lap, e);
        }

#pragma unroll
        for (int k = 0; k < 2 * R; ++k) window[k] = window[k + 1];
    }
}

// ---------------------------------------------------------------------------

template <typename T>
__global__ void inject(T* __restrict__ q, const T* __restrict__ v,
                       const std::size_t* __restrict__ idx, const float* __restrict__ data,
                       int n, int it, T inv_cell) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const std::size_t i = idx[j];
    // Sources never sit on top of each other, so no atomics needed.
    q[i] += v[i] * inv_cell * static_cast<T>(data[static_cast<std::size_t>(it) * n + j]);
}

template <typename T>
__global__ void sample(const T* __restrict__ p, const std::size_t* __restrict__ idx,
                       float* __restrict__ out, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = static_cast<float>(p[idx[j]]);
}

}  // namespace wave

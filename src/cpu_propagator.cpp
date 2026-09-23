// Reference implementation. Plain loops + OpenMP; this is what the CUDA
// kernels are checked against, so it favours clarity over speed.

#include <algorithm>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

#include "wave/propagator.hpp"
#include "wave/stencil.hpp"

namespace wave {
namespace {

// Ricker tails and the sponge produce lots of subnormal values; on x86 each
// one costs ~100 cycles. Flushing them to zero has no visible effect on the
// result (they are < 1e-38) and is what the GPU does by default for fp32.
void enable_flush_to_zero() {
#if defined(__x86_64__) || defined(_M_X64)
#pragma omp parallel
    {
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    }
#endif
}

template <typename T>
class CpuPropagator final : public Propagator {
public:
    explicit CpuPropagator(const Problem& p)
        : g_(p.grid), nt_(p.nt), inj_idx_(p.inj_idx), inj_data_(p.inj_data),
          rec_idx_(p.rec_idx) {
        const std::size_t n = g_.size();
        vdt2_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            vdt2_[i] = static_cast<T>(double(p.vel_pad[i]) * p.vel_pad[i] * p.dt * p.dt);
        cur_.assign(n, T(0));
        prev_.assign(n, T(0));
        seis_.assign(static_cast<std::size_t>(nt_) * rec_idx_.size(), 0.0f);

        for (int k = 0; k <= R; ++k) {
            cz_[k] = static_cast<T>(COEF[k] / (g_.dz * g_.dz));
            cx_[k] = static_cast<T>(COEF[k] / (g_.dx * g_.dx));
        }
        // Half the damping term, eta*dt/2, split into separable x and z parts.
        const T half = static_cast<T>(0.5 * p.eta_max * p.dt);
        ex_.resize(g_.nx_pad);
        ez_.resize(g_.nz_pad);
        for (int i = 0; i < g_.nx_pad; ++i) ex_[i] = half * sponge_1d(i, g_.nx_pad, g_.nb);
        for (int i = 0; i < g_.nz_pad; ++i) ez_[i] = half * sponge_1d(i, g_.nz_pad, g_.nb);
        enable_flush_to_zero();
        inv_cell_ = static_cast<T>(1.0 / (g_.dx * g_.dz));
    }

    void reset() override {
        std::fill(cur_.begin(), cur_.end(), T(0));
        std::fill(prev_.begin(), prev_.end(), T(0));
        std::fill(seis_.begin(), seis_.end(), 0.0f);
    }

    void record(int it) override {
        const std::size_t nr = rec_idx_.size();
        for (std::size_t r = 0; r < nr; ++r)
            seis_[it * nr + r] = static_cast<float>(cur_[rec_idx_[r]]);
    }

    void step(int it) override {
        const int pitch = g_.pitch;
        const int nxp = g_.nx_pad, nzp = g_.nz_pad;
        const T* __restrict p = cur_.data();
        T* __restrict q = prev_.data();  // holds p^{n-1}, overwritten with p^{n+1}
        const T* __restrict v = vdt2_.data();
        const T* __restrict ez = ez_.data();

#pragma omp parallel for schedule(static)
        for (int ix = R; ix < nxp - R; ++ix) {
            const T ex = ex_[ix];
#pragma omp simd
            for (int iz = R; iz < nzp - R; ++iz) {
                const std::size_t i = static_cast<std::size_t>(ix) * pitch + iz;
                T lap = (cz_[0] + cx_[0]) * p[i];
                for (int k = 1; k <= R; ++k) {
                    lap += cz_[k] * (p[i + k] + p[i - k]);
                    lap += cx_[k] * (p[i + k * pitch] + p[i - k * pitch]);
                }
                const T e = ex + ez[iz];
                q[i] = (T(2) * p[i] - (T(1) - e) * q[i] + v[i] * lap) / (T(1) + e);
            }
        }

        const std::size_t ni = inj_idx_.size();
        for (std::size_t j = 0; j < ni; ++j) {
            const std::size_t i = inj_idx_[j];
            q[i] += v[i] * inv_cell_ * static_cast<T>(inj_data_[it * ni + j]);
        }
        std::swap(cur_, prev_);
    }

    std::vector<float> seismogram() override { return seis_; }

    std::vector<float> wavefield() override {
        std::vector<float> out(static_cast<std::size_t>(g_.nx) * g_.nz);
        for (int ix = 0; ix < g_.nx; ++ix)
            for (int iz = 0; iz < g_.nz; ++iz)
                out[static_cast<std::size_t>(ix) * g_.nz + iz] =
                    static_cast<float>(cur_[g_.idx(ix, iz)]);
        return out;
    }

    std::string name() const override {
        return sizeof(T) == 4 ? "cpu-fp32" : "cpu-fp64";
    }

private:
    Grid g_;
    int nt_;
    std::vector<std::size_t> inj_idx_;
    std::vector<float> inj_data_;
    std::vector<std::size_t> rec_idx_;

    std::vector<T> vdt2_, cur_, prev_;
    std::vector<T> ex_, ez_;  // eta*dt/2 profiles
    std::vector<float> seis_;
    T cz_[R + 1], cx_[R + 1];
    T inv_cell_;
};

}  // namespace

std::unique_ptr<Propagator> make_cpu_propagator(const Problem& p, bool use_double) {
    if (use_double) return std::make_unique<CpuPropagator<double>>(p);
    return std::make_unique<CpuPropagator<float>>(p);
}

}  // namespace wave

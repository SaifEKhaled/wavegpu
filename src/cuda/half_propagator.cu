// Mixed precision: fields and/or velocity stored as fp16, arithmetic in fp32.
//
// The update is bandwidth bound (see README), so bytes per cell is the cost
// that matters:
//   fp32 everything     16 B/cell
//   halfv: v in fp16    14 B/cell
//   half:  all in fp16   8 B/cell
//   halfd: p and dp in fp16 10 B/cell
//
// fp16 has an 11-bit mantissa and underflows (to subnormals) below ~6e-5, so
// the pressure field is stored multiplied by FIELD_SCALE. The scheme is linear,
// so scaling the source scales the whole field; outputs are divided back.

#include <cuda_fp16.h>

#include "cuda_util.cuh"
#include "kernels.cuh"
#include "wave/propagator.hpp"

namespace wave {
namespace {

constexpr float FIELD_SCALE = 1024.0f;  // power of two: scaling itself is exact

__device__ __forceinline__ float load(const float* a, std::size_t i) { return a[i]; }
__device__ __forceinline__ float load(const __half* a, std::size_t i) { return __half2float(a[i]); }
__device__ __forceinline__ void store(float* a, std::size_t i, float x) { a[i] = x; }
__device__ __forceinline__ void store(__half* a, std::size_t i, float x) { a[i] = __float2half_rn(x); }

template <typename SP, typename SV>
__global__ void __launch_bounds__(256)
step_mixed(const SP* __restrict__ p, SP* __restrict__ q, const SV* __restrict__ v,
           StepParams<float> P) {
    const int iz = blockIdx.x * blockDim.x + threadIdx.x + R;
    const int ix = blockIdx.y * blockDim.y + threadIdx.y + R;
    if (iz >= P.nz_pad - R || ix >= P.nx_pad - R) return;

    const std::size_t i = static_cast<std::size_t>(ix) * P.pitch + iz;
    const float c = load(p, i);
    float lap = (P.cz[0] + P.cx[0]) * c;
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        lap += P.cz[k] * (load(p, i + k) + load(p, i - k));
        lap += P.cx[k] * (load(p, i + k * P.pitch) + load(p, i - k * P.pitch));
    }
    store(q, i, leapfrog(c, load(q, i), load(v, i), lap, damping(ix, iz, P)));
}

// All-fp16 version, two z-adjacent cells per thread with __half2 loads.
// iz is even (R and pitch are even), so every half2 access is 4-byte aligned;
// the z-neighbours i-4 .. i+5 are five aligned pairs.
__global__ void __launch_bounds__(256)
step_half2(const __half* __restrict__ p, __half* __restrict__ q, const __half* __restrict__ v,
           StepParams<float> P) {
    const int iz = 2 * (blockIdx.x * blockDim.x + threadIdx.x) + R;
    const int ix = blockIdx.y * blockDim.y + threadIdx.y + R;
    const int zend = P.nz_pad - R;
    if (iz >= zend || ix >= P.nx_pad - R) return;

    const std::size_t i = static_cast<std::size_t>(ix) * P.pitch + iz;
    auto pair = [](const __half* a, std::size_t j) {
        return __half22float2(*reinterpret_cast<const __half2*>(a + j));
    };

    float z[2 * R + 2];  // p(iz-4) .. p(iz+5)
#pragma unroll
    for (int k = 0; k < R + 1; ++k) {
        const float2 f = pair(p, i - R + 2 * k);
        z[2 * k] = f.x;
        z[2 * k + 1] = f.y;
    }
    float2 lap = make_float2((P.cz[0] + P.cx[0]) * z[R], (P.cz[0] + P.cx[0]) * z[R + 1]);
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        lap.x += P.cz[k] * (z[R + k] + z[R - k]);
        lap.y += P.cz[k] * (z[R + 1 + k] + z[R + 1 - k]);
        const float2 a = pair(p, i + k * P.pitch), b = pair(p, i - k * P.pitch);
        lap.x += P.cx[k] * (a.x + b.x);
        lap.y += P.cx[k] * (a.y + b.y);
    }
    const float2 qq = pair(q, i), vv = pair(v, i);
    const float ex = P.half_eta_dt * sponge_1d(ix, P.nx_pad, P.nb);
    const float r0 = leapfrog(z[R], qq.x, vv.x, lap.x, ex + P.half_eta_dt * sponge_1d(iz, P.nz_pad, P.nb));
    const float r1 = leapfrog(z[R + 1], qq.y, vv.y, lap.y,
                              ex + P.half_eta_dt * sponge_1d(iz + 1, P.nz_pad, P.nb));
    if (iz + 1 < zend)
        *reinterpret_cast<__half2*>(q + i) = __floats2half2_rn(r0, r1);
    else
        q[i] = __float2half_rn(r0);  // iz+1 is halo and must stay zero
}

template <typename SP, typename SV>
__global__ void inject_mixed(SP* __restrict__ q, const SV* __restrict__ v,
                             const std::size_t* __restrict__ idx,
                             const float* __restrict__ data, int n, int it, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const std::size_t i = idx[j];
    store(q, i, load(q, i) + load(v, i) * scale * data[static_cast<std::size_t>(it) * n + j]);
}

template <typename SP>
__global__ void sample_mixed(const SP* __restrict__ p, const std::size_t* __restrict__ idx,
                             float* __restrict__ out, int n, float inv_scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = load(p, idx[j]) * inv_scale;
}

template <typename SP, typename SV>
class MixedPropagator final : public Propagator {
public:
    MixedPropagator(const Problem& pb, const char* label)
        : g_(pb.grid), nt_(pb.nt), label_(label), n_inj_(static_cast<int>(pb.n_inj())),
          n_rec_(static_cast<int>(pb.n_rec())) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        const std::size_t n = g_.size();

        std::vector<SV> vdt2(n);
        for (std::size_t i = 0; i < n; ++i)
            vdt2[i] = SV(static_cast<float>(double(pb.vel_pad[i]) * pb.vel_pad[i] * pb.dt * pb.dt));
        vdt2_ = DeviceBuffer<SV>(n);
        vdt2_.upload(vdt2.data(), n);
        cur_ = DeviceBuffer<SP>(n);
        prev_ = DeviceBuffer<SP>(n);

        inj_idx_ = DeviceBuffer<std::size_t>(pb.inj_idx.size());
        inj_idx_.upload(pb.inj_idx.data(), pb.inj_idx.size());
        inj_data_ = DeviceBuffer<float>(pb.inj_data.size());
        inj_data_.upload(pb.inj_data.data(), pb.inj_data.size());
        rec_idx_ = DeviceBuffer<std::size_t>(pb.rec_idx.size());
        rec_idx_.upload(pb.rec_idx.data(), pb.rec_idx.size());
        seis_ = DeviceBuffer<float>(static_cast<std::size_t>(nt_) * n_rec_);

        for (int k = 0; k <= R; ++k) {
            P_.cz[k] = static_cast<float>(COEF[k] / (g_.dz * g_.dz));
            P_.cx[k] = static_cast<float>(COEF[k] / (g_.dx * g_.dx));
        }
        P_.half_eta_dt = static_cast<float>(0.5 * pb.eta_max * pb.dt);
        P_.pitch = g_.pitch;
        P_.nx_pad = g_.nx_pad;
        P_.nx_glob = g_.nx_pad;
        P_.nz_pad = g_.nz_pad;
        P_.nb = g_.nb;
        src_scale_ = scale() / static_cast<float>(g_.dx * g_.dz);
        reset();
    }

    ~MixedPropagator() override {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }

    void reset() override {
        CUDA_CHECK(cudaMemsetAsync(cur_.get(), 0, cur_.size() * sizeof(SP), stream_));
        CUDA_CHECK(cudaMemsetAsync(prev_.get(), 0, prev_.size() * sizeof(SP), stream_));
        if (seis_.size())
            CUDA_CHECK(cudaMemsetAsync(seis_.get(), 0, seis_.size() * sizeof(float), stream_));
    }

    void record(int it) override {
        if (n_rec_ == 0) return;
        sample_mixed<SP><<<(n_rec_ + 127) / 128, 128, 0, stream_>>>(
            cur_.get(), rec_idx_.get(), seis_.get() + static_cast<std::size_t>(it) * n_rec_,
            n_rec_, 1.0f / scale());
    }

    void step(int it) override {
        const int nz_upd = g_.nz_pad - 2 * R, nx_upd = g_.nx_pad - 2 * R;
        dim3 block(32, 8);
        if constexpr (sizeof(SP) == 2) {
            dim3 grid((nz_upd / 2 + 32) / 32, (nx_upd + 7) / 8);
            step_half2<<<grid, block, 0, stream_>>>(cur_.get(), prev_.get(), vdt2_.get(), P_);
        } else {
            dim3 grid((nz_upd + 31) / 32, (nx_upd + 7) / 8);
            step_mixed<SP, SV><<<grid, block, 0, stream_>>>(cur_.get(), prev_.get(), vdt2_.get(), P_);
        }
        if (n_inj_ > 0)
            inject_mixed<SP, SV><<<(n_inj_ + 127) / 128, 128, 0, stream_>>>(
                prev_.get(), vdt2_.get(), inj_idx_.get(), inj_data_.get(), n_inj_, it, src_scale_);
        std::swap(cur_, prev_);
    }

    void synchronize() override {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    std::vector<float> seismogram() override {
        synchronize();
        std::vector<float> out(seis_.size());
        seis_.download(out.data(), out.size());
        return out;
    }

    std::vector<float> wavefield() override {
        synchronize();
        std::vector<SP> full(cur_.size());
        cur_.download(full.data(), full.size());
        std::vector<float> out(static_cast<std::size_t>(g_.nx) * g_.nz);
        for (int ix = 0; ix < g_.nx; ++ix)
            for (int iz = 0; iz < g_.nz; ++iz)
                out[static_cast<std::size_t>(ix) * g_.nz + iz] =
                    static_cast<float>(full[g_.idx(ix, iz)]) / scale();
        return out;
    }

    std::string name() const override { return label_; }

private:
    static constexpr float scale() { return sizeof(SP) == 2 ? FIELD_SCALE : 1.0f; }

    Grid g_;
    int nt_;
    std::string label_;
    StepParams<float> P_{};
    float src_scale_;
    cudaStream_t stream_{};
    DeviceBuffer<SV> vdt2_;
    DeviceBuffer<SP> cur_, prev_;
    DeviceBuffer<std::size_t> inj_idx_, rec_idx_;
    DeviceBuffer<float> inj_data_, seis_;
    int n_inj_, n_rec_;
};

// Stores p and d = p^n - p^{n-1} so the per-step change isn't lost to fp16 rounding.
__device__ __forceinline__ float delta_update(float d, float v, float lap, float e) {
    if (e == 0.0f) return d + v * lap;
    return ((1.0f - e) * d + v * lap) / (1.0f + e);
}

__global__ void __launch_bounds__(256)
step_halfd(const __half* __restrict__ p, __half* __restrict__ pn, __half* __restrict__ d,
           const __half* __restrict__ v, StepParams<float> P) {
    const int iz = 2 * (blockIdx.x * blockDim.x + threadIdx.x) + R;
    const int ix = blockIdx.y * blockDim.y + threadIdx.y + R;
    const int zend = P.nz_pad - R;
    if (iz >= zend || ix >= P.nx_pad - R) return;

    const std::size_t i = static_cast<std::size_t>(ix) * P.pitch + iz;
    auto pair = [](const __half* a, std::size_t j) {
        return __half22float2(*reinterpret_cast<const __half2*>(a + j));
    };

    float z[2 * R + 2];  // p(iz-4) .. p(iz+5)
#pragma unroll
    for (int k = 0; k < R + 1; ++k) {
        const float2 f = pair(p, i - R + 2 * k);
        z[2 * k] = f.x;
        z[2 * k + 1] = f.y;
    }
    float2 lap = make_float2((P.cz[0] + P.cx[0]) * z[R], (P.cz[0] + P.cx[0]) * z[R + 1]);
#pragma unroll
    for (int k = 1; k <= R; ++k) {
        lap.x += P.cz[k] * (z[R + k] + z[R - k]);
        lap.y += P.cz[k] * (z[R + 1 + k] + z[R + 1 - k]);
        const float2 a = pair(p, i + k * P.pitch), b = pair(p, i - k * P.pitch);
        lap.x += P.cx[k] * (a.x + b.x);
        lap.y += P.cx[k] * (a.y + b.y);
    }
    const float2 dd = pair(d, i), vv = pair(v, i);
    const float ex = P.half_eta_dt * sponge_1d(ix, P.nx_pad, P.nb);
    const float d0 = delta_update(dd.x, vv.x, lap.x,
                                  ex + P.half_eta_dt * sponge_1d(iz, P.nz_pad, P.nb));
    const float d1 = delta_update(dd.y, vv.y, lap.y,
                                  ex + P.half_eta_dt * sponge_1d(iz + 1, P.nz_pad, P.nb));
    if (iz + 1 < zend) {
        *reinterpret_cast<__half2*>(d + i) = __floats2half2_rn(d0, d1);
        *reinterpret_cast<__half2*>(pn + i) = __floats2half2_rn(z[R] + d0, z[R + 1] + d1);
    } else {  // iz+1 is halo and must stay zero
        d[i] = __float2half_rn(d0);
        pn[i] = __float2half_rn(z[R] + d0);
    }
}

__global__ void inject_halfd(__half* __restrict__ pn, __half* __restrict__ d,
                             const __half* __restrict__ v, const std::size_t* __restrict__ idx,
                             const float* __restrict__ data, int n, int it, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const std::size_t i = idx[j];
    const float s = __half2float(v[i]) * scale * data[static_cast<std::size_t>(it) * n + j];
    pn[i] = __float2half_rn(__half2float(pn[i]) + s);
    d[i] = __float2half_rn(__half2float(d[i]) + s);
}

class DeltaHalfPropagator final : public Propagator {
public:
    explicit DeltaHalfPropagator(const Problem& pb)
        : g_(pb.grid), nt_(pb.nt), n_inj_(static_cast<int>(pb.n_inj())),
          n_rec_(static_cast<int>(pb.n_rec())) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        const std::size_t n = g_.size();

        std::vector<__half> vdt2(n);
        for (std::size_t i = 0; i < n; ++i)
            vdt2[i] = __half(static_cast<float>(double(pb.vel_pad[i]) * pb.vel_pad[i] * pb.dt * pb.dt));
        vdt2_ = DeviceBuffer<__half>(n);
        vdt2_.upload(vdt2.data(), n);
        cur_ = DeviceBuffer<__half>(n);
        next_ = DeviceBuffer<__half>(n);
        d_ = DeviceBuffer<__half>(n);

        inj_idx_ = DeviceBuffer<std::size_t>(pb.inj_idx.size());
        inj_idx_.upload(pb.inj_idx.data(), pb.inj_idx.size());
        inj_data_ = DeviceBuffer<float>(pb.inj_data.size());
        inj_data_.upload(pb.inj_data.data(), pb.inj_data.size());
        rec_idx_ = DeviceBuffer<std::size_t>(pb.rec_idx.size());
        rec_idx_.upload(pb.rec_idx.data(), pb.rec_idx.size());
        seis_ = DeviceBuffer<float>(static_cast<std::size_t>(nt_) * n_rec_);

        for (int k = 0; k <= R; ++k) {
            P_.cz[k] = static_cast<float>(COEF[k] / (g_.dz * g_.dz));
            P_.cx[k] = static_cast<float>(COEF[k] / (g_.dx * g_.dx));
        }
        P_.half_eta_dt = static_cast<float>(0.5 * pb.eta_max * pb.dt);
        P_.pitch = g_.pitch;
        P_.nx_pad = g_.nx_pad;
        P_.nx_glob = g_.nx_pad;
        P_.nz_pad = g_.nz_pad;
        P_.nb = g_.nb;
        src_scale_ = FIELD_SCALE / static_cast<float>(g_.dx * g_.dz);
        reset();
    }

    ~DeltaHalfPropagator() override {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }

    void reset() override {
        for (auto* b : {&cur_, &next_, &d_})
            CUDA_CHECK(cudaMemsetAsync(b->get(), 0, b->size() * sizeof(__half), stream_));
        if (seis_.size())
            CUDA_CHECK(cudaMemsetAsync(seis_.get(), 0, seis_.size() * sizeof(float), stream_));
    }

    void record(int it) override {
        if (n_rec_ == 0) return;
        sample_mixed<__half><<<(n_rec_ + 127) / 128, 128, 0, stream_>>>(
            cur_.get(), rec_idx_.get(), seis_.get() + static_cast<std::size_t>(it) * n_rec_,
            n_rec_, 1.0f / FIELD_SCALE);
    }

    void step(int it) override {
        const int nz_upd = g_.nz_pad - 2 * R, nx_upd = g_.nx_pad - 2 * R;
        dim3 block(32, 8);
        dim3 grid((nz_upd / 2 + 32) / 32, (nx_upd + 7) / 8);
        step_halfd<<<grid, block, 0, stream_>>>(cur_.get(), next_.get(), d_.get(), vdt2_.get(), P_);
        if (n_inj_ > 0)
            inject_halfd<<<(n_inj_ + 127) / 128, 128, 0, stream_>>>(
                next_.get(), d_.get(), vdt2_.get(), inj_idx_.get(), inj_data_.get(), n_inj_, it,
                src_scale_);
        std::swap(cur_, next_);
    }

    void synchronize() override {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    std::vector<float> seismogram() override {
        synchronize();
        std::vector<float> out(seis_.size());
        seis_.download(out.data(), out.size());
        return out;
    }

    std::vector<float> wavefield() override {
        synchronize();
        std::vector<__half> full(cur_.size());
        cur_.download(full.data(), full.size());
        std::vector<float> out(static_cast<std::size_t>(g_.nx) * g_.nz);
        for (int ix = 0; ix < g_.nx; ++ix)
            for (int iz = 0; iz < g_.nz; ++iz)
                out[static_cast<std::size_t>(ix) * g_.nz + iz] =
                    static_cast<float>(full[g_.idx(ix, iz)]) / FIELD_SCALE;
        return out;
    }

    std::string name() const override { return "halfd"; }

private:
    Grid g_;
    int nt_;
    StepParams<float> P_{};
    float src_scale_;
    cudaStream_t stream_{};
    DeviceBuffer<__half> vdt2_, cur_, next_, d_;
    DeviceBuffer<std::size_t> inj_idx_, rec_idx_;
    DeviceBuffer<float> inj_data_, seis_;
    int n_inj_, n_rec_;
};

}  // namespace

std::unique_ptr<Propagator> make_mixed_propagator(const Problem& p, Backend b) {
    if (b == Backend::CudaHalf) return std::make_unique<MixedPropagator<__half, __half>>(p, "half");
    if (b == Backend::CudaHalfD) return std::make_unique<DeltaHalfPropagator>(p);
    return std::make_unique<MixedPropagator<float, __half>>(p, "halfv");
}

}  // namespace wave

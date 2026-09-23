#include "cuda_propagator.cuh"

#include <utility>

namespace wave {

// Launch configurations. These were picked with `wavegpu bench` on an
// RTX 3050 Laptop (GA107, 16 SMs); see bench/ for the sweep.
constexpr int NAIVE_BZ = 32, NAIVE_BX = 8;
constexpr int SHARED_BZ = 32, SHARED_BX = 16;
constexpr int STREAM_BZ = 128, STREAM_NX = 32;

template <typename T>
CudaPropagator<T>::CudaPropagator(const Problem& pb, Backend kind)
    : g_(pb.grid), kind_(kind), nt_(pb.nt),
      n_inj_(static_cast<int>(pb.n_inj())), n_rec_(static_cast<int>(pb.n_rec())) {
    CUDA_CHECK(cudaStreamCreate(&stream_));

    const std::size_t n = g_.size();
    std::vector<T> vdt2(n);
    for (std::size_t i = 0; i < n; ++i)
        vdt2[i] = static_cast<T>(double(pb.vel_pad[i]) * pb.vel_pad[i] * pb.dt * pb.dt);
    vdt2_ = DeviceBuffer<T>(n);
    vdt2_.upload(vdt2.data(), n);
    cur_ = DeviceBuffer<T>(n);
    prev_ = DeviceBuffer<T>(n);

    inj_idx_ = DeviceBuffer<std::size_t>(pb.inj_idx.size());
    inj_idx_.upload(pb.inj_idx.data(), pb.inj_idx.size());
    inj_data_ = DeviceBuffer<float>(pb.inj_data.size());
    inj_data_.upload(pb.inj_data.data(), pb.inj_data.size());
    rec_idx_ = DeviceBuffer<std::size_t>(pb.rec_idx.size());
    rec_idx_.upload(pb.rec_idx.data(), pb.rec_idx.size());
    seis_ = DeviceBuffer<float>(static_cast<std::size_t>(nt_) * n_rec_);

    for (int k = 0; k <= R; ++k) {
        params_.cz[k] = static_cast<T>(COEF[k] / (g_.dz * g_.dz));
        params_.cx[k] = static_cast<T>(COEF[k] / (g_.dx * g_.dx));
    }
    params_.half_eta_dt = static_cast<T>(0.5 * pb.eta_max * pb.dt);
    params_.pitch = g_.pitch;
    params_.nx_pad = g_.nx_pad;
    params_.nz_pad = g_.nz_pad;
    params_.nb = g_.nb;
    inv_cell_ = static_cast<T>(1.0 / (g_.dx * g_.dz));

    reset();
}

template <typename T>
CudaPropagator<T>::~CudaPropagator() {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
}

template <typename T>
void CudaPropagator<T>::reset() {
    CUDA_CHECK(cudaMemsetAsync(cur_.get(), 0, cur_.size() * sizeof(T), stream_));
    CUDA_CHECK(cudaMemsetAsync(prev_.get(), 0, prev_.size() * sizeof(T), stream_));
    if (seis_.size())
        CUDA_CHECK(cudaMemsetAsync(seis_.get(), 0, seis_.size() * sizeof(float), stream_));
}

template <typename T>
void CudaPropagator<T>::record(int it) {
    if (n_rec_ == 0) return;
    sample<<<(n_rec_ + 127) / 128, 128, 0, stream_>>>(
        cur_.get(), rec_idx_.get(), seis_.get() + static_cast<std::size_t>(it) * n_rec_, n_rec_);
}

template <typename T>
void CudaPropagator<T>::launch_update() {
    const int nz_upd = g_.nz_pad - 2 * R;
    const int nx_upd = g_.nx_pad - 2 * R;
    const T* p = cur_.get();
    T* q = prev_.get();
    const T* v = vdt2_.get();

    switch (kind_) {
        case Backend::CudaNaive: {
            dim3 block(NAIVE_BZ, NAIVE_BX);
            dim3 grid((nz_upd + NAIVE_BZ - 1) / NAIVE_BZ, (nx_upd + NAIVE_BX - 1) / NAIVE_BX);
            step_naive<T><<<grid, block, 0, stream_>>>(p, q, v, params_);
            break;
        }
        case Backend::CudaShared: {
            dim3 block(SHARED_BZ, SHARED_BX);
            dim3 grid((nz_upd + SHARED_BZ - 1) / SHARED_BZ,
                      (nx_upd + SHARED_BX - 1) / SHARED_BX);
            step_shared<T, SHARED_BZ, SHARED_BX><<<grid, block, 0, stream_>>>(p, q, v, params_);
            break;
        }
        case Backend::CudaStream: {
            dim3 grid((nz_upd + STREAM_BZ - 1) / STREAM_BZ,
                      (nx_upd + STREAM_NX - 1) / STREAM_NX);
            step_stream<T, STREAM_BZ, STREAM_NX><<<grid, STREAM_BZ, 0, stream_>>>(p, q, v,
                                                                                 params_);
            break;
        }
        default:
            throw std::logic_error("not a CUDA backend");
    }
}

template <typename T>
void CudaPropagator<T>::step(int it) {
    launch_update();
    if (n_inj_ > 0)
        inject<T><<<(n_inj_ + 127) / 128, 128, 0, stream_>>>(
            prev_.get(), vdt2_.get(), inj_idx_.get(), inj_data_.get(), n_inj_, it, inv_cell_);
    std::swap(cur_, prev_);
}

template <typename T>
void CudaPropagator<T>::synchronize() {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

template <typename T>
std::vector<float> CudaPropagator<T>::seismogram() {
    synchronize();
    std::vector<float> out(seis_.size());
    seis_.download(out.data(), out.size());
    return out;
}

template <typename T>
std::vector<float> CudaPropagator<T>::wavefield() {
    synchronize();
    std::vector<T> full(cur_.size());
    cur_.download(full.data(), full.size());
    std::vector<float> out(static_cast<std::size_t>(g_.nx) * g_.nz);
    for (int ix = 0; ix < g_.nx; ++ix)
        for (int iz = 0; iz < g_.nz; ++iz)
            out[static_cast<std::size_t>(ix) * g_.nz + iz] = static_cast<float>(full[g_.idx(ix, iz)]);
    return out;
}

template <typename T>
void CudaPropagator<T>::set_injection_data(const std::vector<float>& data) {
    if (data.size() != inj_data_.size()) throw std::invalid_argument("injection size mismatch");
    synchronize();
    inj_data_.upload(data.data(), data.size());
}

template <typename T>
std::string CudaPropagator<T>::name() const {
    return to_string(kind_) + (sizeof(T) == 4 ? "-fp32" : "-fp64");
}

template class CudaPropagator<float>;
template class CudaPropagator<double>;

std::unique_ptr<Propagator> make_cuda_propagator(const Problem& p, Backend b, bool use_double) {
    if (use_double) return std::make_unique<CudaPropagator<double>>(p, b);
    return std::make_unique<CudaPropagator<float>>(p, b);
}

}  // namespace wave

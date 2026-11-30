#include "cuda_propagator.cuh"

#include <utility>

namespace wave {

// Launch configurations. These were picked with `wavegpu bench` on an
// RTX 3050 Laptop (GA107, 16 SMs); see bench/ for the sweep.
constexpr int NAIVE_BZ = 32, NAIVE_BX = 8;
constexpr int SHARED_BZ = 32, SHARED_BX = 16;
constexpr int STREAM_BZ = 128, STREAM_NX = 32;
// Fused tiles: shared memory is (BX+4R)(BZ+4R) + (BX+2R)(BZ+2R) elements.
// Small tiles won the sweep (bench/fused_tiles.csv): the kernel is limited by
// latency/occupancy, not by the extra halo traffic.
template <typename T> struct FusedTile;
template <> struct FusedTile<float> { static constexpr int BZ = 32, BX = 32; };
template <> struct FusedTile<double> { static constexpr int BZ = 32, BX = 16; };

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

    if (kind_ == Backend::CudaFused) {
        aux1_ = DeviceBuffer<T>(n);
        aux2_ = DeviceBuffer<T>(n);
        inj_host_ = pb.inj_data;
        if (n_inj_ == 1) inj_idx_host0_ = pb.inj_idx[0];
        if (n_inj_ == 1)
            src_scale_ = static_cast<T>(double(vdt2[pb.inj_idx[0]]) / (g_.dx * g_.dz));
    }

    for (int k = 0; k <= R; ++k) {
        params_.cz[k] = static_cast<T>(COEF[k] / (g_.dz * g_.dz));
        params_.cx[k] = static_cast<T>(COEF[k] / (g_.dx * g_.dx));
    }
    params_.half_eta_dt = static_cast<T>(0.5 * pb.eta_max * pb.dt);
    params_.pitch = g_.pitch;
    params_.nx_pad = g_.nx_pad;
    params_.x0 = g_.x0;
    params_.nx_glob = g_.nx_glob;
    params_.nz_pad = g_.nz_pad;
    params_.nb = g_.nb;
    inv_cell_ = static_cast<T>(1.0 / (g_.dx * g_.dz));

    if (pb.cpml()) {
        if (kind_ == Backend::CudaFused)
            throw std::invalid_argument("--boundary cpml is not supported by the fused backend");
        cpml_ = true;
        auto up = [](DeviceBuffer<float>& d, const std::vector<float>& h) {
            d = DeviceBuffer<float>(h.size());
            d.upload(h.data(), h.size());
        };
        up(pml_ax_, pb.pml_ax);
        up(pml_bx_, pb.pml_bx);
        up(pml_az_, pb.pml_az);
        up(pml_bz_, pb.pml_bz);
        for (auto* b : {&psix_, &psiz_, &zetx_, &zetz_}) *b = DeviceBuffer<T>(n);
        for (int k = 0; k <= R; ++k) {
            pml_x_.c[k] = params_.cx[k];
            pml_z_.c[k] = params_.cz[k];
            pml_x_.d1[k] = static_cast<T>(D1[k] / g_.dx);
            pml_z_.d1[k] = static_cast<T>(D1[k] / g_.dz);
        }
        for (auto* q : {&pml_x_, &pml_z_}) {
            q->pitch = g_.pitch;
            q->nx_pad = g_.nx_pad;
            q->nz_pad = g_.nz_pad;
            q->w = g_.nb + R;
        }
    }

    reset();
}

template <typename T>
CudaPropagator<T>::~CudaPropagator() {
    cudaStreamSynchronize(stream_);
    for (auto& g : graphs_)
        if (g) cudaGraphExecDestroy(g);
    cudaStreamDestroy(stream_);
}

template <typename T>
void CudaPropagator<T>::reset() {
    CUDA_CHECK(cudaMemsetAsync(cur_.get(), 0, cur_.size() * sizeof(T), stream_));
    CUDA_CHECK(cudaMemsetAsync(prev_.get(), 0, prev_.size() * sizeof(T), stream_));
    if (aux1_.size()) {
        CUDA_CHECK(cudaMemsetAsync(aux1_.get(), 0, aux1_.size() * sizeof(T), stream_));
        CUDA_CHECK(cudaMemsetAsync(aux2_.get(), 0, aux2_.size() * sizeof(T), stream_));
    }
    for (auto* b : {&psix_, &psiz_, &zetx_, &zetz_})
        if (b->size()) CUDA_CHECK(cudaMemsetAsync(b->get(), 0, b->size() * sizeof(T), stream_));
    pending_ = false;
    if (seis_.size())
        CUDA_CHECK(cudaMemsetAsync(seis_.get(), 0, seis_.size() * sizeof(float), stream_));
}

template <typename T>
void CudaPropagator<T>::record(int it) {
    if (n_rec_ == 0) return;
    sample<<<(n_rec_ + 127) / 128, 128, 0, stream_>>>(
        current(), rec_idx_.get(), seis_.get() + static_cast<std::size_t>(it) * n_rec_, n_rec_);
}

template <typename T>
void CudaPropagator<T>::launch_update() {
    const int nz_upd = g_.nz_pad - 2 * R;
    const int nx_upd = g_.nx_pad - 2 * R;
    const T* p = cur_.get();
    T* q = prev_.get();
    const T* v = vdt2_.get();

    switch (kind_) {
        case Backend::CudaNaive:
        case Backend::CudaFused: {  // fused falls back to naive for single steps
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
    if (cpml_) launch_pml();
}

template <typename T>
void CudaPropagator<T>::launch_pml() {
    const T* p = cur_.get();
    T* q = prev_.get();
    const int band = 2 * (g_.nb + R);
    const dim3 block(32, 8);
    // psi before the correction: the correction reads its derivative
    const dim3 gx((g_.nz_pad - 2 * R + 31) / 32, (band + 7) / 8);
    const dim3 gz((band + 31) / 32, (g_.nx_pad - 2 * R + 7) / 8);
    pml_psi<T, 0><<<gx, block, 0, stream_>>>(p, psix_.get(), pml_ax_.get(), pml_bx_.get(), pml_x_);
    pml_psi<T, 1><<<gz, block, 0, stream_>>>(p, psiz_.get(), pml_az_.get(), pml_bz_.get(), pml_z_);
    pml_corr<T, 0><<<gx, block, 0, stream_>>>(p, q, vdt2_.get(), psix_.get(), zetx_.get(),
                                              pml_ax_.get(), pml_bx_.get(), pml_x_);
    pml_corr<T, 1><<<gz, block, 0, stream_>>>(p, q, vdt2_.get(), psiz_.get(), zetz_.get(),
                                              pml_az_.get(), pml_bz_.get(), pml_z_);
}

template <typename T>
void CudaPropagator<T>::launch_fused(int it) {
    constexpr int BZ = FusedTile<T>::BZ, BX = FusedTile<T>::BX;
    const int nz_upd = g_.nz_pad - 2 * R;
    const int nx_upd = g_.nx_pad - 2 * R;
    FusedSource<T> src;
    if (n_inj_ == 1) {
        src.idx = static_cast<long long>(inj_idx_host0_);
        src.amp0 = src_scale_ * static_cast<T>(inj_host_[it]);
        src.amp1 = src_scale_ * static_cast<T>(inj_host_[it + 1]);
    }
    dim3 grid((nz_upd + BZ - 1) / BZ, (nx_upd + BX - 1) / BX);
    step_fused2<T, BZ, BX><<<grid, dim3(32, 8), 0, stream_>>>(
        prev_.get(), cur_.get(), vdt2_.get(), aux1_.get(), aux2_.get(), params_, src);
}

template <typename T>
void CudaPropagator<T>::step(int it) {
    if (kind_ == Backend::CudaFused) {
        if (pending_) {  // p^{it+1} was computed by the previous launch
            std::swap(prev_, aux1_);
            std::swap(cur_, aux2_);
            pending_ = false;
            return;
        }
        if (it + 1 < nt_ && n_inj_ <= 1) {
            launch_fused(it);
            pending_ = true;
            return;
        }
    }
    launch_update();
    if (n_inj_ > 0)
        inject<T><<<(n_inj_ + 127) / 128, 128, 0, stream_>>>(
            prev_.get(), vdt2_.get(), inj_idx_.get(), inj_data_.get(), n_inj_, it, inv_cell_);
    std::swap(cur_, prev_);
}

template <typename T>
cudaGraphExec_t CudaPropagator<T>::capture_graph() {
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < GRAPH_STEPS; ++k) {
        if (n_rec_ > 0)
            sample_at<T><<<(n_rec_ + 127) / 128, 128, 0, stream_>>>(
                cur_.get(), rec_idx_.get(), seis_.get(), n_rec_, d_it_.get());
        launch_update();
        if (n_inj_ > 0)
            inject_at<T><<<(n_inj_ + 127) / 128, 128, 0, stream_>>>(
                prev_.get(), vdt2_.get(), inj_idx_.get(), inj_data_.get(), n_inj_, d_it_.get(),
                inv_cell_);
        bump<<<1, 1, 0, stream_>>>(d_it_.get());
        std::swap(cur_, prev_);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return exec;
}

template <typename T>
void CudaPropagator<T>::advance(int it0, int n) {
    // The fused kernel keeps host-side state between steps; leave it alone.
    if (!use_graphs_ || kind_ == Backend::CudaFused || n < GRAPH_STEPS) {
        Propagator::advance(it0, n);
        return;
    }
    if (!d_it_.size()) d_it_ = DeviceBuffer<int>(1);

    // Kernel arguments are baked into the graph, so pick the one that was
    // captured with the current buffer arrangement (or capture it now).
    const int slot = (graph_key_[0] == nullptr || graph_key_[0] == cur_.get()) ? 0 : 1;
    if (!graphs_[slot]) {
        graph_key_[slot] = cur_.get();
        graphs_[slot] = capture_graph();
    }

    int it = it0;
    const int host_it = it0;
    CUDA_CHECK(cudaMemcpyAsync(d_it_.get(), &host_it, sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
    for (; it + GRAPH_STEPS <= it0 + n; it += GRAPH_STEPS)
        CUDA_CHECK(cudaGraphLaunch(graphs_[slot], stream_));
    for (; it < it0 + n; ++it) {
        record(it);
        step(it);
    }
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
    CUDA_CHECK(cudaMemcpy(full.data(), current(), full.size() * sizeof(T), cudaMemcpyDeviceToHost));
    std::vector<float> out(static_cast<std::size_t>(g_.nx) * g_.nz);
    for (int ix = 0; ix < g_.nx; ++ix)
        for (int iz = 0; iz < g_.nz; ++iz)
            out[static_cast<std::size_t>(ix) * g_.nz + iz] = static_cast<float>(full[g_.idx(ix, iz)]);
    return out;
}

template <typename T>
void CudaPropagator<T>::get_columns(int ix0, int n, void* out) {
    const std::size_t off = std::size_t(ix0) * g_.pitch, len = std::size_t(n) * g_.pitch * sizeof(T);
    CUDA_CHECK(cudaMemcpyAsync(out, current() + off, len, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

template <typename T>
void CudaPropagator<T>::set_columns(int ix0, int n, const void* in) {
    if (pending_) throw std::logic_error("set_columns during a fused step");
    const std::size_t off = std::size_t(ix0) * g_.pitch, len = std::size_t(n) * g_.pitch * sizeof(T);
    CUDA_CHECK(cudaMemcpyAsync(cur_.get() + off, in, len, cudaMemcpyHostToDevice, stream_));
}

template <typename T>
void CudaPropagator<T>::set_injection_data(const std::vector<float>& data) {
    if (data.size() != inj_data_.size()) throw std::invalid_argument("injection size mismatch");
    synchronize();
    inj_data_.upload(data.data(), data.size());
    if (!inj_host_.empty()) inj_host_ = data;
}

template <typename T>
std::string CudaPropagator<T>::name() const {
    return to_string(kind_) + (sizeof(T) == 4 ? "-fp32" : "-fp64");
}

template class CudaPropagator<float>;
template class CudaPropagator<double>;

std::unique_ptr<Propagator> make_mixed_propagator(const Problem& p, Backend b);

std::unique_ptr<Propagator> make_cuda_propagator(const Problem& p, Backend b, bool use_double) {
    if (b == Backend::CudaHalf || b == Backend::CudaHalfV || b == Backend::CudaHalfD) {
        if (p.cpml()) throw std::invalid_argument("--boundary cpml needs an fp32/fp64 backend");
        if (use_double) throw std::invalid_argument("--double makes no sense with fp16 storage");
        return make_mixed_propagator(p, b);
    }
    if (use_double) return std::make_unique<CudaPropagator<double>>(p, b);
    return std::make_unique<CudaPropagator<float>>(p, b);
}

}  // namespace wave

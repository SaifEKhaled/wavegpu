#pragma once

#include <string>
#include <vector>

#include "cuda_util.cuh"
#include "kernels.cuh"
#include "pml.cuh"
#include "wave/propagator.hpp"

namespace wave {

template <typename T>
class CudaPropagator final : public Propagator {
public:
    CudaPropagator(const Problem& pb, Backend kind);

    void reset() override;
    void record(int it) override;
    void step(int it) override;
    void synchronize() override;
    void advance(int it0, int n) override;
    void set_use_graphs(bool on) override { use_graphs_ = on; }
    std::vector<float> seismogram() override;
    std::vector<float> wavefield() override;
    std::string name() const override;
    std::size_t value_size() const override { return sizeof(T); }
    void get_columns(int ix0, int n, void* out) override;
    void set_columns(int ix0, int n, const void* in) override;

    // Raw access for RTM.
    const Grid& grid() const { return g_; }
    const T* d_current() const { return pending_ ? aux1_.get() : cur_.get(); }
    cudaStream_t stream() const { return stream_; }

    // Replace the injection traces (same points, same nt).
    void set_injection_data(const std::vector<float>& data);

    ~CudaPropagator() override;

private:
    void launch_update();
    void launch_pml();
    void launch_fused(int it);
    cudaGraphExec_t capture_graph();
    const T* current() const { return d_current(); }

    Grid g_;
    Backend kind_;
    int nt_;
    StepParams<T> params_{};
    T inv_cell_;
    cudaStream_t stream_{};

    DeviceBuffer<T> vdt2_, cur_, prev_;
    // Fused backend only: p^{n+1}, p^{n+2} land here, then get rotated in.
    DeviceBuffer<T> aux1_, aux2_;
    bool pending_ = false;  // aux1_ holds p^{it} for the current it
    std::vector<float> inj_host_;
    T src_scale_ = 0;
    std::size_t inj_idx_host0_ = 0;       // v^2 dt^2 / (dx dz) at the single source
    DeviceBuffer<std::size_t> inj_idx_, rec_idx_;
    DeviceBuffer<float> inj_data_, seis_;
    int n_inj_, n_rec_;

    bool cpml_ = false;
    PmlParams<T> pml_x_{}, pml_z_{};
    DeviceBuffer<float> pml_ax_, pml_bx_, pml_az_, pml_bz_;
    DeviceBuffer<T> psix_, psiz_, zetx_, zetz_;

    // CUDA Graphs: GRAPH_STEPS steps per launch. The step count is even, so the
    // cur/prev buffers end where they started; one graph per buffer parity.
    static constexpr int GRAPH_STEPS = 32;
    bool use_graphs_ = false;
    DeviceBuffer<int> d_it_;
    cudaGraphExec_t graphs_[2] = {nullptr, nullptr};
    const T* graph_key_[2] = {nullptr, nullptr};
};

}  // namespace wave

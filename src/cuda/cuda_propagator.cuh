#pragma once

#include <string>
#include <vector>

#include "cuda_util.cuh"
#include "kernels.cuh"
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
    std::vector<float> seismogram() override;
    std::vector<float> wavefield() override;
    std::string name() const override;

    // Raw access for RTM.
    const Grid& grid() const { return g_; }
    const T* d_current() const { return cur_.get(); }
    cudaStream_t stream() const { return stream_; }

    // Replace the injection traces (same points, same nt).
    void set_injection_data(const std::vector<float>& data);

    ~CudaPropagator() override;

private:
    void launch_update();

    Grid g_;
    Backend kind_;
    int nt_;
    StepParams<T> params_{};
    T inv_cell_;
    cudaStream_t stream_{};

    DeviceBuffer<T> vdt2_, cur_, prev_;
    DeviceBuffer<std::size_t> inj_idx_, rec_idx_;
    DeviceBuffer<float> inj_data_, seis_;
    int n_inj_, n_rec_;
};

}  // namespace wave

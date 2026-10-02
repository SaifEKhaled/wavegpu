#include "wave/propagator.hpp"

#include <stdexcept>

namespace wave {

Backend parse_backend(const std::string& s) {
    if (s == "cpu") return Backend::Cpu;
    if (s == "naive") return Backend::CudaNaive;
    if (s == "shared") return Backend::CudaShared;
    if (s == "stream") return Backend::CudaStream;
    if (s == "fused") return Backend::CudaFused;
    throw std::invalid_argument("unknown backend '" + s + "' (cpu|naive|shared|stream|fused)");
}

std::string to_string(Backend b) {
    switch (b) {
        case Backend::Cpu: return "cpu";
        case Backend::CudaNaive: return "naive";
        case Backend::CudaShared: return "shared";
        case Backend::CudaStream: return "stream";
        case Backend::CudaFused: return "fused";
    }
    return "?";
}

std::unique_ptr<Propagator> make_propagator(const Problem& p, Backend b, bool use_double) {
    if (b == Backend::Cpu) return make_cpu_propagator(p, use_double);
#ifdef WAVE_WITH_CUDA
    return make_cuda_propagator(p, b, use_double);
#else
    throw std::runtime_error("built without CUDA; only the cpu backend is available");
#endif
}

std::vector<float> run_forward(Propagator& prop, int nt) {
    prop.reset();
    for (int it = 0; it < nt; ++it) {
        prop.record(it);
        prop.step(it);
    }
    prop.synchronize();
    return prop.seismogram();
}

}  // namespace wave

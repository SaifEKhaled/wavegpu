#include "wave/propagator.hpp"

#include <stdexcept>

namespace wave {

Backend parse_backend(const std::string& s) {
    if (s == "cpu") return Backend::Cpu;
    if (s == "naive") return Backend::CudaNaive;
    if (s == "shared") return Backend::CudaShared;
    if (s == "stream") return Backend::CudaStream;
    if (s == "fused") return Backend::CudaFused;
    if (s == "halfv") return Backend::CudaHalfV;
    if (s == "half") return Backend::CudaHalf;
    if (s == "halfd") return Backend::CudaHalfD;
    throw std::invalid_argument("unknown backend '" + s +
                                "' (cpu|naive|shared|stream|fused|halfv|half|halfd)");
}

std::string to_string(Backend b) {
    switch (b) {
        case Backend::Cpu: return "cpu";
        case Backend::CudaNaive: return "naive";
        case Backend::CudaShared: return "shared";
        case Backend::CudaStream: return "stream";
        case Backend::CudaFused: return "fused";
        case Backend::CudaHalfV: return "halfv";
        case Backend::CudaHalf: return "half";
        case Backend::CudaHalfD: return "halfd";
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
    prop.advance(0, nt);
    prop.synchronize();
    return prop.seismogram();
}

}  // namespace wave

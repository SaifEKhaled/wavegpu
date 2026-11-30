#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "wave/problem.hpp"

namespace wave {

enum class Backend {
    Cpu,
    CudaNaive,
    CudaShared,
    CudaStream,
    CudaFused,
    CudaHalfV,  // fp16 velocity, fp32 fields
    CudaHalf,   // fp16 velocity and fields, fp32 arithmetic
    CudaHalfD,  // fp16 p and p^n - p^{n-1}
};

Backend parse_backend(const std::string& s);
std::string to_string(Backend b);

// A time-stepping engine for one Problem. The time loop lives outside so
// callers can interleave snapshots, imaging, etc.
//
// One call to step(it) advances p^it -> p^{it+1}:
//   (1 + eta dt/2) p^{n+1} = 2 p^n - (1 - eta dt/2) p^{n-1} + v^2 dt^2 (L p^n + s^n)
// where s^n is the injected source at time it*dt.
class Propagator {
public:
    virtual ~Propagator() = default;

    virtual void reset() = 0;               // zero all wavefields
    virtual void record(int it) = 0;        // sample p^it at the receivers
    virtual void step(int it) = 0;          // update + inject
    virtual void synchronize() {}

    // record + step for it0 .. it0+n-1. Backends may batch this (CUDA Graphs).
    virtual void advance(int it0, int n) {
        for (int it = it0; it < it0 + n; ++it) {
            record(it);
            step(it);
        }
    }
    virtual void set_use_graphs(bool) {}

    // Raw copy of padded columns [ix0, ix0 + n) of p^n, for MPI halos and gathers.
    virtual std::size_t value_size() const { return 0; }
    virtual void get_columns(int, int, void*) { throw std::logic_error("no column access"); }
    virtual void set_columns(int, int, const void*) { throw std::logic_error("no column access"); }

    virtual std::vector<float> seismogram() = 0;  // nt x n_rec, time-major
    virtual std::vector<float> wavefield() = 0;   // current p^n, physical grid only

    virtual std::string name() const = 0;
};

std::unique_ptr<Propagator> make_cpu_propagator(const Problem& p, bool use_double);

#ifdef WAVE_WITH_CUDA
std::unique_ptr<Propagator> make_cuda_propagator(const Problem& p, Backend b, bool use_double);
#endif

std::unique_ptr<Propagator> make_propagator(const Problem& p, Backend b, bool use_double);

// Run the full time loop and return the seismogram.
std::vector<float> run_forward(Propagator& prop, int nt);

}  // namespace wave

#pragma once

#include <cstddef>
#include <memory>

#include "wave/propagator.hpp"

namespace wave {

struct Comm {
    int rank = 0, size = 1;
    bool root() const { return rank == 0; }
};

void parallel_init(int* argc, char*** argv);
void parallel_finalize();
[[noreturn]] void parallel_abort();
Comm world();
bool built_with_mpi();
double max_over_ranks(double x);
void barrier();
int node_local_rank();
// Element-wise sum over ranks into rank 0's buffer.
void sum_to_root(float* data, std::size_t n);

// Several ranks: x-slab per rank; seismogram()/wavefield() are gathered on rank 0.
std::unique_ptr<Propagator> make_parallel_propagator(const Problem& p, Backend b, bool use_double);

double halo_seconds(const Propagator& p);

}  // namespace wave

#include "wave/parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef WAVE_WITH_MPI
#include <mpi.h>
#endif
#ifdef WAVE_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

namespace wave {

#ifndef WAVE_WITH_MPI

void parallel_init(int*, char***) {}
void parallel_finalize() {}
void parallel_abort() { std::exit(1); }
Comm world() { return {}; }
bool built_with_mpi() { return false; }
double max_over_ranks(double x) { return x; }
void barrier() {}
int node_local_rank() { return 0; }
void sum_to_root(float*, std::size_t) {}
std::unique_ptr<Propagator> make_parallel_propagator(const Problem& p, Backend b, bool d) {
    return make_propagator(p, b, d);
}
double halo_seconds(const Propagator&) { return 0.0; }

#else

namespace {
bool active = false;  // MPI_Init costs ~1 s, so only call it under a launcher
}

void parallel_init(int* argc, char*** argv) {
    for (const char* v : {"OMPI_COMM_WORLD_SIZE", "PMIX_RANK", "PMI_RANK", "PMI_SIZE"})
        if (std::getenv(v)) active = true;
    if (active) MPI_Init(argc, argv);
}
void parallel_finalize() {
    if (active) MPI_Finalize();
}
void parallel_abort() {
    if (active) MPI_Abort(MPI_COMM_WORLD, 1);
    std::exit(1);
}
bool built_with_mpi() { return true; }
void barrier() {
    if (active) MPI_Barrier(MPI_COMM_WORLD);
}

Comm world() {
    Comm c;
    if (!active) return c;
    MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &c.size);
    return c;
}

double max_over_ranks(double x) {
    if (!active) return x;
    double m;
    MPI_Allreduce(&x, &m, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return m;
}

int node_local_rank() {
    if (!active) return 0;
    MPI_Comm node;
    int local = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local);
    MPI_Comm_free(&node);
    return local;
}

void sum_to_root(float* data, std::size_t n) {
    if (!active) return;
    const bool root = world().root();
    // MPI counts are int: reduce in chunks
    constexpr std::size_t chunk = std::size_t(1) << 30;
    for (std::size_t i = 0; i < n; i += chunk) {
        const int m = static_cast<int>(std::min(chunk, n - i));
        MPI_Reduce(root ? MPI_IN_PLACE : data + i, root ? data + i : nullptr, m, MPI_FLOAT,
                   MPI_SUM, 0, MPI_COMM_WORLD);
    }
}

namespace {

// The slab a rank owns: padded columns [a, b) of the global grid.
struct Slab {
    int a, b;
};

Slab slab_of(const Grid& g, int rank, int size) {
    const long n = g.nx_pad - 2 * R;
    return {static_cast<int>(R + n * rank / size), static_cast<int>(R + n * (rank + 1) / size)};
}

struct Local {
    Problem pb;
    std::vector<int> rec_ids;  // global receiver number of each local receiver
};

Local localize(const Problem& g, Slab s) {
    Local L;
    Problem& p = L.pb;
    p.grid = g.grid.slab(s.a, s.b);
    p.dt = g.dt;
    p.nt = g.nt;
    p.eta_max = g.eta_max;
    const std::size_t pitch = g.grid.pitch, first = std::size_t(s.a - R) * pitch;
    const std::size_t count = std::size_t(p.grid.nx_pad) * pitch;
    p.vel_pad.assign(g.vel_pad.begin() + first, g.vel_pad.begin() + first + count);
    if (g.cpml()) {
        p.pml_ax.assign(g.pml_ax.begin() + (s.a - R), g.pml_ax.begin() + (s.b + R));
        p.pml_bx.assign(g.pml_bx.begin() + (s.a - R), g.pml_bx.begin() + (s.b + R));
        p.pml_az = g.pml_az;
        p.pml_bz = g.pml_bz;
    }
    auto owned = [&](std::size_t i) {
        const int gx = static_cast<int>(i / pitch);
        return gx >= s.a && gx < s.b;
    };

    const std::size_t ni = g.n_inj();
    std::vector<std::size_t> keep;
    for (std::size_t j = 0; j < ni; ++j)
        if (owned(g.inj_idx[j])) keep.push_back(j);
    for (std::size_t j : keep) p.inj_idx.push_back(g.inj_idx[j] - first);
    p.inj_data.resize(std::size_t(g.nt) * keep.size());
    for (int it = 0; it < g.nt; ++it)
        for (std::size_t k = 0; k < keep.size(); ++k)
            p.inj_data[it * keep.size() + k] = g.inj_data[it * ni + keep[k]];

    for (std::size_t r = 0; r < g.n_rec(); ++r)
        if (owned(g.rec_idx[r])) {
            p.rec_idx.push_back(g.rec_idx[r] - first);
            L.rec_ids.push_back(static_cast<int>(r));
        }
    return L;
}

class MpiPropagator final : public Propagator {
public:
    MpiPropagator(const Problem& g, Backend b, bool dbl, Comm c)
        : c_(c), s_(slab_of(g.grid, c.rank, c.size)), g_(g.grid), nt_(g.nt),
          n_rec_(static_cast<int>(g.n_rec())) {
        if (b != Backend::Cpu && b != Backend::CudaNaive && b != Backend::CudaShared &&
            b != Backend::CudaStream)
            throw std::invalid_argument("MPI runs support cpu, naive, shared and stream");
        const int min_w = g.cpml() ? g.grid.nb + 3 * R : R;
        if (s_.b - s_.a < min_w)
            throw std::invalid_argument("too many ranks: each needs at least " +
                                        std::to_string(min_w) + " columns");
#ifdef WAVE_WITH_CUDA
        if (b != Backend::Cpu) {
            int ndev = 1;
            cudaGetDeviceCount(&ndev);
            cudaSetDevice(node_local_rank() % ndev);
        }
#endif
        Local L = localize(g, s_);
        rec_ids_ = std::move(L.rec_ids);
        inner_ = make_propagator(L.pb, b, dbl);
        vs_ = inner_->value_size();
        halo_bytes_ = std::size_t(R) * g_.pitch * vs_;
        send_.resize(halo_bytes_);
        recv_.resize(halo_bytes_);
    }

    void reset() override { inner_->reset(); }
    void record(int it) override { inner_->record(it); }
    void synchronize() override { inner_->synchronize(); }

    void step(int it) override {
        inner_->step(it);
        exchange();
    }

    double halo_time() const { return halo_s_; }

    std::vector<float> seismogram() override {
        const std::vector<float> mine = inner_->seismogram();
        const int nloc = static_cast<int>(rec_ids_.size());
        std::vector<int> counts(c_.size), ids_all;
        MPI_Gather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<int> displs(c_.size, 0), fcounts(c_.size), fdispls(c_.size, 0);
        for (int r = 0; r < c_.size; ++r) {
            fcounts[r] = counts[r] * nt_;
            if (r) {
                displs[r] = displs[r - 1] + counts[r - 1];
                fdispls[r] = fdispls[r - 1] + fcounts[r - 1];
            }
        }
        if (c_.root()) ids_all.resize(n_rec_);
        MPI_Gatherv(rec_ids_.data(), nloc, MPI_INT, ids_all.data(), counts.data(),
                    displs.data(), MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<float> all(c_.root() ? std::size_t(n_rec_) * nt_ : 0);
        MPI_Gatherv(mine.data(), nloc * nt_, MPI_FLOAT, all.data(), fcounts.data(),
                    fdispls.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
        if (!c_.root()) return {};

        std::vector<float> out(std::size_t(nt_) * n_rec_);
        for (int r = 0; r < c_.size; ++r)
            for (int k = 0; k < counts[r]; ++k) {
                const float* src = all.data() + fdispls[r];
                const int id = ids_all[displs[r] + k];
                for (int it = 0; it < nt_; ++it)
                    out[std::size_t(it) * n_rec_ + id] = src[std::size_t(it) * counts[r] + k];
            }
        return out;
    }

    std::vector<float> wavefield() override {
        const int off = g_.nb + R;
        const int pa = std::max(s_.a, off), pb = std::min(s_.b, off + g_.nx);
        const int ncols = std::max(0, pb - pa);
        std::vector<float> mine(std::size_t(ncols) * g_.nz);
        if (ncols) {
            std::vector<char> raw(std::size_t(ncols) * g_.pitch * vs_);
            inner_->get_columns(pa - s_.a + R, ncols, raw.data());
            for (int x = 0; x < ncols; ++x)
                for (int z = 0; z < g_.nz; ++z) {
                    const std::size_t i = std::size_t(x) * g_.pitch + z + off;
                    mine[std::size_t(x) * g_.nz + z] =
                        vs_ == 4 ? reinterpret_cast<const float*>(raw.data())[i]
                                 : static_cast<float>(reinterpret_cast<const double*>(raw.data())[i]);
                }
        }
        const int n = static_cast<int>(mine.size());
        std::vector<int> counts(c_.size), displs(c_.size, 0);
        MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        for (int r = 1; r < c_.size; ++r) displs[r] = displs[r - 1] + counts[r - 1];
        std::vector<float> out(c_.root() ? std::size_t(g_.nx) * g_.nz : 0);
        // slabs are in rank order, so concatenating them gives the physical grid
        MPI_Gatherv(mine.data(), n, MPI_FLOAT, out.data(), counts.data(), displs.data(),
                    MPI_FLOAT, 0, MPI_COMM_WORLD);
        return out;
    }

    std::string name() const override {
        return inner_->name() + " x" + std::to_string(c_.size) + " ranks";
    }

private:
    void exchange() {
        const auto t0 = std::chrono::steady_clock::now();
        const int left = c_.rank > 0 ? c_.rank - 1 : MPI_PROC_NULL;
        const int right = c_.rank < c_.size - 1 ? c_.rank + 1 : MPI_PROC_NULL;
        const int w = s_.b - s_.a;
        const int nbytes = static_cast<int>(halo_bytes_);

        inner_->get_columns(R, R, send_.data());
        MPI_Sendrecv(send_.data(), nbytes, MPI_BYTE, left, 0, recv_.data(), nbytes, MPI_BYTE,
                     right, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (right != MPI_PROC_NULL) inner_->set_columns(w + R, R, recv_.data());

        inner_->get_columns(w, R, send_.data());
        MPI_Sendrecv(send_.data(), nbytes, MPI_BYTE, right, 1, recv_.data(), nbytes, MPI_BYTE,
                     left, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (left != MPI_PROC_NULL) inner_->set_columns(0, R, recv_.data());

        halo_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    Comm c_;
    Slab s_;
    Grid g_;
    int nt_, n_rec_;
    std::vector<int> rec_ids_;
    std::unique_ptr<Propagator> inner_;
    std::size_t vs_ = 0, halo_bytes_ = 0;
    std::vector<char> send_, recv_;
    double halo_s_ = 0;
};

}  // namespace

std::unique_ptr<Propagator> make_parallel_propagator(const Problem& p, Backend b, bool d) {
    const Comm c = world();
    if (c.size == 1) return make_propagator(p, b, d);
    return std::make_unique<MpiPropagator>(p, b, d, c);
}

double halo_seconds(const Propagator& p) {
    auto* m = dynamic_cast<const MpiPropagator*>(&p);
    return m ? m->halo_time() : 0.0;
}

#endif

}  // namespace wave

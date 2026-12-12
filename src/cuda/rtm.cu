// Reverse-time migration with a zero-lag cross-correlation imaging condition.
//
// Per shot:
//   1. "observed" data d_obs: forward model on the true velocity
//   2. forward model on the smooth migration velocity -> d_dir, and save the
//      source wavefield S every k steps (to pinned host memory)
//   3. residual d = d_obs - d_dir (removes the direct wave, keeps reflections)
//   4. back-propagate d from the receivers on the smooth model -> R, and
//      accumulate  I += S * R,  illum += S * S  at the saved time levels
//
// The final image is I / (illum + eps): source-illumination normalisation,
// which removes most of the geometric spreading. A Laplacian is applied in
// post-processing (scripts/plot_rtm.py) to suppress low-wavenumber noise.
//
// Under MPI the shots are dealt round-robin to the ranks, one GPU each, and the
// partial images are summed on rank 0.

#include <chrono>
#include <cstdio>
#include <vector>

#include "cuda_propagator.cuh"
#include "wave/cuda_tools.hpp"
#include "wave/parallel.hpp"
#include "wave/survey.hpp"

namespace wave {
namespace {

using clk = std::chrono::steady_clock;

// Copy the physical part of a padded field into a compact nx*nz array.
__global__ void extract_physical(const float* __restrict__ pad, float* __restrict__ out,
                                 int nx, int nz, int pitch, int off) {
    const int iz = blockIdx.x * blockDim.x + threadIdx.x;
    const int ix = blockIdx.y;
    if (iz < nz) out[static_cast<std::size_t>(ix) * nz + iz] =
        pad[static_cast<std::size_t>(ix + off) * pitch + iz + off];
}

__global__ void image_condition(const float* __restrict__ rpad, const float* __restrict__ s,
                                float* __restrict__ image, float* __restrict__ illum, int nx,
                                int nz, int pitch, int off) {
    const int iz = blockIdx.x * blockDim.x + threadIdx.x;
    const int ix = blockIdx.y;
    if (iz >= nz) return;
    const std::size_t i = static_cast<std::size_t>(ix) * nz + iz;
    const float sv = s[i];
    image[i] += sv * rpad[static_cast<std::size_t>(ix + off) * pitch + iz + off];
    illum[i] += sv * sv;
}

// Host buffer that prefers pinned memory (needed for truly async copies) but
// falls back to pageable memory if the pinned allocation is refused.
struct HostSnapshots {
    float* ptr = nullptr;
    bool pinned = false;
    std::vector<float> fallback;

    explicit HostSnapshots(std::size_t n) {
        if (cudaMallocHost(&ptr, n * sizeof(float)) == cudaSuccess) {
            pinned = true;
        } else {
            cudaGetLastError();  // clear the error
            fallback.resize(n);
            ptr = fallback.data();
        }
    }
    ~HostSnapshots() {
        if (pinned) cudaFreeHost(ptr);
    }
};

}  // namespace

int cmd_rtm(const Args& a) {
    const Comm c = world();
    if (c.size > 1) {
        int ndev = 1;
        CUDA_CHECK(cudaGetDeviceCount(&ndev));
        CUDA_CHECK(cudaSetDevice(node_local_rank() % ndev));
    }
    const Model mtrue = model_from_args(a);
    const Model msmooth = smooth(mtrue, a.integer("smooth", 10), 3, !a.flag("smooth-water"));
    SurveyParams sp = survey_from_args(a, mtrue);
    const Backend be = parse_backend(a.get("backend", "naive"));
    if (be == Backend::Cpu) throw std::invalid_argument("rtm runs on the CUDA backends only");

    const int nshots = a.integer("nshots", 32);
    const double xs0 = a.num("shot-x0", 0.05 * (mtrue.nx - 1) * mtrue.dx);
    const double xs1 = a.num("shot-x1", 0.95 * (mtrue.nx - 1) * mtrue.dx);
    const int k = a.integer("snap-every", 4);
    const std::string out = a.get("out", "out/rtm");
    if (c.root()) make_dirs(out);
    barrier();

    // Both models must use the same dt; the true model has the higher vmax.
    const Problem probe = make_shot_problem(mtrue, sp, xs0, sp.sz);
    sp.dt = probe.dt;
    const int nt = probe.nt;
    const int nx = mtrue.nx, nz = mtrue.nz;
    const std::size_t nphys = static_cast<std::size_t>(nx) * nz;
    const int nsnap = (nt - 1) / k + 1;

    if (c.root())
        std::printf("rtm: %dx%d @ %.1f m, nt=%d dt=%.3g ms, %d shots on %d rank(s), snapshot "
                    "every %d steps (%d snapshots, %.0f MB host per rank)\n",
                    nx, nz, mtrue.dx, nt, sp.dt * 1e3, nshots, c.size, k, nsnap,
                    nsnap * nphys * 4.0 / 1048576.0);

    HostSnapshots snaps(static_cast<std::size_t>(nsnap) * nphys);
    if (!snaps.pinned && c.root()) std::printf("note: pinned allocation refused, using pageable memory\n");

    DeviceBuffer<float> image(nphys), illum(nphys), staging(nphys);
    image.zero();
    illum.zero();

    const dim3 blk(128), grd((nz + 127) / 128, nx);
    const int off = probe.grid.nb + R;
    const int pitch = probe.grid.pitch;
    std::vector<float> keep_obs, keep_res;  // gathers of the middle shot, for plotting

    const auto t0 = clk::now();
    for (int s = c.rank; s < nshots; s += c.size) {
        const double sx = nshots > 1 ? xs0 + s * (xs1 - xs0) / (nshots - 1) : xs0;

        // 1. observed data
        const Problem ptrue = make_shot_problem(mtrue, sp, sx, sp.sz);
        CudaPropagator<float> ftrue(ptrue, be);
        const std::vector<float> d_obs = run_forward(ftrue, nt);

        // 2. smooth-model forward, saving the source wavefield
        const Problem psm = make_shot_problem(msmooth, sp, sx, sp.sz);
        CudaPropagator<float> fsm(psm, be);
        fsm.reset();
        for (int it = 0; it < nt; ++it) {
            fsm.record(it);
            if (it % k == 0) {
                extract_physical<<<grd, blk, 0, fsm.stream()>>>(fsm.d_current(), staging.get(),
                                                                nx, nz, pitch, off);
                CUDA_CHECK(cudaMemcpyAsync(snaps.ptr + static_cast<std::size_t>(it / k) * nphys,
                                           staging.get(), nphys * sizeof(float),
                                           cudaMemcpyDeviceToHost, fsm.stream()));
            }
            fsm.step(it);
        }
        const std::vector<float> d_dir = fsm.seismogram();  // synchronises

        // 3. residual, time-reversed for injection
        const std::size_t nrec = psm.n_rec();
        Problem pback = psm;
        pback.inj_idx = psm.rec_idx;
        pback.rec_idx.clear();
        pback.inj_data.assign(static_cast<std::size_t>(nt) * nrec, 0.0f);
        for (int it = 0; it < nt; ++it)
            for (std::size_t r = 0; r < nrec; ++r)
                pback.inj_data[static_cast<std::size_t>(nt - 1 - it) * nrec + r] =
                    d_obs[it * nrec + r] - d_dir[it * nrec + r];

        if (s == nshots / 2) {
            keep_obs = d_obs;
            keep_res.resize(d_obs.size());
            for (std::size_t i = 0; i < d_obs.size(); ++i) keep_res[i] = d_obs[i] - d_dir[i];
        }

        // 4. back-propagation + imaging condition
        CudaPropagator<float> back(pback, be);
        back.reset();
        for (int it = 0; it < nt; ++it) {
            const int m = nt - 1 - it;  // forward time level of this backward step
            if (m % k == 0) {
                CUDA_CHECK(cudaMemcpyAsync(staging.get(),
                                           snaps.ptr + static_cast<std::size_t>(m / k) * nphys,
                                           nphys * sizeof(float), cudaMemcpyHostToDevice,
                                           back.stream()));
                image_condition<<<grd, blk, 0, back.stream()>>>(back.d_current(), staging.get(),
                                                                image.get(), illum.get(), nx, nz,
                                                                pitch, off);
            }
            back.step(it);
        }
        back.synchronize();

        const double el = std::chrono::duration<double>(clk::now() - t0).count();
        std::printf("  shot %2d/%d at x=%6.0f m   rank %d   %.1f s elapsed\n", s + 1, nshots,
                    sx, c.rank, el);
    }
    const double secs = max_over_ranks(std::chrono::duration<double>(clk::now() - t0).count());
    if (c.root())
        std::printf("rtm done: %.1f s total, %.2f s per shot\n", secs, secs / nshots);

    // the middle shot's gathers are written by whichever rank ran it
    if (!keep_obs.empty()) {
        write_raw(out + "/shot_obs.bin", keep_obs);
        write_raw(out + "/shot_residual.bin", keep_res);
    }
    std::vector<float> img(nphys), ill(nphys);
    image.download(img.data(), nphys);
    illum.download(ill.data(), nphys);
    sum_to_root(img.data(), nphys);
    sum_to_root(ill.data(), nphys);
    if (!c.root()) return 0;
    write_raw(out + "/image.bin", img);
    write_raw(out + "/illum.bin", ill);
    write_raw(out + "/v_true.bin", mtrue.v);
    write_raw(out + "/v_smooth.bin", msmooth.v);

    char buf[32];
    auto num = [&](double x) {
        std::snprintf(buf, sizeof buf, "%.17g", x);
        return std::string(buf);
    };
    write_meta(out + "/meta.json", {{"nx", std::to_string(nx)},
                                    {"nz", std::to_string(nz)},
                                    {"dx", num(mtrue.dx)},
                                    {"dz", num(mtrue.dz)},
                                    {"nt", std::to_string(nt)},
                                    {"dt", num(sp.dt)},
                                    {"f0", num(sp.f0)},
                                    {"nshots", std::to_string(nshots)},
                                    {"n_rec", std::to_string(probe.n_rec())},
                                    {"snap_every", std::to_string(k)},
                                    {"backend", to_string(be)},
                                    {"ranks", std::to_string(c.size)},
                                    {"seconds", num(secs)}});
    return 0;
}

}  // namespace wave

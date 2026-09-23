#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>

#include "wave/io.hpp"
#include "wave/propagator.hpp"
#include "wave/ricker.hpp"
#include "wave/survey.hpp"

#ifdef WAVE_WITH_CUDA
#include "wave/cuda_tools.hpp"
#endif

using namespace wave;

namespace {

using clk = std::chrono::steady_clock;

// std::to_string(double) uses %f (6 decimals), which silently truncates dt.
std::string num(double x) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", x);
    return buf;
}

void usage() {
    std::puts(
        "usage: wavegpu <command> [options]\n"
        "\n"
        "commands:\n"
        "  forward    model one shot, write seismogram (and snapshots)\n"
        "  bench      time the update kernels on a synthetic grid\n"
        "  bandwidth  measure device memory bandwidth (copy kernel)\n"
        "  rtm        reverse-time migration over a line of shots\n"
        "\n"
        "model options (forward, rtm):\n"
        "  --model FILE --nx N --nz N --dx M --dz M [--vscale 1000]\n"
        "  --constant V  (homogeneous model instead of a file)\n"
        "  --decimate K  keep every K-th sample\n"
        "\n"
        "run options:\n"
        "  --backend cpu|naive|shared|stream   --double\n"
        "  --f0 HZ --tmax S --cfl F --nb CELLS\n"
        "  --sx M --sz M --rec-z M --rec-dx M\n"
        "  --snap-every N --out DIR\n");
}

int cmd_forward(const Args& a) {
    const Model m = model_from_args(a);
    const SurveyParams sp = survey_from_args(a, m);
    const Problem pb = make_shot_problem(m, sp, sp.sx, sp.sz);
    const Backend be = parse_backend(a.get("backend", "stream"));
    const bool dbl = a.flag("double");
    const int snap_every = a.integer("snap-every", 0);
    const std::string out = a.get("out", "out/forward");
    make_dirs(out);

    auto prop = make_propagator(pb, be, dbl);
    std::printf("%s  grid %dx%d (padded %dx%d)  nt=%d dt=%.3g ms\n", prop->name().c_str(),
                m.nx, m.nz, pb.grid.nx_pad, pb.grid.nz_pad, pb.nt, pb.dt * 1e3);

    prop->reset();
    const auto t0 = clk::now();
    int nsnap = 0;
    for (int it = 0; it < pb.nt; ++it) {
        prop->record(it);
        if (snap_every > 0 && it % snap_every == 0 && it > 0) {
            char name[64];
            std::snprintf(name, sizeof name, "/snap_%05d.bin", it);
            write_raw(out + name, prop->wavefield());
            ++nsnap;
        }
        prop->step(it);
    }
    prop->synchronize();
    const double secs = std::chrono::duration<double>(clk::now() - t0).count();
    const double mcells = double(pb.grid.updated_cells()) * pb.nt / secs / 1e6;
    std::printf("elapsed %.3f s   %.1f Mcell/s%s\n", secs, mcells,
                nsnap ? "  (includes snapshot I/O)" : "");

    write_raw(out + "/seis.bin", prop->seismogram());
    write_meta(out + "/meta.json",
               {{"nx", std::to_string(m.nx)},
                {"nz", std::to_string(m.nz)},
                {"dx", num(m.dx)},
                {"dz", num(m.dz)},
                {"nt", std::to_string(pb.nt)},
                {"dt", num(pb.dt)},
                {"f0", num(sp.f0)},
                {"sx", num(sp.sx)},
                {"sz", num(sp.sz)},
                {"n_rec", std::to_string(pb.n_rec())},
                {"rec_z", num(sp.rec_z)},
                {"rec_dx", num(sp.rec_dx)},
                {"snap_every", std::to_string(snap_every)},
                {"backend", prop->name()},
                {"seconds", num(secs)},
                {"mcells_per_s", num(mcells)}});
    return 0;
}

int cmd_bench(const Args& a) {
    const int n = a.integer("n", 2048);
    const int nz = a.integer("nz", n), nx = a.integer("nx", n);
    const int steps = a.integer("steps", 200);
    const bool dbl = a.flag("double");
    const Backend be = parse_backend(a.get("backend", "stream"));

    const Model m = constant_model(nx, nz, 10.0, 10.0, 2000.0f);
    SurveyParams sp;
    sp.nb = a.integer("nb", 20);
    sp.f0 = 10.0;
    sp.tmax = 1.0;
    sp.cfl = 0.8;
    sp.rec_dx = 0;  // no receivers
    Problem pb = make_shot_problem(m, sp, nx * 10.0 / 2, nz * 10.0 / 2);
    pb.nt = steps + 10;
    pb.inj_data.assign(pb.nt, 0.0f);

    auto prop = make_propagator(pb, be, dbl);
    prop->reset();
    for (int it = 0; it < 10; ++it) prop->step(it);  // warm-up
    prop->synchronize();

    const auto t0 = clk::now();
    for (int it = 10; it < pb.nt; ++it) prop->step(it);
    prop->synchronize();
    const double secs = std::chrono::duration<double>(clk::now() - t0).count();

    const double cells = double(pb.grid.updated_cells()) * steps;
    const double mcells = cells / secs / 1e6;
    // Ideal traffic per cell: read p, p_prev, v^2dt^2, write p_next.
    const double bytes_per_cell = 4.0 * (dbl ? 8 : 4);
    const double gbs = cells * bytes_per_cell / secs / 1e9;
    std::printf("%s,%s,%d,%d,%d,%.6f,%.1f,%.1f\n", to_string(be).c_str(), dbl ? "fp64" : "fp32",
                nx, nz, steps, secs, mcells, gbs);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string cmd = argv[1];
    try {
        const Args a(argc, argv, 2);
        if (cmd == "forward") return cmd_forward(a);
        if (cmd == "bench") return cmd_bench(a);
#ifdef WAVE_WITH_CUDA
        if (cmd == "bandwidth") return cmd_bandwidth(a);
        if (cmd == "rtm") return cmd_rtm(a);
#endif
        usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

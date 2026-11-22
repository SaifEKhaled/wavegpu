#include "wave/survey.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "wave/ricker.hpp"
#include "wave/stencil.hpp"

namespace wave {

Model model_from_args(const Args& a) {
    const int nx = a.integer("nx", 401);
    const int nz = a.integer("nz", 401);
    const double dx = a.num("dx", 10.0);
    const double dz = a.num("dz", dx);
    Model m;
    if (a.has("model")) {
        m = load_model_raw(a.get("model", ""), nx, nz, dx, dz, a.num("vscale", 1.0));
    } else {
        m = constant_model(nx, nz, dx, dz, static_cast<float>(a.num("constant", 2000.0)));
    }
    const int dec = a.integer("decimate", 1);
    return dec > 1 ? decimate(m, dec) : m;
}

SurveyParams survey_from_args(const Args& a, const Model& m) {
    SurveyParams sp;
    sp.nb = a.integer("nb", sp.nb);
    sp.f0 = a.num("f0", sp.f0);
    sp.tmax = a.num("tmax", sp.tmax);
    sp.cfl = a.num("cfl", sp.cfl);
    sp.dt = a.num("dt", 0.0);
    sp.sx = a.num("sx", 0.5 * (m.nx - 1) * m.dx);
    sp.sz = a.num("sz", 2 * m.dz);
    sp.rec_z = a.num("rec-z", sp.sz);
    sp.rec_dx = a.num("rec-dx", m.dx);
    const std::string boundary = a.get("boundary", "sponge");
    if (boundary != "sponge" && boundary != "cpml")
        throw std::invalid_argument("--boundary must be sponge or cpml");
    sp.cpml = boundary == "cpml";

    // Points-per-wavelength check: the Ricker spectrum is negligible above ~2.5 f0.
    const double ppw = m.vmin() / (2.5 * sp.f0) / std::max(m.dx, m.dz);
    if (ppw < 4.0)
        std::fprintf(stderr,
                     "warning: %.1f points per minimum wavelength; expect numerical "
                     "dispersion (8th order wants >= 4)\n",
                     ppw);
    return sp;
}

int to_cell(double x, double h, int n) {
    return std::clamp(static_cast<int>(std::lround(x / h)), 0, n - 1);
}

Problem make_shot_problem(const Model& m, const SurveyParams& sp, double sx, double sz) {
    Problem pb;
    pb.grid = Grid(m.nx, m.nz, m.dx, m.dz, sp.nb);
    pb.vel_pad = pad_velocity(pb.grid, m);

    const double vmax = m.vmax();
    const double limit = dt_max(vmax, m.dx, m.dz);
    pb.dt = sp.dt > 0 ? sp.dt : sp.cfl * limit;
    if (pb.dt > limit) throw std::runtime_error("dt above stability limit");
    pb.nt = static_cast<int>(std::ceil(sp.tmax / pb.dt)) + 1;
    if (sp.cpml) {
        cpml_profile(pb.grid.nx_pad, sp.nb, m.dx, vmax, sp.f0, pb.dt, pb.pml_ax, pb.pml_bx);
        cpml_profile(pb.grid.nz_pad, sp.nb, m.dz, vmax, sp.f0, pb.dt, pb.pml_az, pb.pml_bz);
    } else {
        pb.eta_max = sponge_eta_max(vmax, sp.nb, std::min(m.dx, m.dz));
    }

    const int six = to_cell(sx, m.dx, m.nx), siz = to_cell(sz, m.dz, m.nz);
    pb.inj_idx = {pb.grid.idx(six, siz)};
    pb.inj_data = ricker_trace(pb.nt, pb.dt, sp.f0);

    if (sp.rec_dx > 0) {
        const int riz = to_cell(sp.rec_z, m.dz, m.nz);
        const int step = std::max(1, static_cast<int>(std::lround(sp.rec_dx / m.dx)));
        for (int ix = 0; ix < m.nx; ix += step) pb.rec_idx.push_back(pb.grid.idx(ix, riz));
    }
    return pb;
}

}  // namespace wave

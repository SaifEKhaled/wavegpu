#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "wave/grid.hpp"

namespace wave {

// Everything a propagator needs to run one modelling pass. Backends copy
// what they need in setup() and never touch the Problem afterwards.
struct Problem {
    Grid grid;
    std::vector<float> vel_pad;  // velocity on the padded grid [m/s]
    double dt = 0;
    int nt = 0;
    double eta_max = 0;  // sponge strength at the outer edge [1/s]

    // CPML memory-variable coefficients per padded column/row; empty = sponge.
    std::vector<float> pml_ax, pml_bx, pml_az, pml_bz;
    bool cpml() const { return !pml_ax.empty(); }

    // Injection points (one for a normal shot, many for the receiver side of
    // RTM). data is time-major: data[it * n_inj + j].
    std::vector<std::size_t> inj_idx;
    std::vector<float> inj_data;

    std::vector<std::size_t> rec_idx;

    std::size_t n_inj() const { return inj_idx.size(); }
    std::size_t n_rec() const { return rec_idx.size(); }
};

// Velocity model on the physical grid, x-major (z contiguous), in m/s.
struct Model {
    int nx = 0, nz = 0;
    double dx = 0, dz = 0;
    std::vector<float> v;

    float at(int ix, int iz) const { return v[static_cast<std::size_t>(ix) * nz + iz]; }
    float vmin() const;
    float vmax() const;
};

Model load_model_raw(const std::string& path, int nx, int nz, double dx, double dz,
                     double scale = 1.0);
Model constant_model(int nx, int nz, double dx, double dz, float v);

// Every `factor`-th sample in both directions.
Model decimate(const Model& m, int factor);

// Smooth in slowness with a separable box filter applied `passes` times
// (approximately Gaussian). This is the usual migration-velocity stand-in.
// With keep_water, the water column (cells from the top that match the
// surface velocity) is restored afterwards: the water velocity is always
// known in practice, and blurring it makes the direct wave travel at the
// wrong speed, so it no longer cancels when modelled data are subtracted.
Model smooth(const Model& m, int half_width, int passes = 3, bool keep_water = false);

// Copy the model into the padded grid, extending edge values into the sponge.
std::vector<float> pad_velocity(const Grid& g, const Model& m);

// Sponge strength from the usual PML-style estimate for reflection coeff R0.
double sponge_eta_max(double vmax, int nb, double h, double r0 = 1e-3);

// CPML coefficients a, b for one dimension of the padded grid (Pasalic & McGarry 2010).
void cpml_profile(int n_pad, int nb, double h, double vmax, double f0, double dt,
                  std::vector<float>& a, std::vector<float>& b);

}  // namespace wave

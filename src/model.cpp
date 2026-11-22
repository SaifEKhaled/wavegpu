#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "wave/problem.hpp"

namespace wave {

float Model::vmin() const { return *std::min_element(v.begin(), v.end()); }
float Model::vmax() const { return *std::max_element(v.begin(), v.end()); }

Model load_model_raw(const std::string& path, int nx, int nz, double dx, double dz,
                     double scale) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open model file: " + path);

    Model m{nx, nz, dx, dz, std::vector<float>(static_cast<std::size_t>(nx) * nz)};
    f.read(reinterpret_cast<char*>(m.v.data()),
           static_cast<std::streamsize>(m.v.size() * sizeof(float)));
    if (f.gcount() != static_cast<std::streamsize>(m.v.size() * sizeof(float)))
        throw std::runtime_error("model file too small for " + std::to_string(nx) + "x" +
                                 std::to_string(nz) + ": " + path);
    for (auto& x : m.v) x = static_cast<float>(x * scale);
    return m;
}

Model constant_model(int nx, int nz, double dx, double dz, float v) {
    return Model{nx, nz, dx, dz, std::vector<float>(static_cast<std::size_t>(nx) * nz, v)};
}

Model decimate(const Model& m, int factor) {
    if (factor <= 1) return m;
    Model d;
    d.nx = (m.nx - 1) / factor + 1;
    d.nz = (m.nz - 1) / factor + 1;
    d.dx = m.dx * factor;
    d.dz = m.dz * factor;
    d.v.resize(static_cast<std::size_t>(d.nx) * d.nz);
    for (int ix = 0; ix < d.nx; ++ix)
        for (int iz = 0; iz < d.nz; ++iz)
            d.v[static_cast<std::size_t>(ix) * d.nz + iz] = m.at(ix * factor, iz * factor);
    return d;
}

namespace {

// One box-filter pass along one axis with clamped edges. stride/count
// describe the lines along which we filter.
void box_pass(std::vector<float>& a, int n_lines, int len, std::size_t line_stride,
              std::size_t elem_stride, int hw) {
    std::vector<double> line(len), prefix(len + 1);
    for (int l = 0; l < n_lines; ++l) {
        const std::size_t base = l * line_stride;
        for (int i = 0; i < len; ++i) line[i] = a[base + i * elem_stride];
        prefix[0] = 0;
        for (int i = 0; i < len; ++i) prefix[i + 1] = prefix[i] + line[i];
        for (int i = 0; i < len; ++i) {
            const int lo = std::max(0, i - hw);
            const int hi = std::min(len - 1, i + hw);
            a[base + i * elem_stride] =
                static_cast<float>((prefix[hi + 1] - prefix[lo]) / (hi - lo + 1));
        }
    }
}

}  // namespace

Model smooth(const Model& m, int half_width, int passes, bool keep_water) {
    Model s = m;
    for (auto& x : s.v) x = 1.0f / x;  // work in slowness
    for (int p = 0; p < passes; ++p) {
        box_pass(s.v, m.nx, m.nz, m.nz, 1, half_width);  // along z
        box_pass(s.v, m.nz, m.nx, 1, m.nz, half_width);  // along x
    }
    for (auto& x : s.v) x = 1.0f / x;

    if (keep_water) {
        for (int ix = 0; ix < m.nx; ++ix) {
            const float vw = m.at(ix, 0);
            for (int iz = 0; iz < m.nz && std::fabs(m.at(ix, iz) - vw) < 1e-3f * vw; ++iz)
                s.v[static_cast<std::size_t>(ix) * m.nz + iz] = vw;
        }
    }
    return s;
}

std::vector<float> pad_velocity(const Grid& g, const Model& m) {
    std::vector<float> vp(g.size(), 0.0f);
    const int off = g.nb + R;
    for (int ix = 0; ix < g.nx_pad; ++ix) {
        const int sx = std::clamp(ix - off, 0, m.nx - 1);
        for (int iz = 0; iz < g.nz_pad; ++iz) {
            const int sz = std::clamp(iz - off, 0, m.nz - 1);
            vp[static_cast<std::size_t>(ix) * g.pitch + iz] = m.at(sx, sz);
        }
    }
    return vp;
}

double sponge_eta_max(double vmax, int nb, double h, double r0) {
    // Same form as the classic PML profile d0 = 3 v ln(1/R) / (2 L).
    return 3.0 * vmax * std::log(1.0 / r0) / (2.0 * nb * h);
}

void cpml_profile(int n_pad, int nb, double h, double vmax, double f0, double dt,
                  std::vector<float>& a, std::vector<float>& b) {
    const double d0 = 3.0 * vmax * std::log(1.0 / 1e-4) / (2.0 * nb * h);
    const double alpha_max = M_PI * f0;
    a.assign(n_pad, 0.0f);
    b.assign(n_pad, 0.0f);
    for (int i = 0; i < n_pad; ++i) {
        const double r = std::sqrt(sponge_1d(i, n_pad, nb));
        if (r <= 0) continue;
        const double d = d0 * r * r, alpha = alpha_max * (1.0 - r);
        const double bb = std::exp(-(d + alpha) * dt);
        b[i] = static_cast<float>(bb);
        a[i] = static_cast<float>(d / (d + alpha) * (bb - 1.0));
    }
}

}  // namespace wave

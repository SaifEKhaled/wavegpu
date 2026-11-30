#pragma once

#include <cstddef>

#include "wave/stencil.hpp"

namespace wave {

// Memory layout of every field on the padded grid.
//
//   index(ix, iz) = ix * pitch + iz      (z is the fast, contiguous dimension)
//
// From the outside in, each dimension has: R halo cells that stay zero,
// nb sponge cells, then the physical model. pitch rounds nz_pad up to a
// multiple of 32 so every x-row starts on a 128-byte boundary for float.
struct Grid {
    int nx = 0, nz = 0;  // physical model size
    int nb = 0;          // sponge width in cells
    double dx = 0, dz = 0;

    int nx_pad = 0, nz_pad = 0;
    int pitch = 0;
    int x0 = 0, nx_glob = 0;  // MPI slab: first padded column and global nx_pad

    Grid() = default;
    Grid(int nx_, int nz_, double dx_, double dz_, int nb_)
        : nx(nx_), nz(nz_), nb(nb_), dx(dx_), dz(dz_) {
        nx_pad = nx + 2 * (nb + R);
        nz_pad = nz + 2 * (nb + R);
        pitch = (nz_pad + 31) / 32 * 32;
        nx_glob = nx_pad;
    }

    // Columns [a, b) of this grid plus R halo columns on each side.
    Grid slab(int a, int b) const {
        Grid s = *this;
        s.x0 = x0 + a - R;
        s.nx_pad = b - a + 2 * R;
        return s;
    }

    std::size_t size() const { return static_cast<std::size_t>(nx_pad) * pitch; }

    // physical (ix, iz) -> linear index in the padded array
    std::size_t idx(int ix, int iz) const {
        return static_cast<std::size_t>(ix + nb + R) * pitch + (iz + nb + R);
    }

    // number of cells the solver actually updates per step
    std::size_t updated_cells() const {
        return static_cast<std::size_t>(nx_pad - 2 * R) * (nz_pad - 2 * R);
    }
};

}  // namespace wave

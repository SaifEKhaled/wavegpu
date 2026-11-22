#pragma once

#include "wave/io.hpp"
#include "wave/problem.hpp"

namespace wave {

struct SurveyParams {
    int nb = 40;         // sponge width [cells]
    double f0 = 10.0;    // Ricker peak frequency [Hz]
    double tmax = 2.0;   // record length [s]
    double cfl = 0.8;    // fraction of the stability limit
    double dt = 0.0;     // if > 0, overrides cfl
    double sx = 0, sz = 0;        // source position [m]
    double rec_z = 0;             // receiver depth [m]
    double rec_dx = 0;            // receiver spacing [m], 0 = no receivers
    bool cpml = false;            // CPML instead of the sponge
};

Model model_from_args(const Args& a);
SurveyParams survey_from_args(const Args& a, const Model& m);

// Single-source problem: Ricker at (sx, sz), receiver line at rec_z.
Problem make_shot_problem(const Model& m, const SurveyParams& sp, double sx, double sz);

// Nearest grid node to a position in metres, clamped to the model.
int to_cell(double x, double h, int n);

}  // namespace wave

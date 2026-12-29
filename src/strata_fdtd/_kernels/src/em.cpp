/**
 * @file em.cpp
 * @brief Curl updates of the electromagnetic Yee scheme (see em/solver.py)
 *
 * The arithmetic and its order are those of the NumPy backend. Grids are
 * shared between threads by rows along the last axis wider than one cell;
 * small ones stay on one thread, where starting a team would cost more than
 * the update. A 1D grid is a single row, so its curl runs on one thread.
 */

#include "em.hpp"
#include "fdtd_types.hpp"

#include <vector>

namespace fdtd::em {
namespace {

constexpr std::ptrdiff_t kParallelCells = 32768;

/** The grid as rows that are contiguous in memory. Trailing axes one cell wide
 *  are dropped and as many leading ones added, which keeps the layout and gives
 *  1D and 2D problems long rows. Axis a of the grid is axis a + shift here. */
struct Rows {
    std::ptrdiff_t n[3];
    int shift;

    explicit Rows(const Grid& g) : n{g.nx, g.ny, g.nz}, shift(0) {
        while (shift < 2 && n[2] == 1) {
            n[2] = n[1];
            n[1] = n[0];
            n[0] = 1;
            shift++;
        }
    }

    std::ptrdiff_t cells() const { return n[0] * n[1] * n[2]; }
    std::ptrdiff_t length() const { return n[2]; }
    // Position of grid axis a, or -1 for a dropped axis, which has no derivative
    int position(int a) const { return a + shift < 3 ? a + shift : -1; }
};

/** (F[m + 1] - F[m]) / dx or (F[m] - F[m - 1]) / dx along grid axis `axis`, for
 *  the row at (i, j) of one field component F. */
inline void diff_row(const double* F, const Rows& r, std::ptrdiff_t i, std::ptrdiff_t j,
                     int axis, bool forward, double inv_dx, const double* zeros,
                     double* __restrict__ out) {
    const std::ptrdiff_t length = r.length();
    const double* row = F + (i * r.n[1] + j) * length;
    const int p = r.position(axis);

    if (p == 2) {
        // length > 1: a grid has at least one axis wider than one cell
        if (forward) {
            FDTD_SIMD
            for (std::ptrdiff_t k = 0; k < length - 1; k++) out[k] = (row[k + 1] - row[k]) * inv_dx;
            out[length - 1] = (0.0 - row[length - 1]) * inv_dx;
        } else {
            out[0] = 0.0;
            FDTD_SIMD
            for (std::ptrdiff_t k = 1; k < length; k++) out[k] = (row[k] - row[k - 1]) * inv_dx;
        }
        return;
    }

    // A row differenced with itself gives the zero derivative
    const double* high = row;
    const double* low = row;
    if (p >= 0 && r.n[p] > 1) {
        const std::ptrdiff_t at = p == 0 ? i : j;
        const std::ptrdiff_t stride = p == 0 ? r.n[1] * length : length;
        if (forward) {
            high = at + 1 < r.n[p] ? row + stride : zeros;
        } else if (at > 0) {
            low = row - stride;
        }
    }
    FDTD_SIMD
    for (std::ptrdiff_t k = 0; k < length; k++) out[k] = (high[k] - low[k]) * inv_dx;
}

/** first = d F[c-1] / d(c+1) and second = d F[c+1] / d(c-1): curl component c
 *  is their difference. */
struct CurlTerm {
    int first_axis, first_component, second_axis, second_component;

    explicit CurlTerm(int c)
        : first_axis((c + 1) % 3), first_component((c + 2) % 3),
          second_axis((c + 2) % 3), second_component((c + 1) % 3) {}
};

/** field -= dt_over_mu * curl */
struct ApplyH {
    double* H;
    const double* dt_over_mu;
    std::ptrdiff_t cells;

    bool starts_inside(int, int, const Rows&) const { return false; }

    void operator()(int c, std::ptrdiff_t at, std::ptrdiff_t begin, std::ptrdiff_t end,
                    const double* first, const double* second) const {
        double* __restrict__ h = H + c * cells + at;
        const double* __restrict__ coeff = dt_over_mu + at;
        FDTD_SIMD
        for (std::ptrdiff_t k = begin; k < end; k++) h[k] -= (first[k] - second[k]) * coeff[k];
    }
};

/** field += dt * curl, away from the conducting faces */
struct ApplyD {
    double* D;
    double dt;
    std::ptrdiff_t cells;

    // Component c is tangential to the low face of every other live axis
    bool starts_inside(int c, int p, const Rows& r) const {
        return p != r.position(c) && r.n[p] > 1;
    }

    void operator()(int c, std::ptrdiff_t at, std::ptrdiff_t begin, std::ptrdiff_t end,
                    const double* first, const double* second) const {
        double* __restrict__ d = D + c * cells + at;
        FDTD_SIMD
        for (std::ptrdiff_t k = begin; k < end; k++) d[k] += (first[k] - second[k]) * dt;
    }
};

/** Curl update straight from the field, holding one row of differences per thread */
template <typename Apply>
void fused(const double* F, const Grid& g, bool forward, double inv_dx, const Apply& apply) {
    const Rows r(g);
    const std::ptrdiff_t cells = r.cells();
    const std::vector<double> zeros(r.length(), 0.0);
#if FDTD_HAS_OPENMP
    #pragma omp parallel if (cells > kParallelCells)
#endif
    {
        std::vector<double> first(r.length()), second(r.length());
        for (int c = 0; c < 3; c++) {
            const CurlTerm term(c);
            const std::ptrdiff_t i0 = apply.starts_inside(c, 0, r);
            const std::ptrdiff_t j0 = apply.starts_inside(c, 1, r);
            const std::ptrdiff_t k0 = apply.starts_inside(c, 2, r);
#if FDTD_HAS_OPENMP
            #pragma omp for collapse(2) schedule(static)
#endif
            for (std::ptrdiff_t i = i0; i < r.n[0]; i++) {
                for (std::ptrdiff_t j = j0; j < r.n[1]; j++) {
                    diff_row(F + term.first_component * cells, r, i, j, term.first_axis,
                             forward, inv_dx, zeros.data(), first.data());
                    diff_row(F + term.second_component * cells, r, i, j, term.second_axis,
                             forward, inv_dx, zeros.data(), second.data());
                    apply(c, (i * r.n[1] + j) * r.length(), k0, r.length(), first.data(),
                          second.data());
                }
            }
        }
    }
}

/** Curl update from difference arrays, which an absorbing layer has stretched */
template <typename Apply>
void from_differences(const double* const diffs[3], const Grid& g, const Apply& apply) {
    const Rows r(g);
    const std::ptrdiff_t cells = r.cells();
#if FDTD_HAS_OPENMP
    #pragma omp parallel if (cells > kParallelCells)
#endif
    for (int c = 0; c < 3; c++) {
        const CurlTerm term(c);
        const std::ptrdiff_t i0 = apply.starts_inside(c, 0, r);
        const std::ptrdiff_t j0 = apply.starts_inside(c, 1, r);
        const std::ptrdiff_t k0 = apply.starts_inside(c, 2, r);
        const double* first = diffs[term.first_axis] + term.first_component * cells;
        const double* second = diffs[term.second_axis] + term.second_component * cells;
#if FDTD_HAS_OPENMP
        #pragma omp for collapse(2) schedule(static)
#endif
        for (std::ptrdiff_t i = i0; i < r.n[0]; i++) {
            for (std::ptrdiff_t j = j0; j < r.n[1]; j++) {
                const std::ptrdiff_t at = (i * r.n[1] + j) * r.length();
                apply(c, at, k0, r.length(), first + at, second + at);
            }
        }
    }
}

}  // namespace

void differences(const double* F, double* out, const Grid& g, int axis,
                 bool forward, double inv_dx) {
    const Rows r(g);
    const std::ptrdiff_t cells = r.cells();
    const std::vector<double> zeros(r.length(), 0.0);
#if FDTD_HAS_OPENMP
    #pragma omp parallel if (cells > kParallelCells)
#endif
    for (int c = 0; c < 3; c++) {
        if (c == axis) continue;  // no curl component uses it
#if FDTD_HAS_OPENMP
        #pragma omp for collapse(2) schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < r.n[0]; i++) {
            for (std::ptrdiff_t j = 0; j < r.n[1]; j++) {
                diff_row(F + c * cells, r, i, j, axis, forward, inv_dx, zeros.data(),
                         out + c * cells + (i * r.n[1] + j) * r.length());
            }
        }
    }
}

void update_h(const double* E, double* H, const double* dt_over_mu,
              const Grid& grid, double inv_dx) {
    fused(E, grid, true, inv_dx, ApplyH{H, dt_over_mu, grid.size()});
}

void update_d(const double* H, double* D, const Grid& grid, double dt, double inv_dx) {
    fused(H, grid, false, inv_dx, ApplyD{D, dt, grid.size()});
}

void curl_h(const double* dx, const double* dy, const double* dz, double* H,
            const double* dt_over_mu, const Grid& grid) {
    const double* const diffs[3] = {dx, dy, dz};
    from_differences(diffs, grid, ApplyH{H, dt_over_mu, grid.size()});
}

void curl_d(const double* dx, const double* dy, const double* dz, double* D,
            const Grid& grid, double dt) {
    const double* const diffs[3] = {dx, dy, dz};
    from_differences(diffs, grid, ApplyD{D, dt, grid.size()});
}

void update_e(const double* D, double* E, const double* inv_eps, const Grid& grid) {
    const std::ptrdiff_t cells = grid.size();
#if FDTD_HAS_OPENMP
    #pragma omp parallel if (cells > kParallelCells)
#endif
    for (int c = 0; c < 3; c++) {
        const double* __restrict__ d = D + c * cells;
        double* __restrict__ e = E + c * cells;
#if FDTD_HAS_OPENMP
        #pragma omp for simd schedule(static)
#endif
        for (std::ptrdiff_t n = 0; n < cells; n++) e[n] = d[n] * inv_eps[n];
    }
}

}  // namespace fdtd::em

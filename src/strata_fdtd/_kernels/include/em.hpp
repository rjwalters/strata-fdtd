#pragma once
/**
 * @file em.hpp
 * @brief Curl updates of the electromagnetic Yee scheme (see em/solver.py)
 *
 * Fields are float64, C-contiguous, shape (3, nx, ny, nz). H takes forward
 * differences and D backward ones. The perfect conductor beyond the grid makes
 * the field one past the last cell zero, and an axis one cell wide carries no
 * derivative.
 */

#include <cstddef>

namespace fdtd::em {

struct Grid {
    std::ptrdiff_t nx, ny, nz;

    std::ptrdiff_t size() const { return nx * ny * nz; }
};

/** Write (F[i+1] - F[i]) / dx, or (F[i] - F[i-1]) / dx when not forward, along
 *  `axis` into out[c] for both components c across that axis. */
void differences(const double* F, double* out, const Grid& grid, int axis,
                 bool forward, double inv_dx);

/** H -= dt_over_mu * curl E */
void update_h(const double* E, double* H, const double* dt_over_mu,
              const Grid& grid, double inv_dx);

/** D += dt * curl H, leaving the tangential field on the conductor alone */
void update_d(const double* H, double* D, const Grid& grid, double dt, double inv_dx);

/** update_h from difference arrays of E along x, y and z */
void curl_h(const double* dx, const double* dy, const double* dz, double* H,
            const double* dt_over_mu, const Grid& grid);

/** update_d from difference arrays of H along x, y and z */
void curl_d(const double* dx, const double* dy, const double* dz, double* D,
            const Grid& grid, double dt);

/** E = D * inv_eps */
void update_e(const double* D, double* E, const double* inv_eps, const Grid& grid);

}  // namespace fdtd::em

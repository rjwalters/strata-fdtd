#pragma once
/**
 * @file pml.hpp
 * @brief Convolutional perfectly matched layer (CPML): one memory-variable update
 */

#include "fdtd_types.hpp"

namespace fdtd {

/**
 * @brief Update the memory variable on both slabs of one axis and add it to a field.
 *
 *   psi    = b * psi + a * diff
 *   target += coeff * psi
 *
 * forward:  diff = source[m+1] - source[m]  (pressure to face velocity)
 * backward: diff = source[m] - source[m-1]  (face velocity to pressure, 0 beyond the edge)
 *
 * @param geometry Air mask, or nullptr. Solid cells of target are left alone.
 * @param psi Memory variable, two slabs of depth*stride cells: low side first
 * @param b, a, coeff Values per layer, 2*depth: low side first, in grid order
 * @param axis 0, 1 or 2
 */
void cpml_update(
    float* __restrict__ target,
    const float* __restrict__ source,
    const bool* __restrict__ geometry,
    float* __restrict__ psi,
    const float* b,
    const float* a,
    const float* coeff,
    const GridShape& shape,
    int axis,
    int depth,
    bool forward
);

}  // namespace fdtd

/**
 * @file pml.cpp
 * @brief Convolutional perfectly matched layer (Roden and Gedney's recursive form)
 */

#include "pml.hpp"

namespace fdtd {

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
) {
    const int n[3] = {shape.nx, shape.ny, shape.nz};
    const long stride[3] = {static_cast<long>(n[1]) * n[2], n[2], 1};
    const long step = stride[axis];

    int slab[3] = {n[0], n[1], n[2]};
    slab[axis] = depth;
    const long slab_cells = static_cast<long>(slab[0]) * slab[1] * slab[2];

    for (int side = 0; side < 2; side++) {
        // Faces run from 0 to n-2, cells from 0 to n-1.
        const int start = side == 0 ? 0 : n[axis] - depth - (forward ? 1 : 0);
        float* side_psi = psi + side * slab_cells;
        const float* sb = b + side * depth;
        const float* sa = a + side * depth;
        const float* sc = coeff + side * depth;

#if FDTD_HAS_OPENMP
        #pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int i = 0; i < slab[0]; i++) {
            for (int j = 0; j < slab[1]; j++) {
                const long at = i * stride[0] + j * stride[1] + start * step;
                float* row_psi = side_psi + (static_cast<long>(i) * slab[1] + j) * slab[2];
                for (int k = 0; k < slab[2]; k++) {
                    const int m = axis == 0 ? i : (axis == 1 ? j : k);
                    const long cell = at + k;
                    float diff;
                    if (forward) {
                        diff = source[cell + step] - source[cell];
                    } else {
                        diff = source[cell] - (start + m > 0 ? source[cell - step] : 0.0f);
                    }
                    row_psi[k] = sb[m] * row_psi[k] + sa[m] * diff;
                    if (geometry == nullptr || geometry[cell]) {
                        target[cell] += sc[m] * row_psi[k];
                    }
                }
            }
        }
    }
}

}  // namespace fdtd

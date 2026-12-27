#pragma once
/**
 * @file material.hpp
 * @brief Update of the faces or cells of one material (see core/dispersion.py)
 */

#include <cstdint>

namespace fdtd {

/** out[n] = field[index[n]] */
void material_gather(const float* field, const int64_t* index, float* out, int64_t count);

/**
 * @brief Replace the air update of the listed faces or cells by the material's own.
 *
 * @param old Field values before the air update
 * @param state Two states per system, [systems][2][count]
 * @param M, N, C Per system: state matrix [2][2], input [2], output [2]
 * @param is_face True: density poles (drag on velocity). False: modulus poles.
 */
void material_advance(
    float* field, const int64_t* index, const float* old, float* state,
    const float* M, const float* N, const float* C,
    float gain, float drag, bool is_face, int systems, int64_t count
);

}  // namespace fdtd

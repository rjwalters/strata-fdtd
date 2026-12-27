/**
 * @file material.cpp
 * @brief Update of the faces or cells of one material (see core/dispersion.py)
 */

#include "material.hpp"
#include "fdtd_types.hpp"

#include <algorithm>

namespace fdtd {

void material_gather(const float* field, const int64_t* index, float* out, int64_t count) {
#if FDTD_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t n = 0; n < count; n++) out[n] = field[index[n]];
}

void material_advance(
    float* field, const int64_t* index, const float* old, float* state,
    const float* M, const float* N, const float* C,
    float gain, float drag, bool is_face, int systems, int64_t count
) {
    constexpr int64_t kBlock = 1024;
#if FDTD_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t start = 0; start < count; start += kBlock) {
        const int len = static_cast<int>(std::min(kBlock, count - start));
        const int64_t* idx = index + start;
        const float* before = old + start;
        float change[kBlock], drive[kBlock];

        for (int n = 0; n < len; n++) {
            drive[n] = field[idx[n]] - before[n];
            change[n] = gain * drive[n];
        }
        if (is_face) {
            for (int s = 0; s < systems; s++) {
                const float* x0 = state + 2 * s * count + start;
                const float* x1 = x0 + count;
                const float c0 = C[2 * s], c1 = C[2 * s + 1];
                for (int n = 0; n < len; n++) change[n] -= c0 * x0[n] + c1 * x1[n];
            }
            const float scale = 1.0f / (1.0f + drag);
            for (int n = 0; n < len; n++) {
                const float half = (change[n] - drag * before[n]) * scale;
                drive[n] = before[n] + half;  // mean velocity over the step
                change[n] = 2.0f * half;
            }
        }
        for (int s = 0; s < systems; s++) {
            float* __restrict__ x0 = state + 2 * s * count + start;
            float* __restrict__ x1 = x0 + count;
            const float* m = M + 4 * s;
            const float n0 = N[2 * s], n1 = N[2 * s + 1];
            const float c0 = is_face ? 0.0f : C[2 * s], c1 = is_face ? 0.0f : C[2 * s + 1];
            for (int n = 0; n < len; n++) {
                const float a = m[0] * x0[n] + m[1] * x1[n] + n0 * drive[n];
                const float b = m[2] * x0[n] + m[3] * x1[n] + n1 * drive[n];
                change[n] += c0 * (a - x0[n]) + c1 * (b - x1[n]);
                x0[n] = a;
                x1[n] = b;
            }
        }
        for (int n = 0; n < len; n++) field[idx[n]] = before[n] + change[n];
    }
}

}  // namespace fdtd

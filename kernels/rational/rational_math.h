#pragma once
#include <math.h>
#include <stdint.h>

// E5-1: Single source of truth for Rational SXPL device math.
// Handwritten HIP kernels and TileLang codegen kernels must share:
//   input normalization, Chebyshev basis, denominator floor, softplus/sigmoid,
//   reciprocal accumulation precision and BF16 conversion (f2bf/bf2f in kutil.h).
// Guarantees bitwise-identical forward/backward across the two code paths.

__device__ __forceinline__ void rat_cheb_t4(float x, float* T) {
    T[0] = 1.0f;
    T[1] = x;
    T[2] = 2.0f * x * T[1] - T[0];
    T[3] = 2.0f * x * T[2] - T[1];
    T[4] = 2.0f * x * T[3] - T[2];
}

__device__ __forceinline__ void rat_cheb_dt4(float x, float* dT) {
    dT[0] = 0.0f;
    dT[1] = 1.0f;
    dT[2] = 4.0f * x;
    dT[3] = 12.0f * x * x - 3.0f;
    dT[4] = 32.0f * x * x * x - 16.0f * x;
}

__device__ __forceinline__ float rat_norm_rsqrt(float uv) {
    return 1.0f / sqrtf(1.0f + uv * uv);
}

__device__ __forceinline__ float rat_softplus(float q) {
    return fmaxf(q, 0.0f) + log1pf(expf(-fabsf(q)));
}

__device__ __forceinline__ float rat_sigmoid(float q) {
    return (q >= 0.0f) ? (1.0f / (1.0f + expf(-q))) : (expf(q) / (1.0f + expf(q)));
}

__device__ __forceinline__ float rat_inv(float den) {
    return __frcp_rn(den);
}

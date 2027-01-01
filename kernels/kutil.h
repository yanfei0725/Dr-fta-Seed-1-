#pragma once
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

// Host-side launch counters (defined in backends/hip/hip_backend.cpp). Every sxpl_launch_* launcher
// and every rocBLAS/hipBLASLt GEMM call bumps these so we can measure real GPU dispatch counts per step.
extern "C" void sxpl_klaunch_tick();
#define SXPL_LAUNCH_TICK() sxpl_klaunch_tick()

// Raw uint16 BF16 storage so we never include <hip/hip_bf16.h> (avoids macro conflicts with -D_CMATH_/_COMPLEX_).
__device__ __forceinline__ float bf2f(uint16_t u) {
    union { uint32_t u; float f; } c;
    c.u = ((uint32_t)u) << 16;
    return c.f;
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    union { uint32_t u; float f; } c;
    c.f = f;
    uint32_t lsb = (c.u >> 16) & 1u;
    c.u += 0x7FFFu + lsb;
    return (uint16_t)(c.u >> 16);
}
__device__ __forceinline__ float load_val(const void* p, int64_t i, int dt) {
    return (dt == 0) ? ((const float*)p)[i] : bf2f(((const uint16_t*)p)[i]);
}
__device__ __forceinline__ void store_val(void* p, int64_t i, float v, int dt) {
    if (dt == 0) ((float*)p)[i] = v;
    else ((uint16_t*)p)[i] = f2bf(v);
}
__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
    return v;
}
__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    // Supports blockDim.x == 256 (or power of two <= 256), independent of wavefront width (32 or 64).
    smem[threadIdx.x] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

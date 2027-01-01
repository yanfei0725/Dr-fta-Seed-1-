#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

__global__ void k_fill_bf16_bench(__hip_bfloat16* x, long n, unsigned seed) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = (unsigned)(i * 2654435761u + seed);
    v ^= v >> 15; v *= 2246822519u; v ^= v >> 13;
    float f = ((v & 0xFFFF) / 65536.0f - 0.5f) * 0.2f;
    x[i] = __float2bfloat16(f);
}
__global__ void k_add_t_f32_bench(const float* src_KN, float* dst_NK, int N, int K) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (k < K && n < N) dst_NK[(long)n * K + k] += src_KN[(long)k * N + n];
}
__global__ void k_add_f32_bench(const float* src, float* dst, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void k_add_bf16_to_f32_bench(const __hip_bfloat16* src, float* dst, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __bfloat162float(src[i]);
}

extern "C" {
void bench_fill_bf16(void* x, long n, unsigned seed, hipStream_t st) {
    k_fill_bf16_bench<<<(int)((n + 255) / 256), 256, 0, st>>>((__hip_bfloat16*)x, n, seed);
}
void bench_add_t_f32(const float* src, float* dst, int N, int K, hipStream_t st) {
    dim3 blk(32, 8), grd((K + 31) / 32, (N + 7) / 8);
    k_add_t_f32_bench<<<grd, blk, 0, st>>>(src, dst, N, K);
}
void bench_add_f32(const float* src, float* dst, long n, hipStream_t st) {
    k_add_f32_bench<<<(int)((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}
void bench_add_bf16_to_f32(const void* src, float* dst, long n, hipStream_t st) {
    k_add_bf16_to_f32_bench<<<(int)((n + 255) / 256), 256, 0, st>>>((const __hip_bfloat16*)src, dst, n);
}
}

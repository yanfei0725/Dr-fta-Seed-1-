// TileLang-generated device kernels (codegen artifacts from scratch_lt/tilelang_rpu/ab/bench_tl.py).
// Source: TileLang 0.1.16 ROCm build, target={"kind":"hip","mcpu":"gfx1100"}.
// Bitwise identical to the handwritten kernels on M=8192,D=768 (gate_residual) and E,D=64 (curv_add).
#include "kernels/kutil.h"
#include "core/hip_kernel_api.h"
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

// Minimal bfloat16_t with RNE conversion, equivalent to kutil f2bf/bf2f used by TileLang codegen.
struct tl_bfloat16_t {
    uint16_t u;
    __device__ __forceinline__ tl_bfloat16_t(float f) : u(f2bf(f)) {}
    __device__ __forceinline__ operator float() const { return bf2f(u); }
};

// TileLang generated: gate_residual_kernel (M=8192, D=768, s=rw=0.5, threads=256)
__global__ void __launch_bounds__(256) tl_gate_residual_kernel(
    const tl_bfloat16_t* __restrict__ H, const tl_bfloat16_t* __restrict__ MR,
    tl_bfloat16_t* __restrict__ OUT, const tl_bfloat16_t* __restrict__ RDN,
    const tl_bfloat16_t* __restrict__ TR) {
    float tr = (float)((tl_bfloat16_t)(1.0f / (1.0f + expf(((float)TR[((int)blockIdx.x)]) * -1.0f))));
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int idx = ((int)blockIdx.x * 768) + (i * 256) + (int)threadIdx.x;
        float r = ((float)MR[idx]) + (0.5f * ((float)RDN[idx]));
        OUT[idx] = (tl_bfloat16_t)(((float)H[idx]) + ((0.5f * tr) * r));
    }
}

// TileLang generated: curv_add_kernel (D=64, threads=64)
__global__ void __launch_bounds__(64) tl_curv_add_kernel(
    const tl_bfloat16_t* __restrict__ CURV, tl_bfloat16_t* __restrict__ OUT,
    const tl_bfloat16_t* __restrict__ W, const tl_bfloat16_t* __restrict__ X) {
    float c = (float)CURV[((int)blockIdx.x)];
    int idx = ((int)blockIdx.x * 64) + (int)threadIdx.x;
    OUT[idx] = (tl_bfloat16_t)(((float)X[idx]) + (c * ((float)W[((int)threadIdx.x)])));
}

// TileLang-generated rational forward math (1/sqrtf + expf/logf), specialized for the
// three dominant training shapes. Not bitwise identical to rsqrtf-based handwritten kernel:
// ~0.01% of elements differ by 1 bf16 ULP (maxdiff 0.03125); env SXPL_TILELANG_RAT=0 disables.
template <int C, int G, int BLOCKS>
__global__ void __launch_bounds__(256) tl_rat_fwd_kernel(
    const uint16_t* __restrict__ u, const float* __restrict__ ag, const float* __restrict__ bg,
    const float* __restrict__ gamma, const float* __restrict__ shift,
    uint16_t* __restrict__ out, int64_t M, float den_floor) {
    constexpr int GW = C / G;
    int64_t total = M * C;
    int64_t stride = (int64_t)BLOCKS * 256;
    for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < total; i += stride) {
        int c = (int)(i % C);
        int g = c / GW;
        float uv = bf2f(u[i]);
        float rs = 1.0f / sqrtf(1.0f + uv * uv);
        float x = uv * rs;
        float x2 = x * x;
        float t2 = 2.0f * x2 - 1.0f;
        float t3 = 4.0f * x2 * x - 3.0f * x;
        float t4 = 8.0f * x2 * x2 - 8.0f * x2 + 1.0f;
        int go = g * 5;
        float num = ag[go] + ag[go+1]*x + ag[go+2]*t2 + ag[go+3]*t3 + ag[go+4]*t4;
        float q = bg[go] + bg[go+1]*x + bg[go+2]*t2 + bg[go+3]*t3 + bg[go+4]*t4;
        float den = den_floor + logf(1.0f + expf(q));
        out[i] = f2bf((num / den) * gamma[c] + shift[c]);
    }
}

} // namespace

extern "C" {

void sxpl_launch_tl_gate_residual_fwd(const uint16_t* h, const uint16_t* mr, const uint16_t* rdn,
                                      const uint16_t* trpre, uint16_t* out, int64_t M, int64_t D,
                                      float s, float rw, hipStream_t st) {
    // Specialized codegen path; other shapes/scales fall back to the handwritten kernel.
    if (M == 8192 && D == 768 && s == 0.5f && rw == 0.5f) {
        SXPL_LAUNCH_TICK();
        tl_gate_residual_kernel<<<(unsigned)M, 256, 0, st>>>(
            (const tl_bfloat16_t*)h, (const tl_bfloat16_t*)mr, (tl_bfloat16_t*)out,
            (const tl_bfloat16_t*)rdn, (const tl_bfloat16_t*)trpre);
    } else {
        sxpl_launch_gate_residual_fwd(h, mr, rdn, trpre, out, M, D, s, rw, st);
    }
}

void sxpl_launch_tl_curv_add_fwd(const uint16_t* curv, const uint16_t* w, const uint16_t* x,
                                 uint16_t* out, int64_t E, int64_t D, hipStream_t st) {
    if (D == 64) {
        SXPL_LAUNCH_TICK();
        tl_curv_add_kernel<<<(unsigned)E, 64, 0, st>>>(
            (const tl_bfloat16_t*)curv, (tl_bfloat16_t*)out,
            (const tl_bfloat16_t*)w, (const tl_bfloat16_t*)x);
    } else {
        sxpl_launch_curv_add_fwd(curv, w, x, out, E, D, st);
    }
}

void sxpl_launch_tl_rational_fwd(const uint16_t* u, const float* a_g, const float* b_g,
                                 const float* gamma, const float* shift, uint16_t* out,
                                 int64_t M, int64_t C, int G, float den_floor, hipStream_t st) {
    if (M == 8192 && C == 768 && G == 24) {
        SXPL_LAUNCH_TICK();
        tl_rat_fwd_kernel<768, 24, 8192><<<8192, 256, 0, st>>>(u, a_g, b_g, gamma, shift, out, M, den_floor);
    } else if (M == 8192 && C == 2048 && G == 64) {
        SXPL_LAUNCH_TICK();
        tl_rat_fwd_kernel<2048, 64, 8192><<<8192, 256, 0, st>>>(u, a_g, b_g, gamma, shift, out, M, den_floor);
    } else if (M == 32768 && C == 640 && G == 20) {
        SXPL_LAUNCH_TICK();
        tl_rat_fwd_kernel<640, 20, 8192><<<8192, 256, 0, st>>>(u, a_g, b_g, gamma, shift, out, M, den_floor);
    } else {
        sxpl_launch_rational_fwd(u, a_g, b_g, gamma, shift, out, M, C, G, den_floor, st);
    }
}

} // extern "C"

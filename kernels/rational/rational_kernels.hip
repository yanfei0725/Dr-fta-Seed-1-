#include "kernels/kutil.h"
#include "kernels/rational/rational_math.h"
#include "core/hip_kernel_api.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdlib>

namespace {
constexpr int TPB = 256;

__global__ void k_rational_fwd(const uint16_t* u, const float* a_g, const float* b_g,
                               const float* gamma, const float* shift,
                               uint16_t* out, int64_t M, int64_t C, int G, float den_floor) {
    int group_w = (int)(C / G);
    int64_t total = M * C;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int c = (int)(i % C);
        int g = c / group_w;
        float uv = bf2f(u[i]);
        float x = uv * rat_norm_rsqrt(uv);
        float T[5]; rat_cheb_t4(x, T);
        const float* ag = a_g + g * 5;
        const float* bg = b_g + g * 5;
        float N = ag[0]*T[0] + ag[1]*T[1] + ag[2]*T[2] + ag[3]*T[3] + ag[4]*T[4];
        float Q = bg[0]*T[0] + bg[1]*T[1] + bg[2]*T[2] + bg[3]*T[3] + bg[4]*T[4];
        float den = den_floor + rat_softplus(Q); // strictly >= den_floor (FP32)
        float r = (N * rat_inv(den)) * gamma[c] + shift[c];
        out[i] = f2bf(r);
    }
}

__global__ void k_rational_den_stats(const uint16_t* u, const float* a_g, const float* b_g,
                                     float* min_den_bits, float* sum_den,
                                     int64_t M, int64_t C, int G, float den_floor) {
    __shared__ float smin[TPB];
    __shared__ float ssum[TPB];
    int group_w = (int)(C / G);
    int64_t total = M * C;
    float my_min = 1e30f, my_sum = 0.f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int c = (int)(i % C);
        int g = c / group_w;
        float uv = bf2f(u[i]);
        float x = uv * rat_norm_rsqrt(uv);
        float T[5]; rat_cheb_t4(x, T);
        const float* bg = b_g + g * 5;
        float Q = bg[0]*T[0] + bg[1]*T[1] + bg[2]*T[2] + bg[3]*T[3] + bg[4]*T[4];
        float den = den_floor + rat_softplus(Q);
        my_min = fminf(my_min, den);
        my_sum += den;
    }
    smin[threadIdx.x] = my_min;
    ssum[threadIdx.x] = my_sum;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smin[threadIdx.x] = fminf(smin[threadIdx.x], smin[threadIdx.x + s]);
            ssum[threadIdx.x] += ssum[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        union { float f; unsigned int u; } cb; cb.f = smin[0];
        atomicMin((unsigned int*)min_den_bits, cb.u);
        atomicAdd(sum_den, ssum[0]);
    }
}

__global__ void k_rational_bwd(const uint16_t* dout, const uint16_t* u,
                               const float* a_g, const float* b_g, const float* gamma, const float* shift,
                               uint16_t* du, float* da_g, float* db_g, float* dgamma, float* dshift,
                               int64_t M, int64_t C, int G, float den_floor) {
    __shared__ float sa[320]; // supports G <= 64
    __shared__ float sb[320];
    for (int i = threadIdx.x; i < G * 5; i += TPB) { sa[i] = 0.f; sb[i] = 0.f; }
    __syncthreads();

    int c = blockIdx.x * TPB + threadIdx.x;
    int group_w = (int)(C / G);
    if (c < C) {
    int g = c / group_w;
    const float* ag = a_g + g * 5;
    const float* bg = b_g + g * 5;

    int64_t m_start = blockIdx.y, m_stride = gridDim.y;

    float la[5] = {0,0,0,0,0}, lb[5] = {0,0,0,0,0};
    float lg = 0.f, ls = 0.f;
    float gc = gamma[c];

    for (int64_t m = m_start; m < M; m += m_stride) {
        int64_t idx = m * C + c;
        float dy = bf2f(dout[idx]);
        float uv = bf2f(u[idx]);
        float rs = rat_norm_rsqrt(uv);
        float x = uv * rs;
        float T[5], dT[5]; rat_cheb_t4(x, T); rat_cheb_dt4(x, dT);
        float N = ag[0]*T[0] + ag[1]*T[1] + ag[2]*T[2] + ag[3]*T[3] + ag[4]*T[4];
        float Q = bg[0]*T[0] + bg[1]*T[1] + bg[2]*T[2] + bg[3]*T[3] + bg[4]*T[4];
        float Np = ag[1]*dT[1] + ag[2]*dT[2] + ag[3]*dT[3] + ag[4]*dT[4];
        float Qp = bg[1]*dT[1] + bg[2]*dT[2] + bg[3]*dT[3] + bg[4]*dT[4];
        float den = den_floor + rat_softplus(Q);
        float inv_den = rat_inv(den);
        float inv_den2 = inv_den * inv_den;
        float sq = rat_sigmoid(Q);
        float r_raw = N * inv_den;
        float dr_dx = Np * inv_den - N * sq * Qp * inv_den2;
        float dx_du = rs * rs * rs;

        if (du) du[idx] = f2bf(dy * dr_dx * gc * dx_du);
        lg += dy * r_raw;
        ls += dy;

        float fac_a = dy * gc * inv_den;
        float fac_b = -dy * gc * N * sq * inv_den2;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            la[k] += fac_a * T[k];
            lb[k] += fac_b * T[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        atomicAdd(&sa[g * 5 + k], la[k]);
        atomicAdd(&sb[g * 5 + k], lb[k]);
    }
    // dgamma/dshift only if non-null
    if (dgamma) atomicAdd(&dgamma[c], lg);
    if (dshift) atomicAdd(&dshift[c], ls);
    } // end if (c < C) -- all threads in block reach __syncthreads below
    __syncthreads();
    for (int i = threadIdx.x; i < G * 5; i += TPB) {
        atomicAdd(&da_g[i], sa[i]);
        atomicAdd(&db_g[i], sb[i]);
    }
}

// v0.6 optimized backward: single expf per element (softplus+sigmoid share expf(-Q) for Q>=0)
// + reuse IEEE reciprocal __frcp_rn(den) across dr_dx / r_raw / fac_a / fac_b.
// Numerically ~0.002% bf16 elements differ by 1 ULP vs k_rational_bwd; ~9-12% faster on rat_sxA/rat_ev.
__global__ void k_rational_bwd_opt(const uint16_t* dout, const uint16_t* u,
                                   const float* a_g, const float* b_g, const float* gamma, const float* shift,
                                   uint16_t* du, float* da_g, float* db_g, float* dgamma, float* dshift,
                                   int64_t M, int64_t C, int G, float den_floor) {
    __shared__ float sa[320]; // supports G <= 64
    __shared__ float sb[320];
    for (int i = threadIdx.x; i < G * 5; i += TPB) { sa[i] = 0.f; sb[i] = 0.f; }
    __syncthreads();

    int c = blockIdx.x * TPB + threadIdx.x;
    int group_w = (int)(C / G);
    if (c < C) {
    int g = c / group_w;
    const float* ag = a_g + g * 5;
    const float* bg = b_g + g * 5;

    int64_t m_start = blockIdx.y, m_stride = gridDim.y;

    float la[5] = {0,0,0,0,0}, lb[5] = {0,0,0,0,0};
    float lg = 0.f, ls = 0.f;
    float gc = gamma[c];

    for (int64_t m = m_start; m < M; m += m_stride) {
        int64_t idx = m * C + c;
        float dy = bf2f(dout[idx]);
        float uv = bf2f(u[idx]);
        float rs = rat_norm_rsqrt(uv);
        float x = uv * rs;
        float T[5], dT[5]; rat_cheb_t4(x, T); rat_cheb_dt4(x, dT);
        float N = ag[0]*T[0] + ag[1]*T[1] + ag[2]*T[2] + ag[3]*T[3] + ag[4]*T[4];
        float Q = bg[0]*T[0] + bg[1]*T[1] + bg[2]*T[2] + bg[3]*T[3] + bg[4]*T[4];
        float Np = ag[1]*dT[1] + ag[2]*dT[2] + ag[3]*dT[3] + ag[4]*dT[4];
        float Qp = bg[1]*dT[1] + bg[2]*dT[2] + bg[3]*dT[3] + bg[4]*dT[4];
        float sp, sq;
        if (Q >= 0.0f) {
            float e = expf(-Q);
            sp = (Q > 20.0f) ? Q : (Q + logf(1.0f + e));
            sq = 1.0f / (1.0f + e);
        } else {
            float e = expf(Q);
            sp = logf(1.0f + e);
            sq = e / (1.0f + e);
        }
        float den = den_floor + sp;
        float inv_den = rat_inv(den);
        float inv_den2 = inv_den * inv_den;
        float dr_dx = Np * inv_den - N * sq * Qp * inv_den2;
        float dx_du = rs * rs * rs;

        if (du) du[idx] = f2bf(dy * dr_dx * gc * dx_du);
        lg += dy * N * inv_den;
        ls += dy;

        float fac_a = dy * gc * inv_den;
        float fac_b = -dy * gc * N * sq * inv_den2;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            la[k] += fac_a * T[k];
            lb[k] += fac_b * T[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        atomicAdd(&sa[g * 5 + k], la[k]);
        atomicAdd(&sb[g * 5 + k], lb[k]);
    }
    if (dgamma) atomicAdd(&dgamma[c], lg);
    if (dshift) atomicAdd(&dshift[c], ls);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G * 5; i += TPB) {
        atomicAdd(&da_g[i], sa[i]);
        atomicAdd(&db_g[i], sb[i]);
    }
}

} // namespace

extern "C" {

void sxpl_launch_rational_fwd(const uint16_t* u, const float* a_g, const float* b_g, const float* gamma, const float* shift,
                              uint16_t* out, int64_t M, int64_t C, int G, float den_floor, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (M * C + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_rational_fwd<<<blocks, TPB, 0, st>>>(u, a_g, b_g, gamma, shift, out, M, C, G, den_floor);
}
void sxpl_launch_rational_den_stats(const uint16_t* u, const float* a_g, const float* b_g, float* min_den_bits, float* sum_den,
                                    int64_t M, int64_t C, int G, float den_floor, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)1024, (M * C + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_rational_den_stats<<<blocks, TPB, 0, st>>>(u, a_g, b_g, min_den_bits, sum_den, M, C, G, den_floor);
}
void sxpl_launch_rational_bwd(const uint16_t* dout, const uint16_t* u, const float* a_g, const float* b_g, const float* gamma, const float* shift,
                              uint16_t* du, float* da_g, float* db_g, float* dgamma, float* dshift,
                              int64_t M, int64_t C, int G, float den_floor, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    // v0.3 speed fix: previous grid.y was fixed at 16 -> for C=256/512/768 only 16/32/48 blocks (<1 block/CU on 84-CU 7900XT).
    // Split M so that total blocks ~= 512 (occupancy-latency hiding), capped at M rows.
    int xb = (C + TPB - 1) / TPB;
    int yb = (512 + xb - 1) / xb;
    if (yb < 16) yb = 16;
    if (yb > 256) yb = 256;
    if ((int64_t)yb > M) yb = (int)M;
    dim3 grid((unsigned)xb, (unsigned)yb);
    static const bool opt_on = []() {
        const char* e = std::getenv("SXPL_RAT_BWD_OPT");
        return !(e && std::atoi(e) == 0);
    }(); // default ON
    sxpl_launch_rational_bwd_variant(dout, u, a_g, b_g, gamma, shift, du, da_g, db_g, dgamma, dshift,
                                     M, C, G, den_floor, opt_on ? 1 : 0, st);
}
void sxpl_launch_rational_bwd_variant(const uint16_t* dout, const uint16_t* u, const float* a_g, const float* b_g,
                                      const float* gamma, const float* shift, uint16_t* du, float* da_g, float* db_g,
                                      float* dgamma, float* dshift, int64_t M, int64_t C, int G, float den_floor,
                                      int use_opt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int xb = (C + TPB - 1) / TPB;
    int yb = (512 + xb - 1) / xb;
    if (yb < 16) yb = 16;
    if (yb > 256) yb = 256;
    if ((int64_t)yb > M) yb = (int)M;
    dim3 grid((unsigned)xb, (unsigned)yb);
    if (use_opt) {
        k_rational_bwd_opt<<<grid, TPB, 0, st>>>(dout, u, a_g, b_g, gamma, shift, du, da_g, db_g, dgamma, dshift, M, C, G, den_floor);
    } else {
        k_rational_bwd<<<grid, TPB, 0, st>>>(dout, u, a_g, b_g, gamma, shift, du, da_g, db_g, dgamma, dshift, M, C, G, den_floor);
    }
}

} // extern "C"

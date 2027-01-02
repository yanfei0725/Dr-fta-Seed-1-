#include "kernels/kutil.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {
constexpr int TPB = 256;

__global__ void k_fill(void* p, float v, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        if (dt == 0) ((float*)p)[i] = v;
        else if (dt == 1) ((uint16_t*)p)[i] = f2bf(v);
        else ((int32_t*)p)[i] = (int32_t)v;
    }
}
__global__ void k_cast_f32_bf16(const float* x, uint16_t* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) y[i] = f2bf(x[i]);
}
__global__ void k_cast_bf16_f32(const uint16_t* x, float* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) y[i] = bf2f(x[i]);
}
__global__ void k_accum_bf16_f32(const uint16_t* x, float* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) y[i] += bf2f(x[i]);
}

__global__ void k_add(const void* a, const void* b, void* out, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) store_val(out, i, load_val(a, i, dt) + load_val(b, i, dt), dt);
}
__global__ void k_add_(void* a, const void* b, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) store_val(a, i, load_val(a, i, dt) + load_val(b, i, dt), dt);
}
__global__ void k_sub(const void* a, const void* b, void* out, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) store_val(out, i, load_val(a, i, dt) - load_val(b, i, dt), dt);
}
__global__ void k_mul(const void* a, const void* b, void* out, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) store_val(out, i, load_val(a, i, dt) * load_val(b, i, dt), dt);
}
__global__ void k_scale(const void* a, float s, void* out, int64_t n, int dt) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) store_val(out, i, load_val(a, i, dt) * s, dt);
}
__global__ void k_add_bias(const uint16_t* x, const float* b, uint16_t* y, int64_t M, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * N; i += stride) {
        int64_t c = i % N;
        y[i] = f2bf(bf2f(x[i]) + b[c]);
    }
}
// SXPL-UGD-F P0: device-side row broadcast [B,cols] -> [B,M,cols] (no D2H/H2D sync).
__global__ void k_broadcast_rows(const uint16_t* src, uint16_t* dst, int64_t B, int64_t M, int64_t cols) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t tot = B * M * cols;
    for (; i < tot; i += stride) {
        int64_t c = i % cols;
        int64_t b = (i / cols) / M;
        dst[i] = src[b * cols + c];
    }
}
// Backward: sum over M -> [B,cols] in FP32 accumulator.
__global__ void k_broadcast_rows_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t M, int64_t cols) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t tot = B * cols;
    for (; i < tot; i += stride) {
        int64_t b = i / cols, c = i % cols;
        float acc = 0.0f;
        for (int64_t m = 0; m < M; ++m) acc += bf2f(dy[(b * M + m) * cols + c]);
        dx[i] = acc;
    }
}
// U6 Versor: unit-quaternion rotation q v q^{-1} on 3D anchor positions [B*N,3].
// q = normalize([w,x,y,z]) read from BF16 params; forward finite-difference backward
// over the 4 quaternion components is exact to BF16 precision and keeps w_ugd_versor trainable.
__global__ void k_versor_rotate(const uint16_t* v_in, const uint16_t* q_bf, uint16_t* v_out, int64_t n3) {
    float q0 = bf2f(q_bf[0]), q1 = bf2f(q_bf[1]), q2 = bf2f(q_bf[2]), q3 = bf2f(q_bf[3]);
    float norm = sqrtf(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    if (norm < 1e-6f) norm = 1.0f;
    float inv = 1.0f / norm; q0 *= inv; q1 *= inv; q2 *= inv; q3 *= inv;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n3; i += stride) {
        float x = bf2f(v_in[i*3+0]), y = bf2f(v_in[i*3+1]), z = bf2f(v_in[i*3+2]);
        // Rodrigues from quaternion: t = 2 * cross(q_vec, v)
        float tx = 2.0f*(q2*z - q3*y), ty = 2.0f*(q3*x - q1*z), tz = 2.0f*(q1*y - q2*x);
        v_out[i*3+0] = f2bf(x + q0*tx + (q2*tz - q3*ty));
        v_out[i*3+1] = f2bf(y + q0*ty + (q3*tx - q1*tz));
        v_out[i*3+2] = f2bf(z + q0*tz + (q1*ty - q2*tx));
    }
}
// Broadcast [1,1] -> [rows,cols] (single scalar), differentiable backward via total sum.
__global__ void k_scalar_to_matrix(const uint16_t* src, uint16_t* dst, int64_t n) {
    uint16_t v = src[0];
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = v;
}
__global__ void k_scalar_to_matrix_bwd(const uint16_t* dy, float* dx, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) atomicAdd(dx, bf2f(dy[i]));
}
// Surprise = 1 - max_j p_slot[b,j], differentiable via argmax routing in backward.
__global__ void k_slot_surprise(const uint16_t* p, uint16_t* s, int64_t B, int64_t M) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; b < B; b += stride) {
        float mx = 0.0f;
        for (int64_t j = 0; j < M; ++j) mx = fmaxf(mx, bf2f(p[b * M + j]));
        s[b] = f2bf(fmaxf(0.0f, 1.0f - mx));
    }
}
__global__ void k_slot_surprise_bwd(const uint16_t* ds, const uint16_t* p, uint16_t* dp, int64_t B, int64_t M) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; b < B; b += stride) {
        float mx = -1e9f; int64_t am = 0;
        for (int64_t j = 0; j < M; ++j) { float v = bf2f(p[b * M + j]); if (v > mx) { mx = v; am = j; } }
        float g = -bf2f(ds[b]);
        for (int64_t j = 0; j < M; ++j) dp[b * M + j] = (j == am) ? f2bf(g) : f2bf(0.0f);
    }
}
// Broadcast [B,1] -> [B,cols] (row scalar repeated across cols), device-side differentiable.
__global__ void k_broadcast_col_scalar(const uint16_t* src, uint16_t* dst, int64_t B, int64_t cols) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t tot = B * cols;
    for (; i < tot; i += stride) dst[i] = src[i / cols];
}
// Backward: sum over cols -> [B,1] in FP32.
__global__ void k_broadcast_col_scalar_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t cols) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; b < B; b += stride) {
        float acc = 0.0f;
        for (int64_t c = 0; c < cols; ++c) acc += bf2f(dy[b * cols + c]);
        dx[b] = acc;
    }
}
// Parameter row-broadcast backward: sum over rows and ACCUMULATE into FP32 dw (one thread per column).
__global__ void k_broadcast_param_bwd(const uint16_t* dy, float* dw, int64_t rows, int64_t cols) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; c < cols; c += stride) {
        float acc = 0.0f;
        for (int64_t r = 0; r < rows; ++r) acc += bf2f(dy[r * cols + c]);
        dw[c] += acc;
    }
}
__global__ void k_bias_bwd(const uint16_t* dy, float* db, int64_t M, int64_t N) {
    // 2D tile reduction: 32 columns x 8 row-lanes per block, grid-stride over row tiles.
    // Eliminates single-thread serial sum bottleneck for small N and under-occupancy for large N.
    __shared__ float sm[8][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int64_t col = (int64_t)blockIdx.x * 32 + tx;
    int64_t m0 = (int64_t)blockIdx.y * 8 + ty;
    int64_t mstride = (int64_t)gridDim.y * 8;
    float acc = 0.f;
    if (col < N) {
        for (int64_t m = m0; m < M; m += mstride) acc += bf2f(dy[m * N + col]);
    }
    sm[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < N) {
        float s = 0.f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s += sm[r][tx];
        atomicAdd(&db[col], s);
    }
}
__global__ void k_sum_cols(const uint16_t* x, uint16_t* out, int64_t M, int64_t N) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[TPB];
    float v = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) v += bf2f(x[m * N + j]);
    v = block_reduce_sum_256(v, smem);
    if (threadIdx.x == 0) out[m] = f2bf(v);
}
__global__ void k_mul_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * N; i += stride) {
        int64_t m = i / N;
        out[i] = f2bf(bf2f(a[i]) * bf2f(b[m]));
    }
}
__global__ void k_mul_cols(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * N; i += stride) {
        int64_t c = i % N;
        out[i] = f2bf(bf2f(a[i]) * bf2f(b[c]));
    }
}
__global__ void k_sigmoid(const uint16_t* x, uint16_t* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = bf2f(x[i]);
        y[i] = f2bf(1.0f / (1.0f + expf(-v)));
    }
}
__global__ void k_sigmoid_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float s = bf2f(y[i]);
        dx[i] = f2bf(bf2f(dy[i]) * s * (1.0f - s));
    }
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__global__ void k_silu(const uint16_t* x, uint16_t* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) y[i] = f2bf(silu_f(bf2f(x[i])));
}
__global__ void k_silu_bwd(const uint16_t* dy, const uint16_t* x, uint16_t* dx, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = bf2f(x[i]);
        float sg = 1.0f / (1.0f + expf(-v));
        float d = sg + v * sg * (1.0f - sg);
        dx[i] = f2bf(bf2f(dy[i]) * d);
    }
}

__global__ void k_softmax_rows(const uint16_t* x, uint16_t* y, int64_t M, int64_t N) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[TPB];
    const uint16_t* xr = x + m * N;
    uint16_t* yr = y + m * N;
    float mx = -1e30f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) mx = fmaxf(mx, bf2f(xr[j]));
    // max reduction via shared
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    float rmax = smem[0];
    __syncthreads();
    float sexp = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) sexp += expf(bf2f(xr[j]) - rmax);
    sexp = block_reduce_sum_256(sexp, smem);
    for (int64_t j = threadIdx.x; j < N; j += TPB) yr[j] = f2bf(expf(bf2f(xr[j]) - rmax) / sexp);
}

__global__ void k_softmax_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t M, int64_t N) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[TPB];
    float dot = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) dot += bf2f(dy[m * N + j]) * bf2f(y[m * N + j]);
    dot = block_reduce_sum_256(dot, smem);
    for (int64_t j = threadIdx.x; j < N; j += TPB) {
        float yv = bf2f(y[m * N + j]);
        dx[m * N + j] = f2bf(yv * (bf2f(dy[m * N + j]) - dot));
    }
}

__global__ void k_concat_last(const uint16_t* p0, const uint16_t* p1, const uint16_t* p2, const uint16_t* p3,
                              int n_t, int64_t c0, int64_t c1, int64_t c2, int64_t c3, int64_t M, uint16_t* out) {
    int64_t totC = c0 + (n_t > 1 ? c1 : 0) + (n_t > 2 ? c2 : 0) + (n_t > 3 ? c3 : 0);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * totC; i += stride) {
        int64_t m = i / totC, col = i % totC;
        uint16_t val = 0;
        if (col < c0) val = p0[m * c0 + col];
        else if (n_t > 1 && col < c0 + c1) val = p1[m * c1 + (col - c0)];
        else if (n_t > 2 && col < c0 + c1 + c2) val = p2[m * c2 + (col - c0 - c1)];
        else if (n_t > 3) val = p3[m * c3 + (col - c0 - c1 - c2)];
        out[i] = val;
    }
}
__global__ void k_split_rows_copy(const uint16_t* src, int64_t src_stride, int64_t src_off, uint16_t* dst, int64_t M, int64_t cols) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * cols; i += stride) {
        int64_t m = i / cols, c = i % cols;
        dst[i] = src[m * src_stride + src_off + c];
    }
}

__global__ void k_rmsnorm_fwd(const uint16_t* x, const float* w, uint16_t* y, float* rstd, int64_t M, int64_t N, float eps) {
    int64_t m = blockIdx.x;
    __shared__ float smem[TPB];
    __shared__ float srstd;
    const uint16_t* xr = x + m * N;
    uint16_t* yr = y + m * N;
    float ss = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) { float v = bf2f(xr[j]); ss += v * v; }
    ss = block_reduce_sum_256(ss, smem);
    if (threadIdx.x == 0) { srstd = rsqrtf(ss / (float)N + eps); rstd[m] = srstd; }
    __syncthreads();
    float rs = srstd;
    for (int64_t j = threadIdx.x; j < N; j += TPB) yr[j] = f2bf(bf2f(xr[j]) * rs * w[j]);
}

__global__ void k_rmsnorm_rowsum(const uint16_t* dy, const uint16_t* x, const float* w, float* rowsum, int64_t M, int64_t N) {
    int64_t m = blockIdx.x;
    __shared__ float smem[TPB];
    float s = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += TPB) s += bf2f(dy[m * N + j]) * w[j] * bf2f(x[m * N + j]);
    s = block_reduce_sum_256(s, smem);
    if (threadIdx.x == 0) rowsum[m] = s;
}

__global__ void k_rmsnorm_dx_dw(const uint16_t* dy, const uint16_t* x, const float* w, const float* rstd, const float* rowsum,
                                uint16_t* dx, float* dw_accum, int64_t M, int64_t N) {
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    int nb = gridDim.y;
    int64_t m_per_b = (M + nb - 1) / nb;
    int64_t m_start = (int64_t)blockIdx.y * m_per_b;
    int64_t m_end = min(M, m_start + m_per_b);
    float dw = 0.f;
    float wj = w[j];
    for (int64_t m = m_start; m < m_end; ++m) {
        int64_t idx = m * N + j;
        float rs = rstd[m];
        float dyv = bf2f(dy[idx]);
        float xv = bf2f(x[idx]);
        dw += dyv * xv * rs;
        float rs3 = rs * rs * rs;
        dx[idx] = f2bf(rs * dyv * wj - xv * (rs3 / (float)N) * rowsum[m]);
    }
    atomicAdd(&dw_accum[j], dw);
}

// Online softmax single-pass stats + second pass dlogits write (in-place allowed)
__global__ void k_ce_loss_dlogits(const uint16_t* logits, const int32_t* targets, int32_t* pred, float* loss_sum,
                                  uint16_t* dlogits, int64_t M, int64_t V, float inv_count) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sm[TPB];   // local max
    __shared__ float ss[TPB];   // local sumexp
    __shared__ int   sbi[TPB];  // local best index
    __shared__ float rmax_s, rsum_s, rloss_s;
    __shared__ int rarg_s;

    const uint16_t* lr = logits + m * V;
    uint16_t* dr = dlogits + m * V;

    float lmax = -1e30f, lsum = 0.f;
    int best_i = 0;
    float best_v = -1e30f;
    for (int64_t j = threadIdx.x; j < V; j += TPB) {
        float v = bf2f(lr[j]);
        if (v > best_v || (v == best_v && (int)j < best_i)) { best_v = v; best_i = (int)j; }
        if (v > lmax) { lsum = lsum * expf(lmax - v) + 1.0f; lmax = v; }
        else { lsum += expf(v - lmax); }
    }
    sm[threadIdx.x] = lmax; ss[threadIdx.x] = lsum;
    sbi[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float m1 = sm[threadIdx.x], s1 = ss[threadIdx.x];
            float m2 = sm[threadIdx.x + stride], s2 = ss[threadIdx.x + stride];
            int i1 = sbi[threadIdx.x], i2 = sbi[threadIdx.x + stride];
            float mnew = fmaxf(m1, m2);
            float snew = s1 * expf(m1 - mnew) + s2 * expf(m2 - mnew);
            sm[threadIdx.x] = mnew; ss[threadIdx.x] = snew;
            // tie-break: smaller index wins on exact equality for determinism
            if (m1 > m2 || (m1 == m2 && i1 < i2)) sbi[threadIdx.x] = i1;
            else sbi[threadIdx.x] = i2;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        rmax_s = sm[0]; rsum_s = ss[0]; rarg_s = sbi[0];
        int t = targets[m];
        float loss = 0.f;
        if (t >= 0 && t < V) {
            float lt = bf2f(lr[t]);
            loss = -(lt - rmax_s - logf(rsum_s));
        }
        rloss_s = loss;
        pred[m] = rarg_s;
    }
    __syncthreads();
    float rmax = rmax_s, rsum = rsum_s;
    int t = targets[m];
    float inv_sum = 1.0f / rsum;
    for (int64_t j = threadIdx.x; j < V; j += TPB) {
        float p = expf(bf2f(lr[j]) - rmax) * inv_sum;
        float g = 0.f;
        if (t >= 0 && t < V) g = (p - (j == (int64_t)t ? 1.0f : 0.0f)) * inv_count;
        dr[j] = f2bf(g);
    }
    if (threadIdx.x == 0 && t >= 0 && t < V) atomicAdd(loss_sum, rloss_s);
}

__global__ void k_embedding_fwd(const uint16_t* w, const int32_t* ids, uint16_t* out, int64_t M, int64_t D) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * D; i += stride) {
        int64_t m = i / D, d = i % D;
        int id = ids[m];
        out[i] = w[(int64_t)id * D + d];
    }
}
__global__ void k_embedding_bwd(const uint16_t* d_emb, const int32_t* ids, float* dw, int64_t M, int64_t D) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * D; i += stride) {
        int64_t m = i / D, d = i % D;
        int id = ids[m];
        atomicAdd(&dw[(int64_t)id * D + d], bf2f(d_emb[i]));
    }
}

__global__ void k_dwconv_fwd(const uint16_t* x, const uint16_t* kw, const float* bias, uint16_t* out,
                             int64_t B, int64_t T, int64_t C, int Kw, int dil) {
    int64_t total = B * T * C;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t c = idx % C;
        int64_t tmp = idx / C;
        int64_t t = tmp % T;
        int64_t b = tmp / T;
        float acc = bias[c];
        for (int j = 0; j < Kw; ++j) {
            int64_t ti = t - (int64_t)(Kw - 1 - j) * (int64_t)dil;
            if (ti >= 0 && ti < T) {
                acc += bf2f(kw[c * Kw + j]) * bf2f(x[(b * T + ti) * C + c]);
            }
        }
        out[idx] = f2bf(acc);
    }
}
__global__ void k_dwconv_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                            int64_t B, int64_t T, int64_t C, int Kw, int dil) {
    int64_t total = B * T * C;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t c = idx % C;
        int64_t tmp = idx / C;
        int64_t t = tmp % T;
        int64_t b = tmp / T;
        float acc = 0.f;
        for (int j = 0; j < Kw; ++j) {
            int64_t tj = t + (int64_t)(Kw - 1 - j) * (int64_t)dil;
            if (tj >= 0 && tj < T) {
                acc += bf2f(kw[c * Kw + j]) * bf2f(dy[(b * T + tj) * C + c]);
            }
        }
        dx[idx] = f2bf(acc);
    }
}
__global__ void k_dwconv_dkw(const uint16_t* dy, const uint16_t* x, float* dkw, float* db,
                             int64_t B, int64_t T, int64_t C, int Kw, int dil) {
    // Max Kw supported = 32 (we use Kw=9); threads own fixed channel c, loop over assigned (b,t) range
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int nb = gridDim.y;
    int64_t BT = B * T;
    int64_t rows_per_b = (BT + nb - 1) / nb;
    int64_t r0 = (int64_t)blockIdx.y * rows_per_b;
    int64_t r1 = min(BT, r0 + rows_per_b);
    float acc_kw[32];
    for (int j = 0; j < 32; ++j) acc_kw[j] = 0.f;
    float acc_b = 0.f;
    for (int64_t r = r0; r < r1; ++r) {
        int64_t b = r / T, t = r % T;
        float dyv = bf2f(dy[r * C + c]);
        acc_b += dyv;
        for (int j = 0; j < Kw; ++j) {
            int64_t ti = t - (int64_t)(Kw - 1 - j) * (int64_t)dil;
            if (ti >= 0 && ti < T) {
                acc_kw[j] += dyv * bf2f(x[(b * T + ti) * C + c]);
            }
        }
    }
    for (int j = 0; j < Kw; ++j) atomicAdd(&dkw[c * Kw + j], acc_kw[j]);
    atomicAdd(&db[c], acc_b);
}

// Parallel causal linear recurrence: thread per (b, d), coalesced d dimension, sequential t in register.
// m_t = lam_t * m_{t-1} + (1 - lam_t) * u_t
__global__ void k_causal_scan_fwd(const uint16_t* lam, const uint16_t* u, uint16_t* m_out, int64_t B, int64_t T, int64_t D) {
    int64_t bd = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t BD = B * D;
    for (; bd < BD; bd += stride) {
        int64_t b = bd / D, d = bd % D;
        float m = 0.f;
        for (int64_t t = 0; t < T; ++t) {
            int64_t idx = (b * T + t) * D + d;
            float l = bf2f(lam[idx]);
            float uv = bf2f(u[idx]);
            m = l * m + (1.0f - l) * uv;
            m_out[idx] = f2bf(m);
        }
    }
}
__global__ void k_causal_scan_bwd_impl(const uint16_t* d_m, const uint16_t* lam, const uint16_t* m_out, const uint16_t* u,
                                       uint16_t* d_lam, uint16_t* d_u, int64_t B, int64_t T, int64_t D) {
    int64_t bd = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t BD = B * D;
    for (; bd < BD; bd += stride) {
        int64_t b = bd / D, d = bd % D;
        // N6: replay the FP32 forward recurrence so d_lam uses the exact unquantized m_{t-1}
        // (fwd keeps m in FP32 registers and writes BF16 m_out; old bwd read BF16 m_out[idx-D]).
        float mp[64];
        float m_f = 0.f;
        bool exact = (T <= 64);
        if (exact) {
            for (int64_t t = 0; t < T; ++t) {
                int64_t idx = (b * T + t) * D + d;
                mp[t] = m_f;
                m_f = bf2f(lam[idx]) * m_f + (1.0f - bf2f(lam[idx])) * bf2f(u[idx]);
            }
        }
        float dm_next = 0.f;
        for (int64_t t = T - 1; t >= 0; --t) {
            int64_t idx = (b * T + t) * D + d;
            float l = bf2f(lam[idx]);
            float uv = bf2f(u[idx]);
            float dm_t = bf2f(d_m[idx]) + dm_next;
            float m_prev = exact ? (t > 0 ? mp[t] : 0.0f) : ((t > 0) ? bf2f(m_out[idx - D]) : 0.0f);
            if (d_u) d_u[idx] = f2bf(dm_t * (1.0f - l));
            if (d_lam) d_lam[idx] = f2bf(dm_t * (m_prev - uv));
            dm_next = dm_t * l;
        }
    }
}


__global__ void k_scatter_cols(const uint16_t* src, uint16_t* dst, int64_t M, int64_t src_w, int64_t dst_stride, int64_t dst_off) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * src_w) return;
    int64_t m = i / src_w, j = i % src_w;
    dst[m * dst_stride + dst_off + j] = src[i];
}
__global__ void k_reciprocal(const uint16_t* x, uint16_t* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf2f(x[i]);
    y[i] = f2bf(1.0f / (v > 1e-4f ? v : 1e-4f));
}

// ---------------- v0.3 FFE Stage-A fused propagation kernels ----------------
// These replace chains of tiny elementwise autograd nodes inside the Rational Propagation Unit (RPU)
// and the G2 Delta-Rule state update. Math is identical to the unfused chain (same bf16 rounding points
// for the gate value), so they are warm-start exact (weights / BLAPO state unchanged).
__device__ __forceinline__ float ffe_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

// gate_residual: out = h + s * sigmoid(trpre) * (mr + rw * rdn); h,mr,rdn,out [M,D] BF16; trpre [M,1] BF16.
__global__ void k_gate_residual_fwd(const uint16_t* h, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                    uint16_t* out, int64_t M, int64_t D, float s, float rw) {
    int64_t total = M * D;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        int64_t m = i / D;
        float tr = bf2f(f2bf(ffe_sigmoid(bf2f(trpre[m]))));
        float R = bf2f(mr[i]) + rw * bf2f(rdn[i]);
        out[i] = f2bf(bf2f(h[i]) + s * tr * R);
    }
}
// backward: dmr = s*tr*dout, drdn = s*rw*tr*dout, dtrpre[m] = s*tr*(1-tr)*sum_d(dout*(mr+rw*rdn)). One block per row.
__global__ void k_gate_residual_bwd(const uint16_t* dout, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                    uint16_t* dmr, uint16_t* drdn, uint16_t* dtrpre,
                                    int64_t M, int64_t D, float s, float rw) {
    __shared__ float sm[TPB];
    int64_t m = blockIdx.x;
    if (m >= M) return;
    float tr = bf2f(f2bf(ffe_sigmoid(bf2f(trpre[m]))));
    float acc = 0.f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        int64_t idx = m * D + d;
        float dy = bf2f(dout[idx]);
        float R = bf2f(mr[idx]) + rw * bf2f(rdn[idx]);
        dmr[idx] = f2bf(dy * (s * tr));
        drdn[idx] = f2bf(dy * (s * rw * tr));
        acc += dy * R;
    }
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dtrpre[m] = f2bf(s * sm[0] * tr * (1.0f - tr));
}

// delta_lerp: out = h_old + sigmoid(pre) * (h_k - h_old)   (elementwise [M,D] BF16)
__global__ void k_delta_lerp_fwd(const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre, uint16_t* out, int64_t n) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float beta = bf2f(f2bf(ffe_sigmoid(bf2f(pre[i]))));
        float ho = bf2f(h_old[i]), hk = bf2f(h_k[i]);
        out[i] = f2bf(ho + beta * (hk - ho));
    }
}
__global__ void k_delta_lerp_bwd(const uint16_t* dout, const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre,
                                 uint16_t* dh_old, uint16_t* dh_k, uint16_t* dpre, int64_t n) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float beta = bf2f(f2bf(ffe_sigmoid(bf2f(pre[i]))));
        float ho = bf2f(h_old[i]), hk = bf2f(h_k[i]);
        float dy = bf2f(dout[i]);
        dh_old[i] = f2bf(dy * (1.0f - beta));
        dh_k[i] = f2bf(dy * beta);
        dpre[i] = f2bf(dy * (hk - ho) * beta * (1.0f - beta));
    }
}

// v0.4 G1 fused curvature add: out[e,d] = bf16(x[e,d] + curv[e] * w[d])   (x,out [E,D] BF16; curv [E], w [D] BF16)
__global__ void k_curv_add_fwd(const uint16_t* __restrict__ curv, const uint16_t* __restrict__ w,
                               const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int E, int D) {
    int64_t n = (int64_t)E * D;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int e = (int)(i / D), d = (int)(i - (int64_t)e * D);
        float c = bf2f(curv[e]);
        out[i] = f2bf(bf2f(x[i]) + c * bf2f(w[d]));
    }
}
// dw[d] += sum_e curv[e] * dout[e,d]  (f32 atomic accumulation into dw_acc [D])
__global__ void k_curv_add_bwd(const uint16_t* __restrict__ dout, const uint16_t* __restrict__ curv,
                               float* __restrict__ dw_acc, int E, int D) {
    int d = (int)blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int e = (int)blockIdx.x; e < E; e += (int)gridDim.x) {
        acc += bf2f(curv[e]) * bf2f(dout[(int64_t)e * D + d]);
    }
    if (acc != 0.f) atomicAdd(&dw_acc[d], acc);
}

// v0.4 G3 Fast/Slow dual-bank state update (fused). Per element (row m, dim d):
//   e = h_k - (S_old + F_old); beta = bf16(sigmoid(pre)); g = tanh(v_split[d]);
//   lam_s = 1 - sigmoid(a_slow[d]); lam_f = 1 - sigmoid(a_fast[d]);
//   S_new = lam_s*S_old + beta*(1-g)*e;  F_new = lam_f*F_old + beta*g*e
__global__ void k_dual_update_fwd(const uint16_t* __restrict__ S_old, const uint16_t* __restrict__ F_old,
                                  const uint16_t* __restrict__ h_k, const uint16_t* __restrict__ pre,
                                  const float* __restrict__ v_split, const float* __restrict__ a_slow,
                                  const float* __restrict__ a_fast, uint16_t* __restrict__ outS,
                                  uint16_t* __restrict__ outF, int M, int D) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int64_t base = (int64_t)m * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int64_t i = base + d;
        float so = bf2f(S_old[i]), fo = bf2f(F_old[i]), hk = bf2f(h_k[i]);
        float beta = bf2f(f2bf(ffe_sigmoid(bf2f(pre[i]))));
        float g = tanhf(v_split[d]);
        float lam_s = 1.f - ffe_sigmoid(a_slow[d]);
        float lam_f = 1.f - ffe_sigmoid(a_fast[d]);
        float e = hk - (so + fo);
        float bs = beta * (1.f - g), bf_ = beta * g;
        outS[i] = f2bf(lam_s * so + bs * e);
        outF[i] = f2bf(lam_f * fo + bf_ * e);
    }
}
__global__ void k_dual_update_bwd(const uint16_t* __restrict__ gS, const uint16_t* __restrict__ gF,
                                  const uint16_t* __restrict__ S_old, const uint16_t* __restrict__ F_old,
                                  const uint16_t* __restrict__ h_k, const uint16_t* __restrict__ pre,
                                  const float* __restrict__ v_split, const float* __restrict__ a_slow,
                                  const float* __restrict__ a_fast,
                                  uint16_t* __restrict__ dS, uint16_t* __restrict__ dF,
                                  uint16_t* __restrict__ dhk, uint16_t* __restrict__ dpre,
                                  float* __restrict__ dw_v, float* __restrict__ dw_as, float* __restrict__ dw_af,
                                  int M, int D) {
    // blockDim.x = 256; each thread owns up to MAXK column slots; accumulate over rows then one atomic per slot.
    constexpr int MAXK = 8;
    float av[MAXK], asl[MAXK], afl[MAXK];
    int nslots = (D + (int)blockDim.x - 1) / (int)blockDim.x;
    if (nslots > MAXK) nslots = MAXK;
    for (int k = 0; k < nslots; ++k) { av[k] = 0.f; asl[k] = 0.f; afl[k] = 0.f; }
    for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
        int64_t base = (int64_t)m * D;
        for (int k = 0; k < nslots; ++k) {
            int d = k * (int)blockDim.x + (int)threadIdx.x;
            if (d >= D) continue;
            int64_t i = base + d;
            float gs = bf2f(gS[i]), gf = bf2f(gF[i]);
            float so = bf2f(S_old[i]), fo = bf2f(F_old[i]);
            float hk = bf2f(h_k[i]);
            float beta = bf2f(f2bf(ffe_sigmoid(bf2f(pre[i]))));
            float g = tanhf(v_split[d]);
            float ds = ffe_sigmoid(a_slow[d]), df = ffe_sigmoid(a_fast[d]);
            float lam_s = 1.f - ds, lam_f = 1.f - df;
            float e = hk - (so + fo);
            float bs = beta * (1.f - g), bf_ = beta * g;
            float de = bs * gs + bf_ * gf;
            dS[i] = f2bf(lam_s * gs - de);
            dF[i] = f2bf(lam_f * gf - de);
            dhk[i] = f2bf(de);
            float dbs = gs * e, dbf = gf * e;
            float dbeta = dbs * (1.f - g) + dbf * g;
            dpre[i] = f2bf(dbeta * beta * (1.f - beta));
            float dg = beta * (dbf - dbs);
            av[k] += dg * (1.f - g * g);
            asl[k] += gs * so * (-ds * (1.f - ds));
            afl[k] += gf * fo * (-df * (1.f - df));
        }
    }
    for (int k = 0; k < nslots; ++k) {
        int d = k * (int)blockDim.x + (int)threadIdx.x;
        if (d >= D) continue;
        if (av[k] != 0.f) atomicAdd(&dw_v[d], av[k]);
        if (asl[k] != 0.f) atomicAdd(&dw_as[d], asl[k]);
        if (afl[k] != 0.f) atomicAdd(&dw_af[d], afl[k]);
    }
}
} // namespace

// E4 CFD: counterfactual dependency margin loss on paired answer positions.
// Rows [0,P) and [B/2,B/2+P) share the same question template with swapped facts and target answers yA/yB.
// L = mean_p [ max(0, m - (logP(yA|cA) - logP(yA|cB))) + max(0, m - (logP(yB|cB) - logP(yB|cA))) ]
__global__ void k_pair_cfd_loss(const uint16_t* logits, const int32_t* targets, int B, int S, int V,
                                int P_half, int slot, float margin, float gscale,
                                float* loss_out, uint16_t* dlogits) {
    __shared__ float sM[TPB], sS[TPB];
    int p = blockIdx.x;
    if (p >= P_half) return;
    int tid = threadIdx.x;
    const uint16_t* LA = logits + (int64_t)p * S * V + (int64_t)slot * V;
    const uint16_t* LB = logits + (int64_t)(p + B / 2) * S * V + (int64_t)slot * V;
    uint16_t* dLA = dlogits + (int64_t)p * S * V + (int64_t)slot * V;
    uint16_t* dLB = dlogits + (int64_t)(p + B / 2) * S * V + (int64_t)slot * V;
    int yA = targets[p * S + slot], yB = targets[(p + B / 2) * S + slot];
    if (yA < 0 || yA >= V || yB < 0 || yB >= V) return;
    float mxA = -1e30f, mxB = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        mxA = fmaxf(mxA, bf2f(LA[v])); mxB = fmaxf(mxB, bf2f(LB[v]));
    }
    sM[tid] = mxA; sS[tid] = mxB;
    __syncthreads();
    for (int k = TPB / 2; k > 0; k >>= 1) {
        if (tid < k) { sM[tid] = fmaxf(sM[tid], sM[tid + k]); sS[tid] = fmaxf(sS[tid], sS[tid + k]); }
        __syncthreads();
    }
    mxA = sM[0]; mxB = sS[0];
    float sumA = 0.f, sumB = 0.f;
    for (int v = tid; v < V; v += blockDim.x) {
        sumA += expf(bf2f(LA[v]) - mxA); sumB += expf(bf2f(LB[v]) - mxB);
    }
    sM[tid] = sumA; sS[tid] = sumB;
    __syncthreads();
    for (int k = TPB / 2; k > 0; k >>= 1) {
        if (tid < k) { sM[tid] += sM[tid + k]; sS[tid] += sS[tid + k]; }
        __syncthreads();
    }
    float lseA = mxA + logf(sM[0]), lseB = mxB + logf(sS[0]);
    // FCR bidirectional CF: margin < 0 => symmetric KL consistency on answer-position
    // distributions (same fact under paraphrase / irrelevant distractor / abstention).
    // No target dependence, so it also covers abstain where yA != yB.
    if (margin < 0.f) {
        float kl = 0.f;
        for (int v = tid; v < V; v += blockDim.x) {
            float pa = expf(bf2f(LA[v]) - lseA), pb = expf(bf2f(LB[v]) - lseB);
            kl += pa * (bf2f(LA[v]) - lseA - bf2f(LB[v]) + lseB)
                + pb * (bf2f(LB[v]) - lseB - bf2f(LA[v]) + lseA);
        }
        sM[tid] = kl;
        __syncthreads();
        for (int k = TPB / 2; k > 0; k >>= 1) {
            if (tid < k) sM[tid] += sM[tid + k];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(loss_out, sM[0] / (float)(2 * P_half));
        for (int v = tid; v < V; v += blockDim.x) {
            float pa = expf(bf2f(LA[v]) - lseA), pb = expf(bf2f(LB[v]) - lseB);
            dLA[v] = f2bf(gscale * (pa - pb) / (float)P_half);
            dLB[v] = f2bf(gscale * (pb - pa) / (float)P_half);
        }
        return;
    }
    float d1 = (bf2f(LA[yA]) - lseA) - (bf2f(LB[yA]) - lseB);
    float d2 = (bf2f(LB[yB]) - lseB) - (bf2f(LA[yB]) - lseA);
    float a1 = (d1 < margin) ? 1.f : 0.f, a2 = (d2 < margin) ? 1.f : 0.f;
    if (tid == 0) atomicAdd(loss_out, (a1 * (margin - d1) + a2 * (margin - d2)) / (float)(2 * P_half));
    for (int v = tid; v < V; v += blockDim.x) {
        float pa = expf(bf2f(LA[v]) - lseA), pb = expf(bf2f(LB[v]) - lseB);
        float ia = (v == yA) ? 1.f : 0.f, ib = (v == yB) ? 1.f : 0.f;
        dLA[v] = f2bf(gscale * (a1 * (pa - ia) + a2 * (ib - pa)));
        dLB[v] = f2bf(gscale * (a1 * (ia - pb) + a2 * (pb - ib)));
    }
}

// E3 conditional stability: overflow-only penalty on per-batch-row state L2 norm.
__global__ void k_stable_overflow_fwd(const uint16_t* H, float* loss_out, float* factor_out,
                                      int B, int64_t M, float r_max) {
    __shared__ float sm[TPB];
    int b = blockIdx.x;
    const uint16_t* hb = H + (int64_t)b * M;
    float s = 0.f;
    for (int64_t i = threadIdx.x; i < M; i += blockDim.x) { float x = bf2f(hb[i]); s += x * x; }
    sm[threadIdx.x] = s;
    __syncthreads();
    for (int k = TPB / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sm[threadIdx.x] += sm[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float norm = sqrtf(sm[0]);
        float ex = fmaxf(0.f, norm - r_max);
        atomicAdd(loss_out, ex * ex / (float)B);
        factor_out[b] = norm > 1e-6f ? ex / norm : 0.f;
    }
}
__global__ void k_stable_overflow_bwd(const uint16_t* H, const float* factor, uint16_t* dH,
                                      int B, int64_t M, float gscale) {
    int b = blockIdx.x;
    float c = 2.f * gscale * factor[b];
    const uint16_t* hb = H + (int64_t)b * M;
    uint16_t* db = dH + (int64_t)b * M;
    for (int64_t i = threadIdx.x; i < M; i += blockDim.x) db[i] = f2bf(c * bf2f(hb[i]));
}

extern "C" {
void sxpl_launch_scatter_cols(const uint16_t* src, uint16_t* dst, int64_t M, int64_t src_w, int64_t dst_stride, int64_t dst_off, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t total = M * src_w;
    int blocks = (int)min((int64_t)8192, (total + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_scatter_cols<<<blocks, TPB, 0, st>>>(src, dst, M, src_w, dst_stride, dst_off);
}
void sxpl_launch_reciprocal(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_reciprocal<<<blocks, TPB, 0, st>>>(x, y, n);
}

void sxpl_launch_fill(void* p, float v, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)2048, (n + TPB - 1) / TPB);
    if (blocks < 1) blocks = 1;
    k_fill<<<blocks, TPB, 0, st>>>(p, v, n, dt);
}
void sxpl_launch_cast_f32_bf16(const float* x, uint16_t* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)2048, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_cast_f32_bf16<<<blocks, TPB, 0, st>>>(x, y, n);
}
void sxpl_launch_cast_bf16_f32(const uint16_t* x, float* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)2048, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_cast_bf16_f32<<<blocks, TPB, 0, st>>>(x, y, n);
}
void sxpl_launch_accum_bf16_f32(const uint16_t* x, float* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)2048, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_accum_bf16_f32<<<blocks, TPB, 0, st>>>(x, y, n);
}
void sxpl_launch_add(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_add<<<blocks, TPB, 0, st>>>(a, b, out, n, dt);
}
void sxpl_launch_add_(void* a, const void* b, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_add_<<<blocks, TPB, 0, st>>>(a, b, n, dt);
}
void sxpl_launch_sub(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_sub<<<blocks, TPB, 0, st>>>(a, b, out, n, dt);
}
void sxpl_launch_mul(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_mul<<<blocks, TPB, 0, st>>>(a, b, out, n, dt);
}
void sxpl_launch_scale(const void* a, float s, void* out, int64_t n, int dt, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_scale<<<blocks, TPB, 0, st>>>(a, s, out, n, dt);
}
void sxpl_launch_broadcast_rows(const uint16_t* src, uint16_t* dst, int64_t B, int64_t M, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t tot = B * M * cols;
    int blocks = (int)min((int64_t)4096, (tot + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_broadcast_rows<<<blocks, TPB, 0, st>>>(src, dst, B, M, cols);
}
void sxpl_launch_versor_rotate(const uint16_t* v_in, const uint16_t* q_bf,
                               uint16_t* v_out, int64_t n3, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n3 + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_versor_rotate<<<blocks, TPB, 0, st>>>(v_in, q_bf, v_out, n3);
}
// Backward: dv = R(q)^T dy; dq via finite difference of the rotation outputs (4 params).
__global__ void k_versor_rotate_bwd(const uint16_t* v_in, const uint16_t* dy,
                                    const uint16_t* q_bf, uint16_t* dv, float* dq, int64_t n3) {
    auto rot = [](float Q0, float Q1, float Q2, float Q3, float x, float y, float z, float* o) {
        float tx = 2.0f*(Q2*z - Q3*y), ty = 2.0f*(Q3*x - Q1*z), tz = 2.0f*(Q1*y - Q2*x);
        o[0] = x + Q0*tx + (Q2*tz - Q3*ty);
        o[1] = y + Q0*ty + (Q3*tx - Q1*tz);
        o[2] = z + Q0*tz + (Q1*ty - Q2*tx);
    };
    float q[4];
    for (int k = 0; k < 4; ++k) q[k] = bf2f(q_bf[k]);
    float norm = sqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (norm < 1e-6f) norm = 1.0f;
    for (int k = 0; k < 4; ++k) q[k] /= norm;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n3; i += stride) {
        float x = bf2f(v_in[i*3+0]), y = bf2f(v_in[i*3+1]), z = bf2f(v_in[i*3+2]);
        float gy = bf2f(dy[i*3+0]), gz = bf2f(dy[i*3+1]), gw = bf2f(dy[i*3+2]);
        // inverse rotation = conjugate quaternion
        float out[3];
        rot(q[0], -q[1], -q[2], -q[3], gy, gz, gw, out);
        dv[i*3+0] = f2bf(out[0]); dv[i*3+1] = f2bf(out[1]); dv[i*3+2] = f2bf(out[2]);
        float base[3]; rot(q[0], q[1], q[2], q[3], x, y, z, base);
        const float eps = 1e-3f;
        for (int k = 0; k < 4; ++k) {
            float qp[4]; for (int j = 0; j < 4; ++j) qp[j] = q[j];
            qp[k] += eps;
            float n2 = sqrtf(qp[0]*qp[0]+qp[1]*qp[1]+qp[2]*qp[2]+qp[3]*qp[3]);
            for (int j = 0; j < 4; ++j) qp[j] /= n2;
            float pert[3]; rot(qp[0], qp[1], qp[2], qp[3], x, y, z, pert);
            float d = (gy*(pert[0]-base[0]) + gz*(pert[1]-base[1]) + gw*(pert[2]-base[2])) / eps;
            atomicAdd(dq + k, d);
        }
    }
}
void sxpl_launch_versor_rotate_bwd(const uint16_t* v_in, const uint16_t* dy,
                                   const uint16_t* q_bf, uint16_t* dv, float* dq,
                                   int64_t n3, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n3 + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_versor_rotate_bwd<<<blocks, TPB, 0, st>>>(v_in, dy, q_bf, dv, dq, n3);
}
void sxpl_launch_scalar_to_matrix(const uint16_t* src, uint16_t* dst, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_scalar_to_matrix<<<blocks, TPB, 0, st>>>(src, dst, n);
}
void sxpl_launch_scalar_to_matrix_bwd(const uint16_t* dy, float* dx, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_scalar_to_matrix_bwd<<<blocks, TPB, 0, st>>>(dy, dx, n);
}
void sxpl_launch_slot_surprise(const uint16_t* p, uint16_t* s, int64_t B, int64_t M, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_slot_surprise<<<blocks, TPB, 0, st>>>(p, s, B, M);
}
void sxpl_launch_slot_surprise_bwd(const uint16_t* ds, const uint16_t* p, uint16_t* dp, int64_t B, int64_t M, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_slot_surprise_bwd<<<blocks, TPB, 0, st>>>(ds, p, dp, B, M);
}
void sxpl_launch_broadcast_col_scalar(const uint16_t* src, uint16_t* dst, int64_t B, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t tot = B * cols;
    int blocks = (int)min((int64_t)4096, (tot + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_broadcast_col_scalar<<<blocks, TPB, 0, st>>>(src, dst, B, cols);
}
void sxpl_launch_broadcast_col_scalar_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_broadcast_col_scalar_bwd<<<blocks, TPB, 0, st>>>(dy, dx, B, cols);
}
void sxpl_launch_broadcast_param_bwd(const uint16_t* dy, float* dw, int64_t rows, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (cols + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_broadcast_param_bwd<<<blocks, TPB, 0, st>>>(dy, dw, rows, cols);
}
void sxpl_launch_broadcast_rows_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t M, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t tot = B * cols;
    int blocks = (int)min((int64_t)4096, (tot + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_broadcast_rows_bwd<<<blocks, TPB, 0, st>>>(dy, dx, B, M, cols);
}
void sxpl_launch_add_bias(const uint16_t* x, const float* b, uint16_t* y, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t tot = M * N;
    int blocks = (int)min((int64_t)4096, (tot + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_add_bias<<<blocks, TPB, 0, st>>>(x, b, y, M, N);
}
__global__ void k_add_bf16_to_f32(const uint16_t* src, float* dst, int64_t n) {
    int64_t n4 = n >> 2;
    int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i4 < n4; i4 += stride) {
        const uint16_t* s_ptr = src + i4 * 4;
        uint32_t u0 = *(const uint32_t*)s_ptr;
        uint32_t u1 = *(const uint32_t*)(s_ptr + 2);
        float4 f4 = *(const float4*)(dst + i4 * 4);
        f4.x += __uint_as_float(u0 << 16);
        f4.y += __uint_as_float(u0 & 0xFFFF0000u);
        f4.z += __uint_as_float(u1 << 16);
        f4.w += __uint_as_float(u1 & 0xFFFF0000u);
        *(float4*)(dst + i4 * 4) = f4;
    }
    if (blockIdx.x == 0 && (int)threadIdx.x < (int)(n & 3)) {
        int64_t idx = n4 * 4 + threadIdx.x;
        dst[idx] += __uint_as_float((uint32_t)src[idx] << 16);
    }
}
void sxpl_launch_add_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n4 = n >> 2;
    int blocks = (int)((n4 + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 8192) blocks = 8192;
    k_add_bf16_to_f32<<<blocks, 256, 0, st>>>(src, dst, n);
}
void sxpl_launch_bias_bwd(const uint16_t* dy, float* db, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    dim3 block(32, 8);
    unsigned gx = (unsigned)((N + 31) / 32);
    unsigned gy = (unsigned)std::min<int64_t>(32, std::max<int64_t>(1, (M + 31) / 32));
    if (gx < 1) gx = 1;
    k_bias_bwd<<<dim3(gx, gy), block, 0, st>>>(dy, db, M, N);
}
void sxpl_launch_sum_cols(const uint16_t* x, uint16_t* out, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_sum_cols<<<(int)M, TPB, 0, st>>>(x, out, M, N);
}
void sxpl_launch_mul_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (M * N + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_mul_rows<<<blocks, TPB, 0, st>>>(a, b, out, M, N);
}
void sxpl_launch_mul_cols(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (M * N + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_mul_cols<<<blocks, TPB, 0, st>>>(a, b, out, M, N);
}
void sxpl_launch_sigmoid(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_sigmoid<<<blocks, TPB, 0, st>>>(x, y, n);
}
void sxpl_launch_sigmoid_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_sigmoid_bwd<<<blocks, TPB, 0, st>>>(dy, y, dx, n);
}
void sxpl_launch_silu(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_silu<<<blocks, TPB, 0, st>>>(x, y, n);
}
void sxpl_launch_silu_bwd(const uint16_t* dy, const uint16_t* x, uint16_t* dx, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_silu_bwd<<<blocks, TPB, 0, st>>>(dy, x, dx, n);
}
void sxpl_launch_softmax_rows(const uint16_t* x, uint16_t* y, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_softmax_rows<<<(int)M, TPB, 0, st>>>(x, y, M, N);
}
void sxpl_launch_softmax_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_softmax_bwd<<<(int)M, TPB, 0, st>>>(dy, y, dx, M, N);
}
void sxpl_launch_concat_last(const uint16_t* p0, const uint16_t* p1, const uint16_t* p2, const uint16_t* p3,
                             int n_t, int64_t c0, int64_t c1, int64_t c2, int64_t c3, int64_t M, uint16_t* out, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t tot = c0 + (n_t > 1 ? c1 : 0) + (n_t > 2 ? c2 : 0) + (n_t > 3 ? c3 : 0);
    int blocks = (int)min((int64_t)4096, (M * tot + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_concat_last<<<blocks, TPB, 0, st>>>(p0, p1, p2, p3, n_t, c0, c1, c2, c3, M, out);
}
void sxpl_launch_split_rows_copy(const uint16_t* src, int64_t src_stride, int64_t src_off, uint16_t* dst, int64_t M, int64_t cols, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (M * cols + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_split_rows_copy<<<blocks, TPB, 0, st>>>(src, src_stride, src_off, dst, M, cols);
}
void sxpl_launch_rmsnorm_fwd(const uint16_t* x, const float* w, uint16_t* y, float* rstd, int64_t M, int64_t N, float eps, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_rmsnorm_fwd<<<(int)M, TPB, 0, st>>>(x, w, y, rstd, M, N, eps);
}
void sxpl_launch_rmsnorm_rowsum(const uint16_t* dy, const uint16_t* x, const float* w, float* rowsum, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_rmsnorm_rowsum<<<(int)M, TPB, 0, st>>>(dy, x, w, rowsum, M, N);
}
void sxpl_launch_rmsnorm_dx_dw(const uint16_t* dy, const uint16_t* x, const float* w, const float* rstd, const float* rowsum,
                               uint16_t* dx, float* dw_accum, int64_t M, int64_t N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    dim3 grid((unsigned)((N + TPB - 1) / TPB), 256);
    k_rmsnorm_dx_dw<<<grid, TPB, 0, st>>>(dy, x, w, rstd, rowsum, dx, dw_accum, M, N);
}
void sxpl_launch_ce_loss_dlogits(const uint16_t* logits, const int32_t* targets, int32_t* pred, float* loss_sum,
                                 uint16_t* dlogits, int64_t M, int64_t V, float inv_count, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ce_loss_dlogits<<<(int)M, TPB, 0, st>>>(logits, targets, pred, loss_sum, dlogits, M, V, inv_count);
}
void sxpl_launch_embedding_fwd(const uint16_t* w, const int32_t* ids, uint16_t* out, int64_t M, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (M * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_embedding_fwd<<<blocks, TPB, 0, st>>>(w, ids, out, M, D);
}
void sxpl_launch_embedding_bwd(const uint16_t* d_emb, const int32_t* ids, float* dw, int64_t M, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (M * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_embedding_bwd<<<blocks, TPB, 0, st>>>(d_emb, ids, dw, M, D);
}
void sxpl_launch_dwconv_fwd(const uint16_t* x, const uint16_t* kw, const float* bias, uint16_t* out,
                            int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (B * T * C + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dwconv_fwd<<<blocks, TPB, 0, st>>>(x, kw, bias, out, B, T, C, Kw, dil);
}
void sxpl_launch_dwconv_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                           int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)8192, (B * T * C + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dwconv_dx<<<blocks, TPB, 0, st>>>(dy, kw, dx, B, T, C, Kw, dil);
}
void sxpl_launch_dwconv_dkw(const uint16_t* dy, const uint16_t* x, float* dkw, float* db,
                            int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    dim3 grid((unsigned)((C + TPB - 1) / TPB), 64);
    k_dwconv_dkw<<<grid, TPB, 0, st>>>(dy, x, dkw, db, B, T, C, Kw, dil);
}
void sxpl_launch_causal_scan_fwd(const uint16_t* lam, const uint16_t* u, uint16_t* m_out, int64_t B, int64_t T, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_causal_scan_fwd<<<blocks, TPB, 0, st>>>(lam, u, m_out, B, T, D);
}
void sxpl_launch_causal_scan_bwd(const uint16_t* d_m, const uint16_t* lam, const uint16_t* m_out, const uint16_t* u,
                                 uint16_t* d_lam, uint16_t* d_u, int64_t B, int64_t T, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_causal_scan_bwd_impl<<<blocks, TPB, 0, st>>>(d_m, lam, m_out, u, d_lam, d_u, B, T, D);
}
void sxpl_launch_gate_residual_fwd(const uint16_t* h, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                   uint16_t* out, int64_t M, int64_t D, float s, float rw, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t total = M * D;
    int blocks = (int)min((int64_t)4096, (total + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_gate_residual_fwd<<<blocks, TPB, 0, st>>>(h, mr, rdn, trpre, out, M, D, s, rw);
}
void sxpl_launch_gate_residual_bwd(const uint16_t* dout, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                   uint16_t* dmr, uint16_t* drdn, uint16_t* dtrpre,
                                   int64_t M, int64_t D, float s, float rw, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)(M > 0 ? M : 1);
    k_gate_residual_bwd<<<blocks, TPB, 0, st>>>(dout, mr, rdn, trpre, dmr, drdn, dtrpre, M, D, s, rw);
}
void sxpl_launch_delta_lerp_fwd(const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre, uint16_t* out, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_delta_lerp_fwd<<<blocks, TPB, 0, st>>>(h_old, h_k, pre, out, n);
}
void sxpl_launch_delta_lerp_bwd(const uint16_t* dout, const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre,
                                uint16_t* dh_old, uint16_t* dh_k, uint16_t* dpre, int64_t n, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_delta_lerp_bwd<<<blocks, TPB, 0, st>>>(dout, h_old, h_k, pre, dh_old, dh_k, dpre, n);
}
void sxpl_launch_curv_add_fwd(const uint16_t* curv, const uint16_t* w, const uint16_t* x, uint16_t* out,
                              int64_t E, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = E * D;
    int blocks = (int)min((int64_t)8192, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_curv_add_fwd<<<blocks, TPB, 0, st>>>(curv, w, x, out, (int)E, (int)D);
}
void sxpl_launch_curv_add_bwd(const uint16_t* dout, const uint16_t* curv, float* dw_acc,
                              int64_t E, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int tpb = 64;
    if (D > 64) tpb = 128;
    if (D > 128) tpb = 256;
    dim3 grid((unsigned)min((int64_t)256, E), (unsigned)((D + tpb - 1) / tpb));
    k_curv_add_bwd<<<grid, tpb, 0, st>>>(dout, curv, dw_acc, (int)E, (int)D);
}
void sxpl_launch_dual_update_fwd(const uint16_t* S_old, const uint16_t* F_old, const uint16_t* h_k, const uint16_t* pre,
                                 const float* v_split, const float* a_slow, const float* a_fast,
                                 uint16_t* outS, uint16_t* outF, int64_t M, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)(M > 0 ? M : 1);
    k_dual_update_fwd<<<blocks, 256, 0, st>>>(S_old, F_old, h_k, pre, v_split, a_slow, a_fast, outS, outF, (int)M, (int)D);
}
void sxpl_launch_dual_update_bwd(const uint16_t* gS, const uint16_t* gF,
                                 const uint16_t* S_old, const uint16_t* F_old, const uint16_t* h_k, const uint16_t* pre,
                                 const float* v_split, const float* a_slow, const float* a_fast,
                                 uint16_t* dS, uint16_t* dF, uint16_t* dhk, uint16_t* dpre,
                                 float* dw_v, float* dw_as, float* dw_af, int64_t M, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)512, M > 0 ? M : 1);
    k_dual_update_bwd<<<blocks, 256, 0, st>>>(gS, gF, S_old, F_old, h_k, pre, v_split, a_slow, a_fast,
                                              dS, dF, dhk, dpre, dw_v, dw_as, dw_af, (int)M, (int)D);
}
// E1 DAR: L = -lam_util * mean(p*util) + lam_cov * mean(p^2) + lam_budget * (mean_b(p^2) - 1/A)^2
// dL/dp = (-lam_util*util + 2*lam_cov*p + 4*lam_budget*(mean_b(p^2)-1/A)*p) / (B*N)
__global__ void k_dar_route_loss(const uint16_t* __restrict__ p, const uint16_t* __restrict__ util, int B, int N,
                                 float lam_util, float lam_cov, float lam_budget, float target_p2,
                                 float* __restrict__ loss_out, uint16_t* __restrict__ dp_out) {
    int b = blockIdx.x;
    __shared__ float sm[TPB], sp[TPB];
    float acc_lu = 0.f, acc_p2 = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int64_t idx = (int64_t)b * N + i;
        float pv = bf2f(p[idx]), uv = bf2f(util[idx]);
        acc_lu += pv * uv;
        acc_p2 += pv * pv;
    }
    sm[threadIdx.x] = acc_lu; sp[threadIdx.x] = acc_p2;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { sm[threadIdx.x] += sm[threadIdx.x + s]; sp[threadIdx.x] += sp[threadIdx.x + s]; }
        __syncthreads();
    }
    float diff = sp[0] - target_p2; // sum_i p_i^2; target 1/A
    if (threadIdx.x == 0) {
        float loss_b = -lam_util * (sm[0] / (float)N) + lam_cov * (sp[0] / (float)N) + lam_budget * diff * diff;
        atomicAdd(loss_out, loss_b / (float)B);
    }
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int64_t idx = (int64_t)b * N + i;
        float pv = bf2f(p[idx]), uv = bf2f(util[idx]);
        float dp = (-lam_util * uv + 2.f * lam_cov * pv) / (float)(B * N)
                   + 4.f * lam_budget * diff * pv / (float)B;
        dp_out[idx] = f2bf(dp);
    }
}
void sxpl_launch_dar_route_loss(const uint16_t* p, const uint16_t* util, int B, int N,
                                float lam_util, float lam_cov, float lam_budget, float target_p2,
                                float* loss_out, uint16_t* dp_out, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_dar_route_loss<<<B, TPB, 0, st>>>(p, util, B, N, lam_util, lam_cov, lam_budget, target_p2, loss_out, dp_out);
}
void sxpl_launch_stable_overflow_fwd(const uint16_t* H, float* loss_out, float* factor_out, int B, int64_t M, float r_max, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_stable_overflow_fwd<<<B, TPB, 0, st>>>(H, loss_out, factor_out, B, M, r_max);
}
void sxpl_launch_stable_overflow_bwd(const uint16_t* H, const float* factor, uint16_t* dH, int B, int64_t M, float gscale, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_stable_overflow_bwd<<<B, TPB, 0, st>>>(H, factor, dH, B, M, gscale);
}
void sxpl_launch_pair_cfd_loss(const uint16_t* logits, const int32_t* targets, int B, int S, int V,
                               int P_half, int slot, float margin, float gscale,
                               float* loss_out, uint16_t* dlogits, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_pair_cfd_loss<<<P_half, TPB, 0, st>>>(logits, targets, B, S, V, P_half, slot, margin, gscale, loss_out, dlogits);
}

// R2-CSMPS C: per-pair answer slots + L_cf (bidirectional logit margin) + L_sens (SLP readout L2 floor).
// L_sens applies only to the answer-position prediction projection r_t, never to all hidden states.
__global__ void k_pair_cf_sens_loss(const uint16_t* __restrict__ logits, const uint16_t* __restrict__ rt,
                                    const int32_t* __restrict__ targets, const int32_t* __restrict__ pair_slots,
                                    int B, int S, int V, int Ds, int P_half, float margin, float delta,
                                    float gscale_cf, float gscale_sens, float* __restrict__ loss_out,
                                    uint16_t* __restrict__ dlogits, uint16_t* __restrict__ dr) {
    __shared__ float sM[TPB], sS[TPB], sR[TPB];
    int p = blockIdx.x;
    if (p >= P_half) return;
    int slot = pair_slots[p];
    if (slot < 0 || slot >= S) return;
    int tid = threadIdx.x;
    const uint16_t* LA = logits + (int64_t)p * S * V + (int64_t)slot * V;
    const uint16_t* LB = logits + (int64_t)(p + B / 2) * S * V + (int64_t)slot * V;
    uint16_t* dLA = dlogits + (int64_t)p * S * V + (int64_t)slot * V;
    uint16_t* dLB = dlogits + (int64_t)(p + B / 2) * S * V + (int64_t)slot * V;
    int yA = targets[p * S + slot], yB = targets[(p + B / 2) * S + slot];

    float mxA = -1e30f, mxB = -1e30f, r2 = 0.f;
    const uint16_t* RA = rt + (int64_t)p * S * Ds + (int64_t)slot * Ds;
    const uint16_t* RB = rt + (int64_t)(p + B / 2) * S * Ds + (int64_t)slot * Ds;
    for (int v = tid; v < V; v += TPB) { mxA = fmaxf(mxA, bf2f(LA[v])); mxB = fmaxf(mxB, bf2f(LB[v])); }
    for (int d = tid; d < Ds; d += TPB) { float z = bf2f(RA[d]) - bf2f(RB[d]); r2 += z * z; }
    sM[tid] = mxA; sS[tid] = mxB; sR[tid] = r2;
    __syncthreads();
    for (int k = TPB / 2; k > 0; k >>= 1) {
        if (tid < k) { sM[tid] = fmaxf(sM[tid], sM[tid + k]); sS[tid] = fmaxf(sS[tid], sS[tid + k]); sR[tid] += sR[tid + k]; }
        __syncthreads();
    }
    mxA = sM[0]; mxB = sS[0];
    float dist = sqrtf(sR[0]);
    float sumA = 0.f, sumB = 0.f;
    for (int v = tid; v < V; v += TPB) { sumA += expf(bf2f(LA[v]) - mxA); sumB += expf(bf2f(LB[v]) - mxB); }
    sM[tid] = sumA; sS[tid] = sumB;
    __syncthreads();
    for (int k = TPB / 2; k > 0; k >>= 1) {
        if (tid < k) { sM[tid] += sM[tid + k]; sS[tid] += sS[tid + k]; }
        __syncthreads();
    }
    float lseA = mxA + logf(sM[0]), lseB = mxB + logf(sS[0]);
    float a_sens = (dist < delta) ? 1.f : 0.f;
    float d1 = 0.f, d2 = 0.f;
    if (yA >= 0 && yA < V && yB >= 0 && yB < V) {
        d1 = (bf2f(LA[yA]) - lseA) - (bf2f(LB[yA]) - lseB);
        d2 = (bf2f(LB[yB]) - lseB) - (bf2f(LA[yB]) - lseA);
    }
    float a1 = (yA >= 0 && yA < V && yB >= 0 && yB < V && d1 < margin) ? 1.f : 0.f;
    float a2 = (yA >= 0 && yA < V && yB >= 0 && yB < V && d2 < margin) ? 1.f : 0.f;
    if (tid == 0) {
        float lcf = (a1 * (margin - d1) + a2 * (margin - d2)) / (float)(2 * P_half);
        float lsens = gscale_sens > 0.f ? a_sens * (delta - dist) / (float)(2 * P_half) : 0.f;
        atomicAdd(loss_out, (gscale_cf > 0.f ? lcf : 0.f) + lsens);
    }
    for (int v = tid; v < V; v += TPB) {
        float pa = expf(bf2f(LA[v]) - lseA), pb = expf(bf2f(LB[v]) - lseB);
        float ia = (v == yA) ? 1.f : 0.f, ib = (v == yB) ? 1.f : 0.f;
        dLA[v] = f2bf(gscale_cf * (a1 * (pa - ia) + a2 * (ib - pa)));
        dLB[v] = f2bf(gscale_cf * (a1 * (ia - pb) + a2 * (pb - ib)));
    }
    float sf = (a_sens && dist > 1e-6f) ? (gscale_sens / (float)(2 * P_half) / dist) : 0.f;
    for (int d = tid; d < Ds; d += TPB) {
        float z = bf2f(RA[d]) - bf2f(RB[d]);
        dr[(int64_t)p * S * Ds + (int64_t)slot * Ds + d] = f2bf(sf * z);
        dr[(int64_t)(p + B / 2) * S * Ds + (int64_t)slot * Ds + d] = f2bf(-sf * z);
    }
}
void sxpl_launch_pair_cf_sens_loss(const uint16_t* logits, const uint16_t* rt, const int32_t* targets,
                                   const int32_t* pair_slots, int B, int S, int V, int Ds, int P_half,
                                   float margin, float delta, float gscale_cf, float gscale_sens,
                                   float* loss_out, uint16_t* dlogits, uint16_t* dr, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_pair_cf_sens_loss<<<P_half, TPB, 0, st>>>(logits, rt, targets, pair_slots, B, S, V, Ds, P_half,
                                               margin, delta, gscale_cf, gscale_sens, loss_out, dlogits, dr);
}

// N8/N9: GPU Top-K sampling. Single CTA, 256 threads.
// Phase 1: validity check + repetition penalty (over prompt+generated history when enabled) -> scratch_f32[V].
// Phase 2: iterative block-wide argmax for top_k candidates (ties resolved to lowest id).
// Phase 3: temperature softmax + inverse-CDF sampling with host-provided u01; only out_id[0] is copied D2H.
__global__ void k_topk_sample_bf16(const uint16_t* logits_bf16, float* scratch_f32, const int32_t* hist,
                                   int hist_len, float rep_pen, int rep_win, float temperature, int top_k,
                                   float u01, int32_t* out_id, int V, int32_t* dbg_id = nullptr, float* dbg_val = nullptr) {
    constexpr int NT = TPB;
    constexpr int NW = NT / 32;
    __shared__ float wmax[NW];
    __shared__ int widx[NW];
    __shared__ int top_id[256];
    __shared__ float top_val[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int h0 = (rep_win > 0 && hist_len > rep_win) ? (hist_len - rep_win) : 0;
    int hlen = hist_len - h0;
    // Phase 1: sanitize + repetition penalty
    for (int v = tid; v < V; v += NT) {
        float x = bf2f(logits_bf16[v]);
        if (!isfinite(x)) x = -1.0e30f;
        if (rep_pen > 0.f && hist && hlen > 0) {
            for (int hi = h0; hi < hist_len; ++hi) {
                if (hist[hi] == v) { x = (x > 0.f) ? (x / rep_pen) : (x * rep_pen); break; }
            }
        }
        scratch_f32[v] = x;
    }
    __syncthreads();
    int kk = top_k < 256 ? top_k : 256;
    if (kk < 1) kk = 1;
    for (int k = 0; k < kk; ++k) {
        float best_v = -1.0e31f;
        int best_i = V;
        for (int v = tid; v < V; v += NT) {
            float x = scratch_f32[v];
            if (x > best_v || (x == best_v && v < best_i)) { best_v = x; best_i = v; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffull, best_v, off);
            int oi = __shfl_down_sync(0xffffffffull, best_i, off);
            if ((ov > best_v) || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { wmax[warp] = best_v; widx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = -1.0e31f; int bi = V;
            for (int w = 0; w < NW; ++w) {
                if (wmax[w] > bv || (wmax[w] == bv && widx[w] < bi)) { bv = wmax[w]; bi = widx[w]; }
            }
            top_id[k] = bi; top_val[k] = bv;
            if (bi < V) scratch_f32[bi] = -1.0e31f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mx = top_val[0] / temperature;
        float sum = 0.0f;
        for (int k = 0; k < kk; ++k) sum += expf(top_val[k] / temperature - mx);
        float u = u01 * sum;
        float acc = 0.0f;
        int chosen = top_id[0];
        for (int k = 0; k < kk; ++k) {
            acc += expf(top_val[k] / temperature - mx);
            if (u <= acc) { chosen = top_id[k]; break; }
        }
        out_id[0] = chosen;
        if (dbg_id) { for (int k = 0; k < 8; ++k) { dbg_id[k] = top_id[k]; dbg_val[k] = top_val[k]; } }
    }
}
void sxpl_launch_topk_sample(const uint16_t* logits_bf16, float* scratch_f32, const int32_t* hist,
                             int hist_len, float rep_pen, int rep_win, float temperature, int top_k,
                             float u01, int32_t* out_id, int V, hipStream_t st,
                             int32_t* dbg_id, float* dbg_val) {
    SXPL_LAUNCH_TICK();
    k_topk_sample_bf16<<<1, TPB, 0, st>>>(logits_bf16, scratch_f32, hist, hist_len, rep_pen, rep_win,
                                          temperature, top_k, u01, out_id, V, dbg_id, dbg_val);
}

// ---- N5 Event Encoder Carry State ----
__global__ void k_dwconv_carry_fwd(const uint16_t* x, const uint16_t* kw, const float* bias,
                                   const uint16_t* tail_in, uint16_t* out, uint16_t* tail_out,
                                   int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t total = C * B * T * D;
    int tw = (Kw - 1) * dil;
    for (; idx < total; idx += stride) {
        int64_t d = idx % D;
        int64_t tmp = idx / D;
        int64_t t = tmp % T; tmp /= T;
        int64_t b = tmp % B; int64_t c = tmp / B;
        float acc = bias[d];
        for (int j = 0; j < Kw; ++j) {
            int64_t ti = t - (int64_t)(Kw - 1 - j) * dil;
            float xv;
            if (ti >= 0) xv = bf2f(x[((c * B + b) * T + ti) * D + d]);
            else if (c > 0 && ti >= -tw) xv = bf2f(x[(((c - 1) * B + b) * T + (T + ti)) * D + d]);
            else xv = (c == 0 && ti >= -tw) ? bf2f(tail_in[(b * tw + (ti + tw)) * D + d]) : 0.f;
            acc += bf2f(kw[d * Kw + j]) * xv;
        }
        out[idx] = f2bf(acc);
    }
    int64_t tail_total = B * tw * D;
    if (blockIdx.x == 0) {
        for (int64_t i = threadIdx.x; i < tail_total; i += blockDim.x) {
            int64_t d = i % D;
            int64_t tmp = i / D;
            int64_t j = tmp % tw; int64_t b = tmp / tw;
            int64_t ti = T - tw + j;
            uint16_t v = (ti >= 0) ? x[(((C - 1) * B + b) * T + ti) * D + d]
                                   : tail_in[(b * tw + (ti + tw)) * D + d];
            tail_out[i] = v;
        }
    }
}
__global__ void k_dwconv_carry_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                                  int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t total = C * B * T * D;
    for (; idx < total; idx += stride) {
        int64_t d = idx % D;
        int64_t tmp = idx / D;
        int64_t t = tmp % T; tmp /= T;
        int64_t b = tmp % B; int64_t c = tmp / B;
        float acc = 0.f;
        for (int j = 0; j < Kw; ++j) {
            int64_t tj = t + (int64_t)(Kw - 1 - j) * dil;
            if (tj < T) acc += bf2f(kw[d * Kw + j]) * bf2f(dy[((c * B + b) * T + tj) * D + d]);
        }
        dx[idx] = f2bf(acc);
    }
}
__global__ void k_dwconv_carry_dkw(const uint16_t* dy, const uint16_t* x, const uint16_t* tail_in,
                                   float* dkw, float* db, int64_t C, int64_t B, int64_t T, int64_t D,
                                   int Kw, int dil) {
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int nb = gridDim.y;
    int64_t rows = C * B * T;
    int64_t rpb = (rows + nb - 1) / nb;
    int64_t r0 = (int64_t)blockIdx.y * rpb;
    int64_t r1 = min(rows, r0 + rpb);
    int tw = (Kw - 1) * dil;
    float acc_kw[16];
    for (int j = 0; j < 16; ++j) acc_kw[j] = 0.f;
    float acc_b = 0.f;
    for (int64_t r = r0; r < r1; ++r) {
        int64_t tmp = r / T; int64_t t = r % T;
        int64_t b = tmp % B; int64_t c = tmp / B;
        float dyv = bf2f(dy[r * D + d]);
        acc_b += dyv;
        for (int j = 0; j < Kw; ++j) {
            int64_t ti = t - (int64_t)(Kw - 1 - j) * dil;
            float xv;
            if (ti >= 0) xv = bf2f(x[r * D - t * D + ti * D + d]);
            else if (c > 0 && ti >= -tw) xv = bf2f(x[(((c - 1) * B + b) * T + (T + ti)) * D + d]);
            else xv = (c == 0 && ti >= -tw) ? bf2f(tail_in[(b * tw + (ti + tw)) * D + d]) : 0.f;
            acc_kw[j] += dyv * xv;
        }
    }
    for (int j = 0; j < Kw; ++j) atomicAdd(&dkw[d * Kw + j], acc_kw[j]);
    atomicAdd(&db[d], acc_b);
}
__global__ void k_causal_scan_carry_fwd(const uint16_t* lam, const uint16_t* u, const float* m_init,
                                        uint16_t* m_out, float* m_final,
                                        int64_t C, int64_t B, int64_t T, int64_t D) {
    int64_t bd = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t BD = B * D;
    for (; bd < BD; bd += stride) {
        int64_t b = bd / D, d = bd % D;
        float m = m_init[bd];
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                int64_t idx = ((c * B + b) * T + t) * D + d;
                float l = bf2f(lam[idx]);
                m = l * m + (1.0f - l) * bf2f(u[idx]);
                m_out[idx] = f2bf(m);
            }
        }
        m_final[bd] = m;
    }
}
__global__ void k_causal_scan_carry_bwd(const uint16_t* d_m, const uint16_t* lam, const uint16_t* u,
                                        const float* m_init, uint16_t* d_lam, uint16_t* d_u,
                                        float* d_m_init, int64_t C, int64_t B, int64_t T, int64_t D) {
    int64_t bd = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t BD = B * D;
    for (; bd < BD; bd += stride) {
        int64_t b = bd / D, d = bd % D;
        float m = m_init[bd];
        float dm_next = 0.f;
        for (int64_t c = C - 1; c >= 0; --c) {
            m = m_init[bd];
            for (int64_t cc = 0; cc < c; ++cc) {
                for (int64_t t = 0; t < T; ++t) {
                    int64_t idx = ((cc * B + b) * T + t) * D + d;
                    float l = bf2f(lam[idx]);
                    m = l * m + (1.0f - l) * bf2f(u[idx]);
                }
            }
            float mp[64];
            for (int64_t t = 0; t < T && t < 64; ++t) {
                int64_t idx = ((c * B + b) * T + t) * D + d;
                mp[t] = m;
                float l = bf2f(lam[idx]);
                m = l * m + (1.0f - l) * bf2f(u[idx]);
            }
            for (int64_t t = T - 1; t >= 0; --t) {
                int64_t idx = ((c * B + b) * T + t) * D + d;
                float l = bf2f(lam[idx]), uv = bf2f(u[idx]);
                float dm_t = bf2f(d_m[idx]) + dm_next;
                float m_prev = (t > 0 && t < 64) ? mp[t] : 0.f;
                if (d_u) d_u[idx] = f2bf(dm_t * (1.0f - l));
                if (d_lam) d_lam[idx] = f2bf(dm_t * (m_prev - uv));
                dm_next = dm_t * l;
            }
        }
        // B4 FIX: propagate carry gradient back to m_init instead of detaching.
        if (d_m_init) d_m_init[bd] = dm_next;
    }
}
void sxpl_launch_dwconv_carry_fwd(const uint16_t* x, const uint16_t* kw, const float* bias,
                                  const uint16_t* tail_in, uint16_t* out, uint16_t* tail_out,
                                  int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = C * B * T * D;
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dwconv_carry_fwd<<<blocks, TPB, 0, st>>>(x, kw, bias, tail_in, out, tail_out, C, B, T, D, Kw, dil);
}
void sxpl_launch_dwconv_carry_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                                 int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = C * B * T * D;
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dwconv_carry_dx<<<blocks, TPB, 0, st>>>(dy, kw, dx, C, B, T, D, Kw, dil);
}
void sxpl_launch_dwconv_carry_dkw(const uint16_t* dy, const uint16_t* x, const uint16_t* tail_in,
                                  float* dkw, float* db, int64_t C, int64_t B, int64_t T, int64_t D,
                                  int Kw, int dil, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t nb = C * B; if (nb > 256) nb = 256;
    dim3 grid((unsigned)((D + TPB - 1) / TPB), (unsigned)nb);
    k_dwconv_carry_dkw<<<grid, TPB, 0, st>>>(dy, x, tail_in, dkw, db, C, B, T, D, Kw, dil);
}
void sxpl_launch_causal_scan_carry_fwd(const uint16_t* lam, const uint16_t* u, const float* m_init,
                                       uint16_t* m_out, float* m_final,
                                       int64_t C, int64_t B, int64_t T, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_causal_scan_carry_fwd<<<blocks, TPB, 0, st>>>(lam, u, m_init, m_out, m_final, C, B, T, D);
}
void sxpl_launch_causal_scan_carry_bwd(const uint16_t* d_m, const uint16_t* lam, const uint16_t* u,
                                       const float* m_init, uint16_t* d_lam, uint16_t* d_u, float* d_m_init,
                                       int64_t C, int64_t B, int64_t T, int64_t D, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (B * D + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_causal_scan_carry_bwd<<<blocks, TPB, 0, st>>>(d_m, lam, u, m_init, d_lam, d_u, d_m_init, C, B, T, D);
}
// SXPL-DFR: add 4 option-column decision increments to full logits without a [B*S,4,V] GEMM.
__global__ void k_dfr_option_add_fwd(const uint16_t* __restrict__ logits,
                                     const uint16_t* __restrict__ f4,
                                     uint16_t* __restrict__ out,
                                     int64_t M, int V, int o0, int o1, int o2, int o3) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < M * V; i += stride) {
        int64_t r = i / V, c = i % V;
        float v = bf2f(logits[i]);
        if (c == o0) v += bf2f(f4[r * 4 + 0]);
        else if (c == o1) v += bf2f(f4[r * 4 + 1]);
        else if (c == o2) v += bf2f(f4[r * 4 + 2]);
        else if (c == o3) v += bf2f(f4[r * 4 + 3]);
        out[i] = f2bf(v);
    }
}
__global__ void k_dfr_option_bwd(const uint16_t* __restrict__ dout,
                                 uint16_t* __restrict__ df4,
                                 int64_t M, int V, int o0, int o1, int o2, int o3) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    df4[r * 4 + 0] = dout[r * V + o0];
    df4[r * 4 + 1] = dout[r * V + o1];
    df4[r * 4 + 2] = dout[r * V + o2];
    df4[r * 4 + 3] = dout[r * V + o3];
}
void sxpl_launch_dfr_option_add(const uint16_t* logits, const uint16_t* f4, uint16_t* out,
                                int64_t M, int V, int o0, int o1, int o2, int o3, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = M * V;
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dfr_option_add_fwd<<<blocks, TPB, 0, st>>>(logits, f4, out, M, V, o0, o1, o2, o3);
}
void sxpl_launch_dfr_option_bwd(const uint16_t* dout, uint16_t* df4,
                                int64_t M, int V, int o0, int o1, int o2, int o3, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)((M + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dfr_option_bwd<<<blocks, TPB, 0, st>>>(dout, df4, M, V, o0, o1, o2, o3);
}
// SXPL-DFR context-fact candidate branch: scatter fact-option compatibility increments
// onto the tokens that actually appear in the context (the answer vocabulary for open
// factual QA), complementing the A/B/C/D option branch used for MCQ.
__global__ void k_dfr_ctx_add_fwd(const uint16_t* __restrict__ logits,
                                  const uint16_t* __restrict__ fctx,
                                  const int32_t* __restrict__ ctx_ids,
                                  uint16_t* __restrict__ out,
                                  int B, int S_q, int V, int S_ids) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < (int64_t)B * S_q * V; i += stride) {
        int b = (int)(i / ((int64_t)S_q * V));
        int64_t rem = i % ((int64_t)S_q * V);
        int j = (int)(rem / V), c = (int)(rem % V);
        float v = bf2f(logits[i]);
        const int32_t* ids = ctx_ids + (int64_t)b * S_ids;
        for (int k = 0; k < S_ids; ++k) {
            if (ids[k] == c) { v += bf2f(fctx[((int64_t)b * S_q + j) * S_ids + k]); }
        }
        out[i] = f2bf(v);
    }
}
__global__ void k_dfr_ctx_bwd(const uint16_t* __restrict__ dout,
                              const int32_t* __restrict__ ctx_ids,
                              uint16_t* __restrict__ dfctx,
                              int B, int S_q, int V, int S_ids) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * S_q * S_ids;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int b = (int)(i / ((int64_t)S_q * S_ids));
        int64_t rem = i % ((int64_t)S_q * S_ids);
        int j = (int)(rem / S_ids), k = (int)(rem % S_ids);
        int32_t tok = ctx_ids[(int64_t)b * S_ids + k];
        dfctx[i] = (tok >= 0 && tok < V) ? dout[((int64_t)b * S_q + j) * V + tok] : 0;
    }
}
void sxpl_launch_dfr_ctx_add(const uint16_t* logits, const uint16_t* fctx, const int32_t* ctx_ids,
                             uint16_t* out, int B, int S_q, int V, int S_ids, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * S_q * V;
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dfr_ctx_add_fwd<<<blocks, TPB, 0, st>>>(logits, fctx, ctx_ids, out, B, S_q, V, S_ids);
}
void sxpl_launch_dfr_ctx_bwd(const uint16_t* dout, const int32_t* ctx_ids, uint16_t* dfctx,
                             int B, int S_q, int V, int S_ids, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * S_q * S_ids;
    int blocks = (int)min((int64_t)4096, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_dfr_ctx_bwd<<<blocks, TPB, 0, st>>>(dout, ctx_ids, dfctx, B, S_q, V, S_ids);
}
} // extern "C"

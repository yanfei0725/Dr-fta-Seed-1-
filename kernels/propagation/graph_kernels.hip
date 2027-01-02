#include "kernels/kutil.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdexcept>

namespace {
constexpr int TPB = 256;

__device__ __forceinline__ bool score_before(float s1, int i1, float s2, int i2) {
    if (s1 != s2) return s1 > s2;
    return i1 < i2;
}

// Exact top-A active node indices per batch (no sorting of scores approximated; deterministic tie-break)
__global__ void k_age_select_active(const uint16_t* scores, int32_t* active_idx, int B, int N, int A, int N_pow2) {
    __shared__ float sscore[2048];
    __shared__ int sidx[2048];
    int b = blockIdx.x;
    const uint16_t* sb = scores + (int64_t)b * N;
    for (int i = threadIdx.x; i < N_pow2; i += TPB) {
        if (i < N) { sscore[i] = bf2f(sb[i]); sidx[i] = i; }
        else { sscore[i] = -1e30f; sidx[i] = N + i; }
    }
    __syncthreads();
    for (int k = 2; k <= N_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N_pow2; i += TPB) {
                int l = i ^ j;
                if (l > i) {
                    bool dir_desc = ((i & k) == 0);
                    float si = sscore[i], sl = sscore[l];
                    int ii = sidx[i], il = sidx[l];
                    bool l_before_i = score_before(sl, il, si, ii);
                    // For dir_desc we want descending order (l_before_i means l should precede i -> swap so l comes to i)
                    bool do_swap = (dir_desc && l_before_i) || (!dir_desc && !l_before_i);
                    if (do_swap) {
                        sscore[i] = sl; sscore[l] = si;
                        sidx[i] = il; sidx[l] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < A; i += TPB) active_idx[b * A + i] = sidx[i];
}

__global__ void k_gather_nodes(const uint16_t* full, const int32_t* idx, uint16_t* out, int B, int N, int M, int Ds) {
    int64_t total = (int64_t)B * M * Ds;
    int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * TPB;
    for (; i < total; i += stride) {
        int d = (int)(i % Ds);
        int64_t t2 = i / Ds;
        int m = (int)(t2 % M);
        int b = (int)(t2 / M);
        int g = idx[b * M + m];
        out[i] = full[((int64_t)b * N + g) * Ds + d];
    }
}
__global__ void k_scatter_set_nodes(uint16_t* full, const int32_t* idx, const uint16_t* vals, int B, int N, int M, int Ds) {
    int64_t total = (int64_t)B * M * Ds;
    int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * TPB;
    for (; i < total; i += stride) {
        int d = (int)(i % Ds);
        int64_t t2 = i / Ds;
        int m = (int)(t2 % M);
        int b = (int)(t2 / M);
        int g = idx[b * M + m];
        full[((int64_t)b * N + g) * Ds + d] = vals[i];
    }
}

// Top-K min over shared sc[0..n_items-1] returning ids[out_slot], K <= n_items. Block size must be 64.
__device__ __forceinline__ void topk_min_64(float* sc, int* ids, int n_items, int K, int32_t* out_k, int offset_out) {
    __shared__ float s_tv[64];
    __shared__ int   s_tid[64];
    __shared__ int   s_ts[64];
    for (int it = 0; it < K; ++it) {
        float lv = 1e30f; int lid = 0x7fffffff, ls = 0;
        for (int i = threadIdx.x; i < n_items; i += 64) {
            float v = sc[i]; int id = ids[i];
            if (v < lv || (v == lv && id < lid)) { lv = v; lid = id; ls = i; }
        }
        s_tv[threadIdx.x] = lv; s_tid[threadIdx.x] = lid; s_ts[threadIdx.x] = ls;
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = 1e30f; int bid = 0x7fffffff, bs = 0;
            for (int t = 0; t < 64; ++t) {
                float v = s_tv[t]; int id = s_tid[t];
                if (v < bv || (v == bv && id < bid)) { bv = v; bid = id; bs = s_ts[t]; }
            }
            out_k[offset_out + it] = bid;
            sc[bs] = 1e30f; // mark used slot
        }
        __syncthreads();
    }
}

__global__ void k_ast_select_neighbors(const uint16_t* pos, const uint16_t* es, const uint16_t* xq, const int32_t* act_idx,
                                       const int32_t* cand_s, const int32_t* cand_x, int B, int A, int N,
                                       int k_g, int k_s, int k_x, int cand_s_w, int cand_x_w, int32_t* nbr_out) {
    __shared__ float sc[2048];
    __shared__ int   ids[2048];
    int idx = blockIdx.x;
    if (idx >= B * A) return;
    int b = idx / A;
    int gid_a = act_idx[idx];
    int K = k_g + k_s + k_x;
    int32_t* out_row = nbr_out + (int64_t)idx * K;

    const uint16_t* pa = pos + ((int64_t)b * N + gid_a) * 3;
    float ax0 = bf2f(pa[0]), ax1 = bf2f(pa[1]), ax2 = bf2f(pa[2]);
    for (int n = threadIdx.x; n < N; n += 64) {
        const uint16_t* pn = pos + ((int64_t)b * N + n) * 3;
        float dx0 = ax0 - bf2f(pn[0]), dx1 = ax1 - bf2f(pn[1]), dx2 = ax2 - bf2f(pn[2]);
        sc[n] = (n == gid_a) ? 1e30f : (dx0*dx0 + dx1*dx1 + dx2*dx2);
        ids[n] = n;
    }
    __syncthreads();
    topk_min_64(sc, ids, N, k_g, out_row, 0);
    __syncthreads();

    const uint16_t* esa = es + ((int64_t)b * N + gid_a) * 32;
    for (int c = threadIdx.x; c < cand_s_w; c += 64) {
        int gn = cand_s[gid_a * cand_s_w + c];
        const uint16_t* esn = es + ((int64_t)b * N + gn) * 32;
        float s = 0.f;
        for (int d = 0; d < 32; ++d) s += bf2f(esa[d]) * bf2f(esn[d]);
        sc[c] = (gn == gid_a) ? 1e30f : -s;
        ids[c] = gn;
    }
    __syncthreads();
    topk_min_64(sc, ids, cand_s_w, k_s, out_row, k_g);
    __syncthreads();

    const uint16_t* xqa = xq + ((int64_t)b * N + gid_a) * 64;
    for (int c = threadIdx.x; c < cand_x_w; c += 64) {
        int gn = cand_x[gid_a * cand_x_w + c];
        const uint16_t* xqn = xq + ((int64_t)b * N + gn) * 64;
        float s = 0.f;
        for (int d = 0; d < 64; ++d) s += bf2f(xqa[d]) * bf2f(xqn[d]);
        sc[c] = (gn == gid_a) ? 1e30f : -s;
        ids[c] = gn;
    }
    __syncthreads();
    topk_min_64(sc, ids, cand_x_w, k_x, out_row, k_g + k_s);
}

__global__ void k_ast_edge_feat_impl(const int32_t* nbr_idx, const int32_t* act_idx, const uint16_t* pos, const uint16_t* z,
                                     const uint16_t* es, const uint16_t* xq, int B, int A, int N, int K, int k_g, int k_s,
                                     uint16_t* edge_feat) {
    int64_t e = (int64_t)blockIdx.x * TPB + threadIdx.x;
    int64_t total = (int64_t)B * A * K;
    if (e >= total) return;
    int ba = (int)(e / K);
    int k = (int)(e % K);
    int b = ba / A;
    int gi = act_idx[ba];
    int gj = nbr_idx[e];

    const uint16_t* pi = pos + ((int64_t)b * N + gi) * 3;
    const uint16_t* pj = pos + ((int64_t)b * N + gj) * 3;
    float x0 = bf2f(pi[0]), x1 = bf2f(pi[1]), x2 = bf2f(pi[2]);
    float y0 = bf2f(pj[0]), y1 = bf2f(pj[1]), y2 = bf2f(pj[2]);
    float dot = x0*y0 + x1*y1 + x2*y2;
    float ni = sqrtf(x0*x0 + x1*x1 + x2*x2) + 1e-8f;
    float nj = sqrtf(y0*y0 + y1*y1 + y2*y2) + 1e-8f;
    float cs = fminf(fmaxf(dot / (ni * nj), -1.0f), 1.0f);
    float dM = acosf(cs);

    const uint16_t* zi = z + ((int64_t)b * N + gi) * 4;
    const uint16_t* zj = z + ((int64_t)b * N + gj) * 4;
    float d2z = 1e-6f;
    float zv_i[4], zv_j[4];
    for (int c = 0; c < 4; ++c) {
        zv_i[c] = bf2f(zi[c]); zv_j[c] = bf2f(zj[c]);
        float dz = zv_i[c] - zv_j[c]; d2z += dz * dz;
    }
    float dZ = sqrtf(d2z);

    const uint16_t* ei = es + ((int64_t)b * N + gi) * 32;
    const uint16_t* ej = es + ((int64_t)b * N + gj) * 32;
    float r = 0.f;
    for (int d = 0; d < 32; ++d) r += bf2f(ei[d]) * bf2f(ej[d]);
    r *= (1.0f / 32.0f);

    const uint16_t* qi = xq + ((int64_t)b * N + gi) * 64;
    const uint16_t* qj = xq + ((int64_t)b * N + gj) * 64;
    float cx = 0.f;
    for (int d = 0; d < 64; ++d) cx += bf2f(qi[d]) * bf2f(qj[d]);
    cx *= (1.0f / 8.0f);

    uint16_t* o = edge_feat + e * 16;
    o[0] = f2bf(dM); o[1] = f2bf(dZ); o[2] = f2bf(r); o[3] = f2bf(cx);
    o[4] = f2bf(k < k_g ? 1.0f : 0.0f);
    o[5] = f2bf((k >= k_g && k < k_g + k_s) ? 1.0f : 0.0f);
    o[6] = f2bf(k >= k_g + k_s ? 1.0f : 0.0f);
    o[7] = f2bf(1.0f);
    for (int c = 0; c < 4; ++c) { o[8 + c] = f2bf(zv_i[c]); o[12 + c] = f2bf(zv_j[c]); }
}

__global__ void k_ast_csr_count(const int32_t* nbr_idx, int total_edges, int A_K, int N, int32_t* rev_off) {
    int e = blockIdx.x * TPB + threadIdx.x;
    if (e >= total_edges) return;
    int b = e / A_K;
    int g = nbr_idx[e];
    atomicAdd(&rev_off[b * (N + 1) + g + 1], 1);
}

__global__ void k_ast_csr_scan_copy(int B, int N, int A_K, int32_t* rev_off, int32_t* cursor) {
    __shared__ int s0[2048];
    __shared__ int s1[2048];
    __shared__ int scnt[2048];
    int b = blockIdx.x;
    int32_t* ro = rev_off + b * (N + 1);
    int32_t* cu = cursor + b * N;
    for (int i = threadIdx.x; i < N; i += TPB) { s0[i] = ro[i + 1]; scnt[i] = ro[i + 1]; }
    __syncthreads();
    int *src = s0, *dst = s1;
    for (int offset = 1; offset < N; offset <<= 1) {
        for (int i = threadIdx.x; i < N; i += TPB) {
            dst[i] = (i >= offset) ? (src[i] + src[i - offset]) : src[i];
        }
        __syncthreads();
        int* tmp = src; src = dst; dst = tmp;
        __syncthreads();
    }
    for (int i = threadIdx.x; i < N; i += TPB) {
        int excl = src[i] - scnt[i];
        ro[i] = excl;
        cu[i] = excl;
    }
    __syncthreads();
    if (threadIdx.x == 0) ro[N] = A_K;
}

__global__ void k_ast_csr_fill(const int32_t* nbr_idx, int B, int A_K, int N, int32_t* cursor_mut, int32_t* rev_edges) {
    int total = B * A_K;
    int e = blockIdx.x * TPB + threadIdx.x;
    if (e >= total) return;
    int b = e / A_K;
    int g = nbr_idx[e];
    int p = atomicAdd(&cursor_mut[b * N + g], 1);
    rev_edges[b * A_K + p] = e; // global flat edge id b*A*K + a*K + k
}

__global__ void k_ast_edge_feat_bwd_i(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                      const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                      int B, int A, int N, int K, int k_g, int k_s,
                                      float* dpos, float* dz, float* des, float* dxq) {
    // CTA per (b, a) with 103 active threads (each owns 1 component); idx b,a distinct -> non-atomic accumulation safe
    int ba = blockIdx.x;
    if (ba >= B * A) return;
    int tid = threadIdx.x;
    if (tid >= 103) return;
    int b = ba / A;
    int gi = act_idx[ba];

    float xi0 = bf2f(pos[((int64_t)b * N + gi) * 3 + 0]);
    float xi1 = bf2f(pos[((int64_t)b * N + gi) * 3 + 1]);
    float xi2 = bf2f(pos[((int64_t)b * N + gi) * 3 + 2]);
    float ni = sqrtf(xi0*xi0 + xi1*xi1 + xi2*xi2) + 1e-8f;

    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        int e = ba * K + k;
        const uint16_t* dfe = d_edge_feat + (int64_t)e * 16;
        int gj = nbr_idx[e];
        if (tid < 3) {
            float df0 = bf2f(dfe[0]);
            const uint16_t* pj = pos + ((int64_t)b * N + gj) * 3;
            float xj0 = bf2f(pj[0]), xj1 = bf2f(pj[1]), xj2 = bf2f(pj[2]);
            float nj = sqrtf(xj0*xj0 + xj1*xj1 + xj2*xj2) + 1e-8f;
            float cs = fminf(fmaxf((xi0*xj0 + xi1*xj1 + xi2*xj2) / (ni * nj), -0.9999f), 0.9999f);
            float inv_s = -rsqrtf(fmaxf(1.0f - cs*cs, 1e-4f));
            float xc = (tid == 0 ? xi0 : (tid == 1 ? xi1 : xi2));
            float yc = (tid == 0 ? xj0 : (tid == 1 ? xj1 : xj2));
            acc += df0 * inv_s * (yc - cs * xc) / (ni * nj);
        } else if (tid < 7) {
            int c = tid - 3;
            float df1 = bf2f(dfe[1]);
            float dfz = bf2f(dfe[8 + c]); // f[8+c] = z_i[c]
            float zi = bf2f(z[((int64_t)b * N + gi) * 4 + c]);
            float zj = bf2f(z[((int64_t)b * N + gj) * 4 + c]);
            // d_Z = sqrt(sum (zi-zj)^2 + 1e-6): read d_Z from forward edge_feat? recompute sqrt:
            float dZ = sqrtf((zi - zj)*(zi - zj) + 1e-6f); // approx per-dim? need sum over 4 dims -> compute sum below
            // compute exact dZ by summing all 4
            float s = 1e-6f;
            for (int cc = 0; cc < 4; ++cc) {
                float a1 = bf2f(z[((int64_t)b * N + gi) * 4 + cc]) - bf2f(z[((int64_t)b * N + gj) * 4 + cc]);
                s += a1 * a1;
            }
            dZ = sqrtf(s);
            acc += df1 * ((zi - zj) / dZ) + dfz;
        } else if (tid < 39) {
            int c = tid - 7;
            float df2 = bf2f(dfe[2]);
            float esj = bf2f(es[((int64_t)b * N + gj) * 32 + c]);
            acc += df2 * esj * (1.0f / 32.0f);
        } else {
            int c = tid - 39;
            float df3 = bf2f(dfe[3]);
            float xqj = bf2f(xq[((int64_t)b * N + gj) * 64 + c]);
            acc += df3 * xqj * (1.0f / 8.0f);
        }
    }
    if (tid < 3) dpos[((int64_t)b * N + gi) * 3 + tid] += acc;
    else if (tid < 7) dz[((int64_t)b * N + gi) * 4 + (tid - 3)] += acc;
    else if (tid < 39) des[((int64_t)b * N + gi) * 32 + (tid - 7)] += acc;
    else dxq[((int64_t)b * N + gi) * 64 + (tid - 39)] += acc;
}

__global__ void k_ast_edge_feat_bwd_j(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                      const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                      const int32_t* rev_off, const int32_t* rev_edges,
                                      int B, int A, int N, int K, int k_g, int k_s,
                                      float* dpos, float* dz, float* des, float* dxq) {
    // CTA per (b, target node g): thread tid < 103 owns component; loops incoming edges via rev_edges CSR (zero atomics)
    int bn = blockIdx.x;
    if (bn >= B * N) return;
    int tid = threadIdx.x;
    if (tid >= 103) return;
    int b = bn / N;
    int g = bn % N;
    int AK = A * K;
    int p0 = rev_off[b * (N + 1) + g];
    int p1 = rev_off[b * (N + 1) + g + 1];

    float xj0 = bf2f(pos[((int64_t)b * N + g) * 3 + 0]);
    float xj1 = bf2f(pos[((int64_t)b * N + g) * 3 + 1]);
    float xj2 = bf2f(pos[((int64_t)b * N + g) * 3 + 2]);
    float nj = sqrtf(xj0*xj0 + xj1*xj1 + xj2*xj2) + 1e-8f;
    float zg = (tid >= 3 && tid < 7) ? bf2f(z[((int64_t)b * N + g) * 4 + (tid - 3)]) : 0.f;

    float acc = 0.f;
    for (int p = p0; p < p1; ++p) {
        int e = rev_edges[b * AK + p];
        int ba = e / K;
        const uint16_t* dfe = d_edge_feat + (int64_t)e * 16;
        int gi = act_idx[ba];
        if (tid < 3) {
            float df0 = bf2f(dfe[0]);
            const uint16_t* pi = pos + ((int64_t)b * N + gi) * 3;
            float xi0 = bf2f(pi[0]), xi1 = bf2f(pi[1]), xi2 = bf2f(pi[2]);
            float ni = sqrtf(xi0*xi0 + xi1*xi1 + xi2*xi2) + 1e-8f;
            float cs = fminf(fmaxf((xi0*xj0 + xi1*xj1 + xi2*xj2) / (ni * nj), -0.9999f), 0.9999f);
            float inv_s = -rsqrtf(fmaxf(1.0f - cs*cs, 1e-4f));
            float xc = (tid == 0 ? xi0 : (tid == 1 ? xi1 : xi2));
            float yc = (tid == 0 ? xj0 : (tid == 1 ? xj1 : xj2));
            acc += df0 * inv_s * (xc - cs * yc) / (ni * nj);
        } else if (tid < 7) {
            int c = tid - 3;
            float df1 = bf2f(dfe[1]);
            float dfz = bf2f(dfe[12 + c]); // f[12+c] = z_j[c]
            float s = 1e-6f;
            for (int cc = 0; cc < 4; ++cc) {
                float a1 = bf2f(z[((int64_t)b * N + gi) * 4 + cc]) - bf2f(z[((int64_t)b * N + g) * 4 + cc]);
                s += a1 * a1;
            }
            float dZ = sqrtf(s);
            float zi = bf2f(z[((int64_t)b * N + gi) * 4 + c]);
            acc += df1 * ((zg - zi) / dZ) + dfz;
        } else if (tid < 39) {
            int c = tid - 7;
            float df2 = bf2f(dfe[2]);
            float esi = bf2f(es[((int64_t)b * N + gi) * 32 + c]);
            acc += df2 * esi * (1.0f / 32.0f);
        } else {
            int c = tid - 39;
            float df3 = bf2f(dfe[3]);
            float xqi = bf2f(xq[((int64_t)b * N + gi) * 64 + c]);
            acc += df3 * xqi * (1.0f / 8.0f);
        }
    }
    if (tid < 3) dpos[((int64_t)b * N + g) * 3 + tid] += acc;
    else if (tid < 7) dz[((int64_t)b * N + g) * 4 + (tid - 3)] += acc;
    else if (tid < 39) des[((int64_t)b * N + g) * 32 + (tid - 7)] += acc;
    else dxq[((int64_t)b * N + g) * 64 + (tid - 39)] += acc;
}

__global__ void k_ast_agg_fwd(const uint16_t* h_all, const int32_t* nbr_idx, const uint16_t* w_edge, const uint16_t* w_rel,
                              const uint16_t* d_rel, uint16_t* agg_cat, int B, int A, int N, int Ds, int K, int k_g, int k_s) {
    // One CTA per (b, a) (BA CTAs), threads over d: d = threadIdx.x, tid+256, ...
    int ba = blockIdx.x;
    if (ba >= B * A) return;
    int b = ba / A;
    const uint16_t* we = w_edge + (int64_t)ba * K;
    const uint16_t* wr = w_rel + (int64_t)ba * K * 7;
    const int32_t* nb = nbr_idx + (int64_t)ba * K;

    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
        for (int k = 0; k < K; ++k) {
            float m = 0.f;
            const uint16_t* wrk = wr + (int64_t)k * 7;
            m = bf2f(wrk[0]) * bf2f(d_rel[0 * Ds + d])
              + bf2f(wrk[1]) * bf2f(d_rel[1 * Ds + d])
              + bf2f(wrk[2]) * bf2f(d_rel[2 * Ds + d])
              + bf2f(wrk[3]) * bf2f(d_rel[3 * Ds + d])
              + bf2f(wrk[4]) * bf2f(d_rel[4 * Ds + d])
              + bf2f(wrk[5]) * bf2f(d_rel[5 * Ds + d])
              + bf2f(wrk[6]) * bf2f(d_rel[6 * Ds + d]);
            int gj = nb[k];
            float hv = bf2f(h_all[((int64_t)b * N + gj) * Ds + d]);
            float contrib = bf2f(we[k]) * m * hv;
            if (k < k_g) acc0 += contrib;
            else if (k < k_g + k_s) acc1 += contrib;
            else acc2 += contrib;
        }
        uint16_t* out = agg_cat + (int64_t)ba * (3 * Ds);
        out[d] = f2bf(acc0);
        out[Ds + d] = f2bf(acc1);
        out[2 * Ds + d] = f2bf(acc2);
    }
}

__global__ void k_ast_dm_mat(const uint16_t* dagg_cat, const uint16_t* w_edge, uint16_t* dm_mat,
                             int B, int A, int Ds, int K, int k_g, int k_s) {
    int64_t total = (int64_t)B * A * K * Ds;
    int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * TPB;
    for (; i < total; i += stride) {
        int d = (int)(i % Ds);
        int e = (int)(i / Ds);
        int ba = e / K;
        int k = e % K;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        float v = bf2f(w_edge[e]) * bf2f(dagg_cat[(int64_t)ba * (3 * Ds) + (int64_t)bucket * Ds + d]);
        dm_mat[i] = f2bf(v);
    }
}

__global__ void k_ast_dw_edge(const uint16_t* dm_mat, const uint16_t* h_all, const int32_t* nbr_idx,
                              uint16_t* dw_edge, int B, int A, int N, int Ds, int K) {
    __shared__ float smem[TPB];
    int e = blockIdx.x;
    int total_e = B * A * K;
    if (e >= total_e) return;
    int ba = e / K;
    int b = ba / A;
    int gj = nbr_idx[e];
    float acc = 0.f;
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        acc += bf2f(dm_mat[(int64_t)e * Ds + d]) * bf2f(h_all[((int64_t)b * N + gj) * Ds + d]);
    }
    acc = block_reduce_sum_256(acc, smem);
    if (threadIdx.x == 0) dw_edge[e] = f2bf(acc);
}

__global__ void k_ast_dh_from_dm(const uint16_t* dm_mat, const int32_t* rev_off, const int32_t* rev_edges,
                                 float* dh_all_f32, int B, int N, int A, int Ds, int K) {
    int bn = blockIdx.x;
    if (bn >= B * N) return;
    int b = bn / N;
    int g = bn % N;
    int AK = A * K;
    int p0 = rev_off[b * (N + 1) + g];
    int p1 = rev_off[b * (N + 1) + g + 1];
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float acc = 0.f;
        for (int p = p0; p < p1; ++p) {
            int e = rev_edges[b * AK + p];
            acc += bf2f(dm_mat[(int64_t)e * Ds + d]);
        }
        dh_all_f32[(int64_t)bn * Ds + d] += acc;
    }
}

__global__ void k_overlap_reduce(const uint16_t* states, const int32_t* groups, uint16_t* output, int B, int N, int G, int Ds) {
    int bg = blockIdx.x;
    if (bg >= B * G) return;
    int b = bg / G, g = bg % G;
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float s = 0.f; int cnt = 0;
        for (int n = 0; n < N; ++n) {
            if (groups[b * N + n] == g) { s += bf2f(states[((int64_t)b * N + n) * Ds + d]); ++cnt; }
        }
        output[((int64_t)b * G + g) * Ds + d] = f2bf(cnt > 0 ? s / cnt : 0.0f);
    }
}
__global__ void k_propagate_mean(const uint16_t* states, const int32_t* topology, uint16_t* output, int B, int N, int K, int Ds) {
    int bn = blockIdx.x;
    if (bn >= B * N) return;
    int b = bn / N, n = bn % N;
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) {
            int j = topology[((int64_t)b * N + n) * K + k];
            s += bf2f(states[((int64_t)b * N + j) * Ds + d]);
        }
        output[(int64_t)bn * Ds + d] = f2bf(s / (float)K);
    }
}

// v0.2 P1-2 fused kernel: M_edge[e,d] = sum_{r<7} w_rel[e,r] * d_rel[r,d]  (BF16 in/out, FP32 accum)
// Replaces the skinny-K rocBLAS linear_dgrad (E=294912, N=7, K=768) which ran at ~0.1 TFLOP/s (31.6 ms/chunk).
__global__ void k_ast_M_edge(const uint16_t* w_rel, const uint16_t* d_rel, uint16_t* M_edge, int E, int Ds) {
    int64_t total = (int64_t)E * Ds;
    for (int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x; i < total; i += (int64_t)gridDim.x * TPB) {
        int d = (int)(i % Ds);
        int e = (int)(i / Ds);
        const uint16_t* wr = w_rel + (int64_t)e * 7;
        float acc = 0.f;
        #pragma unroll
        for (int r = 0; r < 7; ++r) acc += bf2f(wr[r]) * bf2f(d_rel[(int64_t)r * Ds + d]);
        M_edge[i] = f2bf(acc);
    }
}
// v0.2 P1-2: fused split-K kernel for dd_rel[7,Ds] += w_rel[E,7]^T @ K_edge[E,Ds] (BF16 inputs, FP32 atomic accumulate).
// Replaces the rocBLAS wgrad with F32 output (5.27 ms/chunk at E=294912, Ds=768); memory-bound on K_edge (453 MB).
__global__ void k_ast_ddrel(const uint16_t* w_rel, const uint16_t* K_edge, float* dd_rel, int E, int Ds, int split) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= Ds) return;
    int e0 = (int)((int64_t)E * blockIdx.y / split);
    int e1 = (int)((int64_t)E * (blockIdx.y + 1) / split);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f;
    for (int e = e0; e < e1; ++e) {
        const uint16_t* wr = w_rel + (int64_t)e * 7;
        float k = bf2f(K_edge[(int64_t)e * Ds + d]);
        a0 += bf2f(wr[0]) * k; a1 += bf2f(wr[1]) * k; a2 += bf2f(wr[2]) * k;
        a3 += bf2f(wr[3]) * k; a4 += bf2f(wr[4]) * k; a5 += bf2f(wr[5]) * k; a6 += bf2f(wr[6]) * k;
    }
    atomicAdd(&dd_rel[0 * Ds + d], a0); atomicAdd(&dd_rel[1 * Ds + d], a1);
    atomicAdd(&dd_rel[2 * Ds + d], a2); atomicAdd(&dd_rel[3 * Ds + d], a3);
    atomicAdd(&dd_rel[4 * Ds + d], a4); atomicAdd(&dd_rel[5 * Ds + d], a5);
    atomicAdd(&dd_rel[6 * Ds + d], a6);
}
__global__ void k_ast_compute_KV(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                                 uint16_t* K_edge, uint16_t* V_edge, int B, int A, int Ds, int K, int k_g, int k_s, int N) {
    int64_t total = (int64_t)B * A * K * Ds;
    for (int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x; i < total; i += (int64_t)gridDim.x * TPB) {
        int d = (int)(i % Ds);
        int e = (int)(i / Ds);
        int ba = e / K, k = e % K, b = ba / A;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        int gj = nbr_idx[e];
        float G = bf2f(dagg_cat[(int64_t)ba * (3 * Ds) + (int64_t)bucket * Ds + d]);
        float we = bf2f(w_edge[e]);
        float hv = bf2f(h_all[((int64_t)b * N + gj) * Ds + d]);
        float v = G * hv;
        V_edge[i] = f2bf(v);
        K_edge[i] = f2bf(we * v);
    }
}
__global__ void k_ast_dw_edge_VM(const uint16_t* V_edge, const uint16_t* M_edge, uint16_t* dw_edge, int total_e, int Ds) {
    __shared__ float smem[TPB];
    int e = blockIdx.x;
    if (e >= total_e) return;
    float acc = 0.f;
    for (int d = threadIdx.x; d < Ds; d += TPB) acc += bf2f(V_edge[(int64_t)e * Ds + d]) * bf2f(M_edge[(int64_t)e * Ds + d]);
    acc = block_reduce_sum_256(acc, smem);
    if (threadIdx.x == 0) dw_edge[e] = f2bf(acc);
}
__global__ void k_ast_dh_exact(const uint16_t* M_edge, const uint16_t* dagg_cat, const uint16_t* w_edge,
                               const int32_t* rev_off, const int32_t* rev_edges, int k_g, int k_s,
                               float* dh_all_f32, int B, int N, int A, int Ds, int K) {
    int bn = blockIdx.x;
    if (bn >= B * N) return;
    int b = bn / N, g = bn % N;
    int p0 = rev_off[b * (N + 1) + g], p1 = rev_off[b * (N + 1) + g + 1];
    int AK = A * K;
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float acc = 0.f;
        for (int p = p0; p < p1; ++p) {
            int e = rev_edges[b * AK + p];
            int ba = e / K, k = e % K;
            int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
            float G = bf2f(dagg_cat[(int64_t)ba * (3 * Ds) + (int64_t)bucket * Ds + d]);
            acc += bf2f(w_edge[e]) * bf2f(M_edge[(int64_t)e * Ds + d]) * G;
        }
        dh_all_f32[(int64_t)bn * Ds + d] = acc;
    }
}

// v0.2 P1-2: fused compute_KV + dw_edge_VM + linear_fwd_dwrel (one block per edge e; drops V_edge materialization).
// v = dagg[ba,bucket,d]*h_all[b,gj,d]; K_edge[e,d] = w_edge[e]*v; dw_edge[e] = sum_d v*M_edge[e,d];
// dw_rel[e,r] = sum_d K_edge[e,d]*d_rel[r,d] (r<7).
__global__ void k_ast_kv_dwedge_dwrel(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all,
                                      const int32_t* nbr_idx, const uint16_t* M_edge, const uint16_t* d_rel,
                                      uint16_t* K_edge, uint16_t* dw_edge, uint16_t* dw_rel,
                                      int B, int A, int Ds, int K, int k_g, int k_s, int N) {
    __shared__ float smem[TPB];
    int e = blockIdx.x;
    int total_e = B * A * K;
    if (e >= total_e) return;
    int ba = e / K, k = e % K, b = ba / A;
    int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
    int gj = nbr_idx[e];
    float we = bf2f(w_edge[e]);
    const uint16_t* dag = dagg_cat + (int64_t)ba * (3 * Ds) + (int64_t)bucket * Ds;
    const uint16_t* hrow = h_all + ((int64_t)b * N + gj) * Ds;
    const uint16_t* mrow = M_edge + (int64_t)e * Ds;
    uint16_t* krow = K_edge + (int64_t)e * Ds;
    float acc_vm = 0.f;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, r4 = 0.f, r5 = 0.f, r6 = 0.f;
    for (int d = threadIdx.x; d < Ds; d += TPB) {
        float v = bf2f(dag[d]) * bf2f(hrow[d]);
        float kk = we * v;
        krow[d] = f2bf(kk);
        acc_vm += v * bf2f(mrow[d]);
        r0 += kk * bf2f(d_rel[0 * Ds + d]);
        r1 += kk * bf2f(d_rel[1 * Ds + d]);
        r2 += kk * bf2f(d_rel[2 * Ds + d]);
        r3 += kk * bf2f(d_rel[3 * Ds + d]);
        r4 += kk * bf2f(d_rel[4 * Ds + d]);
        r5 += kk * bf2f(d_rel[5 * Ds + d]);
        r6 += kk * bf2f(d_rel[6 * Ds + d]);
    }
    acc_vm = block_reduce_sum_256(acc_vm, smem);
    if (threadIdx.x == 0) dw_edge[e] = f2bf(acc_vm);
    float rs[7] = {r0, r1, r2, r3, r4, r5, r6};
    for (int r = 0; r < 7; ++r) {
        float s = block_reduce_sum_256(rs[r], smem);
        if (threadIdx.x == 0) dw_rel[(int64_t)e * 7 + r] = f2bf(s);
    }
}

// ===== v0.4 FFE Stage-B: AST-FP relation-basis backward (env SXPL_AST_FP, 0 = legacy 6-kernel path) =====
// Every per-edge backward quantity is a contraction of P[e,d] = dagg[ba,bucket(e),d] * h[b,g_e,d] against the
// 7-row relation basis d_rel (all per-edge vectors M/V/K live in span(d_rel) and M_edge = w_rel @ d_rel):
//   C[e,r]      = sum_d P[e,d]*d_rel[r,d]                     (was compute_KV + linear_fwd_dwrel + dw_edge_VM)
//   dw_rel[e,r] = w_edge[e]*C[e,r] ; dw_edge[e] = sum_r w_rel[e,r]*C[e,r]
//   dd_rel[r,d] += sum_e w_edge[e]*w_rel[e,r]*P[e,d]          (was linear_dgrad + K_edge + k_ast_ddrel)
//   dh[b,g,d]   = sum_{e->(b,g)} w_edge[e]*(sum_r w_rel[e,r]*d_rel[r,d])*dagg[ba,bucket(e),d]   (was dh_exact)
// Legacy path materialised three [E,Ds] buffers (E=294912, Ds=768 -> 453 MB each = 1.36 GB). AST-FP never does.
__global__ void k_ast_fp_dh(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* dagg_cat,
                            const uint16_t* d_rel, const int32_t* rev_off, const int32_t* rev_edges,
                            float* dh, int B, int N, int A, int Ds, int K, int k_g, int k_s) {
    int bn = blockIdx.x;
    if (bn >= B * N) return;
    int b = bn / N, g = bn % N;
    int p0 = rev_off[b * (N + 1) + g], p1 = rev_off[b * (N + 1) + g + 1];
    int AK = A * K;
    // up to 4 dims per thread (covers Ds <= 1024 with TPB=256): load d_rel once, then a single pass over incoming edges
    int didx[4];
    float dr[4][7], acc[4] = {0.f, 0.f, 0.f, 0.f};
    int nd = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = threadIdx.x + j * TPB;
        if (d < Ds) {
            didx[j] = d; ++nd;
            #pragma unroll
            for (int r = 0; r < 7; ++r) dr[j][r] = bf2f(d_rel[r * Ds + d]);
        }
    }
    for (int p = p0; p < p1; ++p) {
        int e = rev_edges[b * AK + p];
        int ba = e / K, k = e - ba * K;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        float we = bf2f(w_edge[e]);
        const uint16_t* wr = w_rel + (int64_t)e * 7;
        float q[7];
        #pragma unroll
        for (int r = 0; r < 7; ++r) q[r] = we * bf2f(wr[r]);
        const uint16_t* G = dagg_cat + ((int64_t)ba * 3 + bucket) * Ds;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nd) {
                float m = 0.f;
                #pragma unroll
                for (int r = 0; r < 7; ++r) m += q[r] * dr[j][r];
                acc[j] += m * bf2f(G[didx[j]]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) if (j < nd) dh[(int64_t)bn * Ds + didx[j]] = acc[j];
}

// 32-lane group per edge, 8 groups / block, persistent grid-stride over edges (amortises d_rel LDS staging).
// d_rel staged as fp32 float2 [7][Ds/2] -> per 2-dim step each lane does 7 aligned LDS.64 (no bank conflicts).
__global__ void k_ast_fp_cdw(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                             const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                             uint16_t* dw_edge, uint16_t* dw_rel,
                             int B, int A, int N, int Ds, int K, int k_g, int k_s) {
    extern __shared__ float sd_raw[];
    float2* sd2 = (float2*)sd_raw; // [7][Ds/2]
    int Ds2 = Ds >> 1;
    for (int r = 0; r < 7; ++r) {
        const uint16_t* dr = d_rel + (int64_t)r * Ds;
        for (int d2 = threadIdx.x; d2 < Ds2; d2 += TPB)
            sd2[r * Ds2 + d2] = make_float2(bf2f(dr[2 * d2]), bf2f(dr[2 * d2 + 1]));
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int grp = threadIdx.x >> 5;
    int total_e = B * A * K;
    for (int e = blockIdx.x * 8 + grp; e < total_e; e += gridDim.x * 8) {
        int ba = e / K, k = e - ba * K, b = ba / A;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        int gj = nbr_idx[e];
        const uint32_t* Gp = (const uint32_t*)(dagg_cat + ((int64_t)ba * 3 + bucket) * Ds);
        const uint32_t* Hp = (const uint32_t*)(h_all + ((int64_t)b * N + gj) * Ds);
        float acc[7];
        #pragma unroll
        for (int r = 0; r < 7; ++r) acc[r] = 0.f;
        for (int d2 = lane; d2 < Ds2; d2 += 32) {
            uint32_t gu = Gp[d2], hu = Hp[d2];
            float p0 = bf2f((uint16_t)(gu & 0xFFFFu)) * bf2f((uint16_t)(hu & 0xFFFFu));
            float p1 = bf2f((uint16_t)(gu >> 16)) * bf2f((uint16_t)(hu >> 16));
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                float2 dd = sd2[r * Ds2 + d2];
                acc[r] += p0 * dd.x + p1 * dd.y;
            }
        }
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            acc[r] = v;
        }
        if (lane == 0) {
            float we = bf2f(w_edge[e]);
            const uint16_t* wr = w_rel + (int64_t)e * 7;
            float dwe = 0.f;
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                dw_rel[(int64_t)e * 7 + r] = f2bf(we * acc[r]);
                dwe += bf2f(wr[r]) * acc[r];
            }
            dw_edge[e] = f2bf(dwe);
        }
    }
}

// v0.5 relation/bucket-major blocked SpMM variant: one block per active row ba, G bucket cached in LDS once
// (3*Ds bf16) instead of re-reading dagg_cat from global for every one of the K edges. d_rel staged as fp32.
__global__ void k_ast_fp_cdw_blocked(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                                     const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                                     uint16_t* dw_edge, uint16_t* dw_rel,
                                     int B, int A, int N, int Ds, int K, int k_g, int k_s) {
    extern __shared__ float sd_raw[];
    float2* sd2 = (float2*)sd_raw; // [7][Ds/2]
    int Ds2 = Ds >> 1;
    uint16_t* sG = (uint16_t*)(sd_raw + 7 * Ds); // [3][Ds] bf16
    int ba = blockIdx.x;
    int b = ba / A;
    for (int r = 0; r < 7; ++r) {
        const uint16_t* dr = d_rel + (int64_t)r * Ds;
        for (int d2 = threadIdx.x; d2 < Ds2; d2 += TPB)
            sd2[r * Ds2 + d2] = make_float2(bf2f(dr[2 * d2]), bf2f(dr[2 * d2 + 1]));
    }
    const uint16_t* Gsrc = dagg_cat + (int64_t)ba * 3 * Ds;
    for (int i = threadIdx.x; i < 3 * Ds; i += TPB) sG[i] = Gsrc[i];
    __syncthreads();
    int lane = threadIdx.x & 31;
    int grp = threadIdx.x >> 5;
    int ng = TPB >> 5;
    for (int k = grp; k < K; k += ng) {
        int e = ba * K + k;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        int gj = nbr_idx[e];
        const uint32_t* Gp = (const uint32_t*)(sG + (int64_t)bucket * Ds);
        const uint32_t* Hp = (const uint32_t*)(h_all + ((int64_t)b * N + gj) * Ds);
        float acc[7];
        #pragma unroll
        for (int r = 0; r < 7; ++r) acc[r] = 0.f;
        for (int d2 = lane; d2 < Ds2; d2 += 32) {
            uint32_t gu = Gp[d2], hu = Hp[d2];
            float p0 = bf2f((uint16_t)(gu & 0xFFFFu)) * bf2f((uint16_t)(hu & 0xFFFFu));
            float p1 = bf2f((uint16_t)(gu >> 16)) * bf2f((uint16_t)(hu >> 16));
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                float2 dd = sd2[r * Ds2 + d2];
                acc[r] += p0 * dd.x + p1 * dd.y;
            }
        }
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            acc[r] = v;
        }
        if (lane == 0) {
            float we = bf2f(w_edge[e]);
            const uint16_t* wr = w_rel + (int64_t)e * 7;
            float dwe = 0.f;
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                dw_rel[(int64_t)e * 7 + r] = f2bf(we * acc[r]);
                dwe += bf2f(wr[r]) * acc[r];
            }
            dw_edge[e] = f2bf(dwe);
        }
    }
}

// v0.6: float4-vectorised LDS staging + float4 d_rel loads + 4-wide bf16 G/H loads.
// Same contraction as k_ast_fp_cdw_blocked; FP reassociation gives ~0.17% 1-ULP bf16 diffs,
// ~24% faster on the cdw kernel (1.19 -> 0.90 ms/chunk). Default ON, SXPL_AST_BLOCKED_V3=0 restores base.
__global__ void k_ast_fp_cdw_blocked_v3(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                                        const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                                        uint16_t* dw_edge, uint16_t* dw_rel,
                                        int B, int A, int N, int Ds, int K, int k_g, int k_s) {
    extern __shared__ float sd_raw[];
    float4* sd4 = (float4*)sd_raw; // [7][Ds/4]
    int Ds4 = Ds >> 2;
    uint16_t* sG = (uint16_t*)(sd_raw + 7 * Ds); // [3][Ds] bf16
    int ba = blockIdx.x;
    int b = ba / A;
    for (int r = 0; r < 7; ++r) {
        const uint16_t* dr = d_rel + (int64_t)r * Ds;
        for (int d4 = threadIdx.x; d4 < Ds4; d4 += TPB)
            sd4[r * Ds4 + d4] = make_float4(bf2f(dr[4*d4]), bf2f(dr[4*d4+1]), bf2f(dr[4*d4+2]), bf2f(dr[4*d4+3]));
    }
    const uint16_t* Gsrc = dagg_cat + (int64_t)ba * 3 * Ds;
    for (int i = threadIdx.x; i < 3 * Ds; i += TPB) sG[i] = Gsrc[i];
    __syncthreads();
    int lane = threadIdx.x & 31;
    int grp = threadIdx.x >> 5;
    int ng = TPB >> 5;
    for (int k = grp; k < K; k += ng) {
        int e = ba * K + k;
        int bucket = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        int gj = nbr_idx[e];
        const uint64_t* Gp = (const uint64_t*)(sG + (int64_t)bucket * Ds);
        const uint64_t* Hp = (const uint64_t*)(h_all + ((int64_t)b * N + gj) * Ds);
        float acc[7];
        #pragma unroll
        for (int r = 0; r < 7; ++r) acc[r] = 0.f;
        for (int d4 = lane; d4 < Ds4; d4 += 32) {
            uint64_t gu = Gp[d4], hu = Hp[d4];
            float p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                p[j] = bf2f((uint16_t)(gu >> (16*j))) * bf2f((uint16_t)(hu >> (16*j)));
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                float4 dd = sd4[r * Ds4 + d4];
                acc[r] += p[0]*dd.x + p[1]*dd.y + p[2]*dd.z + p[3]*dd.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            acc[r] = v;
        }
        if (lane == 0) {
            float we = bf2f(w_edge[e]);
            const uint16_t* wr = w_rel + (int64_t)e * 7;
            float dwe = 0.f;
            #pragma unroll
            for (int r = 0; r < 7; ++r) {
                dw_rel[(int64_t)e * 7 + r] = f2bf(we * acc[r]);
                dwe += bf2f(wr[r]) * acc[r];
            }
            dw_edge[e] = f2bf(dwe);
        }
    }
}

// dd_rel[r,d] += sum_e (w_edge[e]*w_rel[e,r]) * dagg[ba,bucket(e),d] * h[b,g_e,d]
// One thread per d; each block covers a slice of active rows ba (register accumulation -> one atomicAdd per block).
__global__ void k_ast_fp_ddrel(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                               const uint16_t* dagg_cat, float* dd_rel,
                               int B, int A, int N, int Ds, int K, int k_g, int k_s, int NG) {
    int d = blockIdx.x * TPB + threadIdx.x;
    if (d >= Ds) return;
    int BA = B * A;
    int ba0 = (int)((int64_t)BA * blockIdx.y / NG);
    int ba1 = (int)((int64_t)BA * (blockIdx.y + 1) / NG);
    float ddr[7];
    #pragma unroll
    for (int r = 0; r < 7; ++r) ddr[r] = 0.f;
    for (int ba = ba0; ba < ba1; ++ba) {
        int b = ba / A;
        // three sequential per-bucket passes: keeps only 7 accumulators live (21 -> 7), avoids local-memory spills
        #pragma unroll
        for (int beta = 0; beta < 3; ++beta) {
            int lo = (beta == 0) ? 0 : ((beta == 1) ? k_g : k_g + k_s);
            int hi = (beta == 0) ? k_g : ((beta == 1) ? k_g + k_s : K);
            float a[7];
            #pragma unroll
            for (int r = 0; r < 7; ++r) a[r] = 0.f;
            for (int k = lo; k < hi; ++k) {
                int e = ba * K + k;
                int gj = nbr_idx[e];
                float hv = bf2f(h_all[((int64_t)b * N + gj) * Ds + d]);
                float we = bf2f(w_edge[e]);
                const uint16_t* wr = w_rel + (int64_t)e * 7;
                #pragma unroll
                for (int r = 0; r < 7; ++r) a[r] += we * bf2f(wr[r]) * hv;
            }
            float G = bf2f(dagg_cat[((int64_t)ba * 3 + beta) * Ds + d]);
            #pragma unroll
            for (int r = 0; r < 7; ++r) ddr[r] += a[r] * G;
        }
    }
    #pragma unroll
    for (int r = 0; r < 7; ++r) atomicAdd(&dd_rel[(int64_t)r * Ds + d], ddr[r]);
}

} // namespace

// E2 D-AST: differentiable soft candidate-edge credit assignment over the S/X candidate pools.
// Forward is a zero-residual dense relaxation of the discrete top-k_s/top-k_x selection:
//   m_soft_i = 0.5 * (sum_{c in cand_s[gi]} pS_ic * h_{gn} + sum_{c in cand_x[gi]} pX_ic * h_{gn})
//   pS = softmax(dot(es_i, es_j)/sqrt(32)/tau), pX = softmax(dot(xq_i, xq_j)/sqrt(64)/tau)
// Backward uses a REINFORCE-with-baseline score-function gradient into es/xq (V(h) detached),
// so unselected candidate edges receive true task credit without changing the hard sparse forward.
__device__ __forceinline__ void dast_softmax_64(float* sc, float* p, int W) {
    int tid = threadIdx.x;
    float mx = -1e30f;
    for (int c = tid; c < W; c += 64) mx = fmaxf(mx, sc[c]);
    for (int j = 32; j > 0; j >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffull, mx, j));
    mx = __shfl_sync(0xffffffffull, mx, 0);
    float sum = 0.f;
    for (int c = tid; c < W; c += 64) { p[c] = expf(sc[c] - mx); sum += p[c]; }
    for (int j = 32; j > 0; j >>= 1) sum += __shfl_down_sync(0xffffffffull, sum, j);
    sum = __shfl_sync(0xffffffffull, sum, 0);
    for (int c = tid; c < W; c += 64) p[c] /= sum;
}

__global__ void k_ast_dast_soft_agg_fwd(const uint16_t* es, const uint16_t* xq, const uint16_t* h_all,
                                        const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                        int B, int A, int N, int cs_w, int cx_w, float tau, uint16_t* m_out) {
    __shared__ float sc[64], p[64], m[768];
    __shared__ int gn[64];
    int idx = blockIdx.x;
    if (idx >= B * A) return;
    int tid = threadIdx.x;
    int b = idx / A, gi = act_idx[idx];
    int d = 0, W = 0;
    const uint16_t* qa = nullptr;
    float inv_sqrt = 0.f;
    const int32_t* cand = nullptr;
    const uint16_t* hb = h_all + (int64_t)b * N * 768;
    uint16_t* mo = m_out + (int64_t)idx * 768;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0) {
            d = 32; W = cs_w; qa = es + ((int64_t)b * N + gi) * 32;
            inv_sqrt = 1.0f / sqrtf(32.0f); cand = cand_s + gi * cs_w;
        } else {
            d = 64; W = cx_w; qa = xq + ((int64_t)b * N + gi) * 64;
            inv_sqrt = 1.0f / sqrtf(64.0f); cand = cand_x + gi * cx_w;
        }
        for (int c = tid; c < W; c += 64) {
            int gj = cand[c];
            gn[c] = gj;
            if (gj == gi) { sc[c] = -1e9f; continue; }
            const uint16_t* qj = qa + ((int64_t)(gj - gi)) * d;
            float s = 0.f;
            for (int k = 0; k < d; ++k) s += bf2f(qa[k]) * bf2f(qj[k]);
            sc[c] = s * inv_sqrt / tau;
        }
        __syncthreads();
        dast_softmax_64(sc, p, W);
        __syncthreads();
        for (int dd = tid; dd < 768; dd += 64) {
            float acc = 0.f;
            for (int c = 0; c < W; ++c) acc += p[c] * bf2f(hb[(int64_t)gn[c] * 768 + dd]);
            if (pass == 0) m[dd] = 0.5f * acc;
            else m[dd] += 0.5f * acc;
        }
        __syncthreads();
    }
    for (int dd = tid; dd < 768; dd += 64) mo[dd] = f2bf(m[dd]);
}

__global__ void k_ast_dast_soft_agg_bwd(const uint16_t* grad_m, const uint16_t* es, const uint16_t* xq,
                                        const uint16_t* h_all, const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                        int B, int A, int N, int cs_w, int cx_w, float tau,
                                        float* des32, float* dxq32) {
    __shared__ float sc[64], p[64], dp[64], dm[768];
    __shared__ int gn[64];
    int idx = blockIdx.x;
    if (idx >= B * A) return;
    int tid = threadIdx.x;
    int b = idx / A, gi = act_idx[idx];
    const uint16_t* hb = h_all + (int64_t)b * N * 768;
    const uint16_t* gmb = grad_m + (int64_t)idx * 768;
    for (int dd = tid; dd < 768; dd += 64) dm[dd] = bf2f(gmb[dd]);
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        int d, W;
        const uint16_t* qa;
        float inv_sqrt;
        const int32_t* cand;
        float* dq32;
        if (pass == 0) {
            d = 32; W = cs_w; qa = es + ((int64_t)b * N + gi) * 32;
            inv_sqrt = 1.0f / sqrtf(32.0f); cand = cand_s + gi * cs_w; dq32 = des32 + (int64_t)b * N * 32;
        } else {
            d = 64; W = cx_w; qa = xq + ((int64_t)b * N + gi) * 64;
            inv_sqrt = 1.0f / sqrtf(64.0f); cand = cand_x + gi * cx_w; dq32 = dxq32 + (int64_t)b * N * 64;
        }
        for (int c = tid; c < W; c += 64) {
            int gj = cand[c];
            gn[c] = gj;
            if (gj == gi) { sc[c] = -1e9f; dp[c] = 0.f; continue; }
            const uint16_t* qj = qa + ((int64_t)(gj - gi)) * d;
            float s = 0.f;
            for (int k = 0; k < d; ++k) s += bf2f(qa[k]) * bf2f(qj[k]);
            sc[c] = s * inv_sqrt / tau;
            const uint16_t* hj = hb + (int64_t)gj * 768;
            float v = 0.f;
            for (int dd = 0; dd < 768; ++dd) v += dm[dd] * bf2f(hj[dd]);
            dp[c] = 0.5f * v;
        }
        __syncthreads();
        dast_softmax_64(sc, p, W);
        __syncthreads();
        float base = 0.f;
        for (int c = 0; c < W; ++c) base += p[c] * dp[c];
        for (int c = tid; c < W; c += 64) {
            float ds = p[c] * (dp[c] - base) * inv_sqrt / tau;
            if (ds == 0.f) continue;
            const uint16_t* qj = qa + ((int64_t)(gn[c] - gi)) * d;
            float* dgi = dq32 + (int64_t)gi * d;
            float* dgj = dq32 + (int64_t)gn[c] * d;
            for (int k = 0; k < d; ++k) {
                atomicAdd(dgi + k, ds * bf2f(qj[k]));
                atomicAdd(dgj + k, ds * bf2f(qa[k]));
            }
        }
        __syncthreads();
    }
}

extern "C" {
void sxpl_launch_ast_fp_cdw(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                            const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                            uint16_t* dw_edge, uint16_t* dw_rel,
                            int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    static const int blocked = []() { const char* e = std::getenv("SXPL_AST_BLOCKED"); return (e && std::atoi(e) == 0) ? 0 : 1; }(); // default ON
    if (blocked) {
        int nblk = B * A;
        size_t smem = (size_t)7 * Ds * sizeof(float) + (size_t)3 * Ds * sizeof(uint16_t);
        static const bool v3_on = []() {
            const char* e = std::getenv("SXPL_AST_BLOCKED_V3");
            return !(e && std::atoi(e) == 0);
        }(); // default ON
        if (v3_on) {
            k_ast_fp_cdw_blocked_v3<<<nblk, TPB, smem, st>>>(dagg_cat, h_all, nbr_idx, w_edge, w_rel, d_rel, dw_edge, dw_rel, B, A, N, Ds, K, k_g, k_s);
        } else {
            k_ast_fp_cdw_blocked<<<nblk, TPB, smem, st>>>(dagg_cat, h_all, nbr_idx, w_edge, w_rel, d_rel, dw_edge, dw_rel, B, A, N, Ds, K, k_g, k_s);
        }
        return;
    }
    int E = B * A * K;
    int nblk = (E + 7) / 8;
    if (nblk > 336) nblk = 336; // persistent: 4 blocks/CU on 84 CU (amortises d_rel staging)
    size_t smem = (size_t)7 * Ds * sizeof(float);
    k_ast_fp_cdw<<<nblk, TPB, smem, st>>>(dagg_cat, h_all, nbr_idx, w_edge, w_rel, d_rel, dw_edge, dw_rel, B, A, N, Ds, K, k_g, k_s);
}
void sxpl_launch_ast_fp_ddrel(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                              const uint16_t* dagg_cat, float* dd_rel_f32, int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int NG = 512;
    dim3 g3((Ds + TPB - 1) / TPB, NG);
    k_ast_fp_ddrel<<<g3, TPB, 0, st>>>(w_rel, w_edge, h_all, nbr_idx, dagg_cat, dd_rel_f32, B, A, N, Ds, K, k_g, k_s, NG);
}
void sxpl_launch_ast_fp_dh(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* dagg_cat, const uint16_t* d_rel,
                           const int32_t* rev_off, const int32_t* rev_edges, float* dh_all_f32,
                           int B, int N, int A, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_fp_dh<<<B * N, TPB, 0, st>>>(w_rel, w_edge, dagg_cat, d_rel, rev_off, rev_edges, dh_all_f32, B, N, A, Ds, K, k_g, k_s);
}
void sxpl_launch_ast_fp_bwd(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                            const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                            const int32_t* rev_off, const int32_t* rev_edges,
                            float* dh_all_f32, uint16_t* dw_edge, uint16_t* dw_rel, float* dd_rel_f32,
                            int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    sxpl_launch_ast_fp_cdw(dagg_cat, h_all, nbr_idx, w_edge, w_rel, d_rel, dw_edge, dw_rel, B, A, N, Ds, K, k_g, k_s, st);
    sxpl_launch_ast_fp_ddrel(w_rel, w_edge, h_all, nbr_idx, dagg_cat, dd_rel_f32, B, A, N, Ds, K, k_g, k_s, st);
    sxpl_launch_ast_fp_dh(w_rel, w_edge, dagg_cat, d_rel, rev_off, rev_edges, dh_all_f32, B, N, A, Ds, K, k_g, k_s, st);
}

void sxpl_launch_ast_M_edge(const uint16_t* w_rel, const uint16_t* d_rel, uint16_t* M_edge, int E, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t total = (int64_t)E * Ds;
    int blocks = (int)min((int64_t)65535, (total + TPB - 1) / TPB);
    if (blocks < 1) blocks = 1;
    k_ast_M_edge<<<blocks, TPB, 0, st>>>(w_rel, d_rel, M_edge, E, Ds);
}
void sxpl_launch_ast_ddrel(const uint16_t* w_rel, const uint16_t* K_edge, float* dd_rel_f32, int E, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int split = 64;
    dim3 grid((Ds + 127) / 128, split);
    k_ast_ddrel<<<grid, 128, 0, st>>>(w_rel, K_edge, dd_rel_f32, E, Ds, split);
}
void sxpl_launch_ast_kv_dwedge_dwrel(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                                     const uint16_t* M_edge, const uint16_t* d_rel,
                                     uint16_t* K_edge, uint16_t* dw_edge, uint16_t* dw_rel,
                                     int B, int A, int Ds, int K, int k_g, int k_s, int N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int total_e = B * A * K;
    k_ast_kv_dwedge_dwrel<<<total_e, TPB, 0, st>>>(dagg_cat, w_edge, h_all, nbr_idx, M_edge, d_rel, K_edge, dw_edge, dw_rel, B, A, Ds, K, k_g, k_s, N);
}

void sxpl_launch_age_select_active(const uint16_t* scores, int32_t* active_idx, int B, int N, int A, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int np = 16; while (np < N) np <<= 1;
    if (np > 2048) np = 2048;
    k_age_select_active<<<B, TPB, 0, st>>>(scores, active_idx, B, N, A, np);
}
void sxpl_launch_gather_nodes(const uint16_t* full, const int32_t* idx, uint16_t* out, int B, int N, int M, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * M * Ds;
    int blocks = (int)min((int64_t)8192, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_gather_nodes<<<blocks, TPB, 0, st>>>(full, idx, out, B, N, M, Ds);
}
void sxpl_launch_scatter_set_nodes(uint16_t* full, const int32_t* idx, const uint16_t* vals, int B, int N, int M, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * M * Ds;
    int blocks = (int)min((int64_t)8192, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_scatter_set_nodes<<<blocks, TPB, 0, st>>>(full, idx, vals, B, N, M, Ds);
}
void sxpl_launch_ast_select_neighbors(const uint16_t* pos, const uint16_t* es, const uint16_t* xq, const int32_t* act_idx,
                                      const int32_t* cand_s, const int32_t* cand_x, int B, int A, int N,
                                      int k_g, int k_s, int k_x, int cand_s_w, int cand_x_w, int32_t* nbr_out, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    // Block must be 64 threads for topk_min_64
    k_ast_select_neighbors<<<B * A, 64, 0, st>>>(pos, es, xq, act_idx, cand_s, cand_x, B, A, N,
                                                 k_g, k_s, k_x, cand_s_w, cand_x_w, nbr_out);
}
void sxpl_launch_ast_edge_feat(const int32_t* nbr_idx, const int32_t* act_idx, const uint16_t* pos, const uint16_t* z,
                               const uint16_t* es, const uint16_t* xq, int B, int A, int N, int K, int k_g, int k_s, uint16_t* edge_feat, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t total = (int64_t)B * A * K;
    int blocks = (int)((total + TPB - 1) / TPB);
    k_ast_edge_feat_impl<<<blocks, TPB, 0, st>>>(nbr_idx, act_idx, pos, z, es, xq, B, A, N, K, k_g, k_s, edge_feat);
}
// v0.3 G1 curvature-aware AST: per-edge discrete curvature proxy c_e in [-1,1] (BF16, [B*A*K]).
// c_e = (2 * frac_close - 1), where frac_close = fraction of the other neighbors m of i whose
// geodesic distance to j is <= d(i,j) (i.e. j sits inside a dense triangle cluster of i's neighborhood).
//   c > 0  -> dense / redundant local cluster (over-aggregation likely)
//   c < 0  -> j is an isolated bridge neighbor (information bottleneck to prioritise)
// One block per (b,a) row; the K neighbor unit positions are staged in LDS once (K <= 64).
__global__ void k_ast_edge_curv(const uint16_t* pos, const int32_t* act_idx, const int32_t* nbr_idx,
                                int B, int A, int N, int K, uint16_t* out) {
    int ba = blockIdx.x;
    if (ba >= B * A) return;
    int b = ba / A;
    __shared__ float sp[64 * 3];
    __shared__ float scos[64];
    const int32_t* nb = nbr_idx + (int64_t)ba * K;
    int gi = act_idx[ba];
    if (threadIdx.x < K) {
        int gm = nb[threadIdx.x];
        const uint16_t* pm = pos + ((int64_t)b * N + gm) * 3;
        float x = bf2f(pm[0]), y = bf2f(pm[1]), z = bf2f(pm[2]);
        float n = rsqrtf(x * x + y * y + z * z + 1e-12f);
        sp[threadIdx.x * 3 + 0] = x * n; sp[threadIdx.x * 3 + 1] = y * n; sp[threadIdx.x * 3 + 2] = z * n;
    }
    __syncthreads();
    int k = threadIdx.x;
    float jx = 0.f, jy = 0.f, jz = 0.f;
    if (k < K) {
        const uint16_t* pi = pos + ((int64_t)b * N + gi) * 3;
        float ix = bf2f(pi[0]), iy = bf2f(pi[1]), iz = bf2f(pi[2]);
        float ni = rsqrtf(ix * ix + iy * iy + iz * iz + 1e-12f);
        jx = sp[k * 3 + 0]; jy = sp[k * 3 + 1]; jz = sp[k * 3 + 2];
        scos[k] = ix * ni * jx + iy * ni * jy + iz * ni * jz; // cos d(i,j)
    }
    __syncthreads();
    if (k < K) {
        int gj = nb[k];
        int n_close = 0, n_tot = 0;
        for (int m = 0; m < K; ++m) {
            if (m == k || nb[m] == gj) continue;
            float c_jm = jx * sp[m * 3 + 0] + jy * sp[m * 3 + 1] + jz * sp[m * 3 + 2];
            if (c_jm >= scos[k]) ++n_close;
            ++n_tot;
        }
        float c = (n_tot > 0) ? (2.0f * (float)n_close / (float)n_tot - 1.0f) : 0.0f;
        out[(int64_t)ba * K + k] = f2bf(c);
    }
}
void sxpl_launch_ast_edge_curv(const uint16_t* pos, const int32_t* act_idx, const int32_t* nbr_idx,
                               int B, int A, int N, int K, uint16_t* out, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    if (K > 64) throw std::runtime_error("ast_edge_curv: K must be <= 64");
    k_ast_edge_curv<<<B * A, 64, 0, st>>>(pos, act_idx, nbr_idx, B, A, N, K, out);
}
void sxpl_launch_ast_csr_count(const int32_t* nbr_idx, int total_edges, int A_K, int N, int32_t* rev_off, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (total_edges + TPB - 1) / TPB;
    k_ast_csr_count<<<blocks, TPB, 0, st>>>(nbr_idx, total_edges, A_K, N, rev_off);
}
void sxpl_launch_ast_csr_scan_copy(int B, int N, int A_K, int32_t* rev_off, int32_t* cursor, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_csr_scan_copy<<<B, TPB, 0, st>>>(B, N, A_K, rev_off, cursor);
}
void sxpl_launch_ast_csr_fill(const int32_t* nbr_idx, int B, int A_K, int N, int32_t* cursor_mut, int32_t* rev_edges, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int total = B * A_K;
    int blocks = (total + TPB - 1) / TPB;
    k_ast_csr_fill<<<blocks, TPB, 0, st>>>(nbr_idx, B, A_K, N, cursor_mut, rev_edges);
}
void sxpl_launch_ast_edge_feat_bwd_i(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                     const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                     int B, int A, int N, int K, int k_g, int k_s, float* dpos, float* dz, float* des, float* dxq, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_edge_feat_bwd_i<<<B * A, 128, 0, st>>>(d_edge_feat, nbr_idx, act_idx, pos, z, es, xq, B, A, N, K, k_g, k_s, dpos, dz, des, dxq);
}
void sxpl_launch_ast_edge_feat_bwd_j(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                     const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                     const int32_t* rev_off, const int32_t* rev_edges,
                                     int B, int A, int N, int K, int k_g, int k_s, float* dpos, float* dz, float* des, float* dxq, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_edge_feat_bwd_j<<<B * N, 128, 0, st>>>(d_edge_feat, nbr_idx, act_idx, pos, z, es, xq, rev_off, rev_edges, B, A, N, K, k_g, k_s, dpos, dz, des, dxq);
}
void sxpl_launch_ast_agg_fwd(const uint16_t* h_all, const int32_t* nbr_idx, const uint16_t* w_edge, const uint16_t* w_rel,
                             const uint16_t* d_rel, uint16_t* agg_cat, int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_agg_fwd<<<B * A, TPB, 0, st>>>(h_all, nbr_idx, w_edge, w_rel, d_rel, agg_cat, B, A, N, Ds, K, k_g, k_s);
}
void sxpl_launch_ast_dm_mat(const uint16_t* dagg_cat, const uint16_t* w_edge, uint16_t* dm_mat, int B, int A, int Ds, int K, int k_g, int k_s, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * A * K * Ds;
    int blocks = (int)min((int64_t)16384, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_ast_dm_mat<<<blocks, TPB, 0, st>>>(dagg_cat, w_edge, dm_mat, B, A, Ds, K, k_g, k_s);
}
void sxpl_launch_ast_dw_edge(const uint16_t* dm_mat, const uint16_t* h_all, const int32_t* nbr_idx, uint16_t* dw_edge, int B, int A, int N, int Ds, int K, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dw_edge<<<B * A * K, TPB, 0, st>>>(dm_mat, h_all, nbr_idx, dw_edge, B, A, N, Ds, K);
}
void sxpl_launch_ast_dh_from_dm(const uint16_t* dm_mat, const int32_t* rev_off, const int32_t* rev_edges, float* dh_all_f32,
                                int B, int N, int A, int Ds, int K, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dh_from_dm<<<B * N, TPB, 0, st>>>(dm_mat, rev_off, rev_edges, dh_all_f32, B, N, A, Ds, K);
}

void sxpl_launch_overlap_reduce(const uint16_t* states, const int32_t* groups, uint16_t* output, int B, int N, int G, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_overlap_reduce<<<B * G, TPB, 0, st>>>(states, groups, output, B, N, G, Ds);
}
void sxpl_launch_propagate_mean(const uint16_t* states, const int32_t* topology, uint16_t* output, int B, int N, int K, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_propagate_mean<<<B * N, TPB, 0, st>>>(states, topology, output, B, N, K, Ds);
}
void sxpl_launch_ast_compute_KV(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                                uint16_t* K_edge, uint16_t* V_edge, int B, int A, int Ds, int K, int k_g, int k_s, int N, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int64_t n = (int64_t)B * A * K * Ds;
    int blocks = (int)min((int64_t)32768, (n + TPB - 1) / TPB); if (blocks < 1) blocks = 1;
    k_ast_compute_KV<<<blocks, TPB, 0, st>>>(dagg_cat, w_edge, h_all, nbr_idx, K_edge, V_edge, B, A, Ds, K, k_g, k_s, N);
}
void sxpl_launch_ast_dw_edge_VM(const uint16_t* V_edge, const uint16_t* M_edge, uint16_t* dw_edge, int total_e, int Ds, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dw_edge_VM<<<total_e, TPB, 0, st>>>(V_edge, M_edge, dw_edge, total_e, Ds);
}
void sxpl_launch_ast_dh_exact(const uint16_t* M_edge, const uint16_t* dagg_cat, const uint16_t* w_edge,
                              const int32_t* rev_off, const int32_t* rev_edges, int k_g, int k_s,
                              float* dh_all_f32, int B, int N, int A, int Ds, int K, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dh_exact<<<B * N, TPB, 0, st>>>(M_edge, dagg_cat, w_edge, rev_off, rev_edges, k_g, k_s, dh_all_f32, B, N, A, Ds, K);
}
void sxpl_launch_ast_dast_soft_agg(const uint16_t* es, const uint16_t* xq, const uint16_t* h_all,
                                   const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                   int B, int A, int N, int cs_w, int cx_w, float tau, uint16_t* m_out, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dast_soft_agg_fwd<<<B * A, 64, 0, st>>>(es, xq, h_all, act_idx, cand_s, cand_x, B, A, N, cs_w, cx_w, tau, m_out);
}
void sxpl_launch_ast_dast_soft_agg_bwd(const uint16_t* grad_m, const uint16_t* es, const uint16_t* xq,
                                       const uint16_t* h_all, const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                       int B, int A, int N, int cs_w, int cx_w, float tau,
                                       float* des32, float* dxq32, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_ast_dast_soft_agg_bwd<<<B * A, 64, 0, st>>>(grad_m, es, xq, h_all, act_idx, cand_s, cand_x,
                                                  B, A, N, cs_w, cx_w, tau, des32, dxq32);
}
} // extern "C"

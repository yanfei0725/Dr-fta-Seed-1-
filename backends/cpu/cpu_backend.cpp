#include "cpu_backend.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <array>

namespace sxpl {
namespace {
static inline float RD(Tensor t, int64_t i) {
    if (t.dtype == DType::BF16) return Backend::bf16_bits_to_f32(((const uint16_t*)t.ptr)[i]);
    return ((const float*)t.ptr)[i];
}
static inline float RDI(Tensor t, int64_t i) { return (float)((const int32_t*)t.ptr)[i]; }
static inline int32_t RII(Tensor t, int64_t i) { return ((const int32_t*)t.ptr)[i]; }
static inline void WR(Tensor t, int64_t i, float v) {
    if (t.dtype == DType::BF16) ((uint16_t*)t.ptr)[i] = Backend::f32_to_bf16_bits(v);
    else ((float*)t.ptr)[i] = v;
}
static inline void WI(Tensor t, int64_t i, int32_t v) { ((int32_t*)t.ptr)[i] = v; }
static inline float sigf(float x) { return x >= 0.f ? 1.0f / (1.0f + std::exp(-x)) : std::exp(x) / (1.0f + std::exp(x)); }
static inline float splus(float x) { return x > 20.f ? x : std::log1pf(std::exp(x)); }
static inline void cheb4(float x, float* T) { T[0] = 1.f; T[1] = x; T[2] = 2.f*x*T[1]-T[0]; T[3] = 2.f*x*T[2]-T[1]; T[4] = 2.f*x*T[3]-T[2]; }
static inline void dcheb4(float x, float* d) { d[0] = 0.f; d[1] = 1.f; d[2] = 4.f*x; d[3] = 12.f*x*x - 3.f; d[4] = 32.f*x*x*x - 16.f*x; }
} // namespace

void CpuBackend::scatter_cols(Tensor src, Tensor dst, int64_t dst_stride, int64_t dst_off) {
    int64_t src_w = src.shape.back(), M = src.numel() / src_w;
    for (int64_t m = 0; m < M; ++m) for (int64_t j = 0; j < src_w; ++j) WR(dst, m * dst_stride + dst_off + j, RD(src, m * src_w + j));
}
void CpuBackend::reciprocal(Tensor x, Tensor y) { for (int64_t i = 0; i < x.numel(); ++i) { float v = RD(x, i); WR(y, i, 1.0f / (v > 1e-4f ? v : 1e-4f)); } }
void CpuBackend::weights_f32_to_bf16(TensorPool& p) {
    for (auto* q : p.params()) {
        Tensor tf(q->w_f32, DType::F32, q->shape), tb(q->w_bf16, DType::BF16, q->shape);
        cast_f32_to_bf16(tf, tb);
    }
}
void CpuBackend::zero_grads(TensorPool& p) { for (auto* q : p.params()) std::memset(q->dw_f32, 0, q->numel * 4); }
void CpuBackend::cast_f32_to_bf16(Tensor s, Tensor d) { for (int64_t i = 0; i < s.numel(); ++i) WR(d, i, RD(s, i)); }
void CpuBackend::cast_bf16_to_f32(Tensor s, Tensor d) { for (int64_t i = 0; i < s.numel(); ++i) ((float*)d.ptr)[i] = RD(s, i); }
void CpuBackend::accum_bf16_to_f32(Tensor s, Tensor d) { for (int64_t i = 0; i < s.numel(); ++i) ((float*)d.ptr)[i] += RD(s, i); }
void CpuBackend::zero(Tensor t) { std::memset(t.ptr, 0, (size_t)t.nbytes()); }
void CpuBackend::fill(Tensor t, float v) { for (int64_t i = 0; i < t.numel(); ++i) WR(t, i, v); }
void CpuBackend::add(Tensor a, Tensor b, Tensor out) { for (int64_t i = 0; i < out.numel(); ++i) WR(out, i, RD(a, i) + RD(b, i)); }
void CpuBackend::add_(Tensor a, Tensor b) { for (int64_t i = 0; i < a.numel(); ++i) WR(a, i, RD(a, i) + RD(b, i)); }
void CpuBackend::sub(Tensor a, Tensor b, Tensor out) { for (int64_t i = 0; i < out.numel(); ++i) WR(out, i, RD(a, i) - RD(b, i)); }
void CpuBackend::mul(Tensor a, Tensor b, Tensor out) { for (int64_t i = 0; i < out.numel(); ++i) WR(out, i, RD(a, i) * RD(b, i)); }
void CpuBackend::scale(Tensor a, float s, Tensor out) { for (int64_t i = 0; i < out.numel(); ++i) WR(out, i, RD(a, i) * s); }
void CpuBackend::add_bias(Tensor x, Tensor b, Tensor y) {
    int64_t N = x.shape.back();
    for (int64_t i = 0; i < y.numel(); ++i) WR(y, i, RD(x, i) + ((float*)b.ptr)[i % N]);
}
void CpuBackend::bias_bwd_accum(Tensor dy, Tensor db) {
    int64_t N = dy.shape.back(), M = dy.numel() / N;
    for (int64_t j = 0; j < N; ++j) {
        float s = 0; for (int64_t m = 0; m < M; ++m) s += RD(dy, m * N + j);
        ((float*)db.ptr)[j] += s;
    }
}
void CpuBackend::sum_cols(Tensor x, Tensor out) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    for (int64_t m = 0; m < M; ++m) {
        float s = 0; for (int64_t j = 0; j < N; ++j) s += RD(x, m * N + j);
        WR(out, m, s);
    }
}
void CpuBackend::mul_rows(Tensor a, Tensor b, Tensor out) {
    int64_t N = a.shape.back(), M = a.numel() / N;
    for (int64_t m = 0; m < M; ++m) for (int64_t j = 0; j < N; ++j) WR(out, m * N + j, RD(a, m * N + j) * RD(b, m));
}
void CpuBackend::mul_cols(Tensor a, Tensor b, Tensor out) {
    int64_t N = a.shape.back(), M = a.numel() / N;
    for (int64_t m = 0; m < M; ++m) for (int64_t j = 0; j < N; ++j) WR(out, m * N + j, RD(a, m * N + j) * RD(b, j));
}
void CpuBackend::sigmoid(Tensor x, Tensor y) { for (int64_t i = 0; i < x.numel(); ++i) WR(y, i, sigf(RD(x, i))); }
void CpuBackend::sigmoid_bwd(Tensor dy, Tensor y, Tensor dx) { for (int64_t i = 0; i < y.numel(); ++i) { float v = RD(y, i); WR(dx, i, RD(dy, i) * v * (1.0f - v)); } }
void CpuBackend::silu(Tensor x, Tensor y) { for (int64_t i = 0; i < x.numel(); ++i) { float v = RD(x, i); WR(y, i, v * sigf(v)); } }
void CpuBackend::silu_bwd(Tensor dy, Tensor x, Tensor dx) { for (int64_t i = 0; i < x.numel(); ++i) { float v = RD(x, i), s = sigf(v); WR(dx, i, RD(dy, i) * (s + v * s * (1.0f - s))); } }
void CpuBackend::softmax_rows(Tensor x, Tensor y) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    for (int64_t m = 0; m < M; ++m) {
        float mx = -1e30f;
        for (int64_t j = 0; j < N; ++j) mx = std::max(mx, RD(x, m * N + j));
        float sm = 0;
        for (int64_t j = 0; j < N; ++j) { float e = std::exp(RD(x, m * N + j) - mx); WR(y, m * N + j, e); sm += e; }
        for (int64_t j = 0; j < N; ++j) { float p = std::exp(RD(x, m * N + j) - mx) / sm; WR(y, m * N + j, p); }
    }
}
void CpuBackend::softmax_bwd(Tensor dy, Tensor y, Tensor dx) {
    int64_t N = dy.shape.back(), M = dy.numel() / N;
    for (int64_t m = 0; m < M; ++m) {
        float dot = 0;
        for (int64_t j = 0; j < N; ++j) dot += RD(dy, m * N + j) * RD(y, m * N + j);
        for (int64_t j = 0; j < N; ++j) WR(dx, m * N + j, RD(y, m * N + j) * (RD(dy, m * N + j) - dot));
    }
}
void CpuBackend::concat_last(const std::vector<Tensor>& xs, Tensor out) {
    int64_t M = out.numel() / out.shape.back();
    std::vector<int64_t> cs; int64_t tot = 0;
    for (auto& x : xs) { cs.push_back(x.shape.back()); tot += x.shape.back(); }
    for (int64_t m = 0; m < M; ++m) {
        int64_t off = 0;
        for (size_t k = 0; k < xs.size(); ++k) {
            for (int64_t j = 0; j < cs[k]; ++j) WR(out, m * tot + off + j, RD(xs[k], m * cs[k] + j));
            off += cs[k];
        }
    }
}
void CpuBackend::concat_last_bwd(Tensor dy, std::vector<Tensor>& dxs) {
    int64_t M = dy.numel() / dy.shape.back();
    int64_t tot = dy.shape.back(), off = 0;
    for (auto& d : dxs) {
        int64_t dc = d.shape.back();
        for (int64_t m = 0; m < M; ++m) for (int64_t j = 0; j < dc; ++j) WR(d, m * dc + j, RD(dy, m * tot + off + j));
        off += dc;
    }
}
void CpuBackend::split_rows_copy(Tensor src, int64_t src_stride, int64_t src_off, Tensor dst) {
    int64_t cols = dst.shape.back(), M = dst.numel() / cols;
    for (int64_t m = 0; m < M; ++m) for (int64_t j = 0; j < cols; ++j) WR(dst, m * cols + j, RD(src, m * src_stride + src_off + j));
}

void CpuBackend::rmsnorm(Tensor x, Tensor w, Tensor y, Tensor rstd, float eps) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    for (int64_t m = 0; m < M; ++m) {
        float ss = 0; for (int64_t j = 0; j < N; ++j) { float v = RD(x, m * N + j); ss += v * v; }
        float rs = 1.0f / std::sqrt(ss / N + eps);
        ((float*)rstd.ptr)[m] = rs;
        for (int64_t j = 0; j < N; ++j) WR(y, m * N + j, RD(x, m * N + j) * rs * ((float*)w.ptr)[j]);
    }
}
void CpuBackend::rmsnorm_bwd(Tensor dy, Tensor x, Tensor w, Tensor rstd, Tensor dx, Tensor dw) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    for (int64_t m = 0; m < M; ++m) {
        float rs = ((float*)rstd.ptr)[m], rs3 = rs * rs * rs, s = 0;
        for (int64_t j = 0; j < N; ++j) s += RD(dy, m * N + j) * ((float*)w.ptr)[j] * RD(x, m * N + j);
        for (int64_t j = 0; j < N; ++j) {
            float dyv = RD(dy, m * N + j), xv = RD(x, m * N + j);
            ((float*)dw.ptr)[j] += dyv * xv * rs;
            WR(dx, m * N + j, rs * dyv * ((float*)w.ptr)[j] - xv * (rs3 / N) * s);
        }
    }
}

void CpuBackend::rational_fwd(Tensor u, Tensor a, Tensor b, Tensor g, Tensor sh, Tensor out, float den_floor) {
    int64_t C = u.shape.back(), M = u.numel() / C, G = a.shape[0], gw = C / G;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t c = 0; c < C; ++c) {
            int64_t gg = c / gw, i = m * C + c;
            float uv = RD(u, i), x = uv / std::sqrt(1.f + uv * uv), T[5]; cheb4(x, T);
            float N = 0, Q = 0;
            for (int k = 0; k < 5; ++k) { N += ((float*)a.ptr)[gg * 5 + k] * T[k]; Q += ((float*)b.ptr)[gg * 5 + k] * T[k]; }
            float den = den_floor + splus(Q);
            WR(out, i, (N / den) * ((float*)g.ptr)[c] + ((float*)sh.ptr)[c]);
        }
    }
}
void CpuBackend::rational_bwd(Tensor dout, Tensor u, Tensor a, Tensor b, Tensor g, Tensor sh,
                              Tensor du, Tensor da, Tensor db, Tensor dg, Tensor dsh, float den_floor) {
    (void)sh;
    int64_t C = u.shape.back(), M = u.numel() / C, G = a.shape[0], gw = C / G;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t c = 0; c < C; ++c) {
            int64_t gg = c / gw, i = m * C + c;
            float dy = RD(dout, i), uv = RD(u, i);
            float rs = 1.0f / std::sqrt(1.f + uv * uv), x = uv * rs, T[5], dT[5]; cheb4(x, T); dcheb4(x, dT);
            float N = 0, Q = 0, Np = 0, Qp = 0;
            for (int k = 0; k < 5; ++k) {
                float av = ((float*)a.ptr)[gg * 5 + k], bv = ((float*)b.ptr)[gg * 5 + k];
                N += av * T[k]; Q += bv * T[k]; Np += av * dT[k]; Qp += bv * dT[k];
            }
            float den = den_floor + splus(Q), den2 = den * den, sq = sigf(Q), gc = ((float*)g.ptr)[c];
            float dr_dx = (Np * den - N * sq * Qp) / den2, dx_du = rs * rs * rs;
            WR(du, i, dy * dr_dx * gc * dx_du);
            float fac_a = dy * gc / den, fac_b = -dy * gc * N * sq / den2;
            for (int k = 0; k < 5; ++k) {
                ((float*)da.ptr)[gg * 5 + k] += fac_a * T[k];
                ((float*)db.ptr)[gg * 5 + k] += fac_b * T[k];
            }
            ((float*)dg.ptr)[c] += dy * (N / den);
            ((float*)dsh.ptr)[c] += dy;
        }
    }
}
void CpuBackend::dar_route_loss(Tensor p, Tensor util, float lam_util, float lam_cov, float lam_budget,
                                float target_p2, Tensor loss_f32_out, Tensor dp_out) {
    int B = (int)p.shape[0], N = (int)p.shape[1];
    float total = 0.f;
    for (int b = 0; b < B; ++b) {
        double lu = 0, p2 = 0;
        for (int i = 0; i < N; ++i) {
            int64_t idx = (int64_t)b * N + i;
            float pv = RD(p, idx), uv = RD(util, idx);
            lu += (double)pv * uv; p2 += (double)pv * pv;
        }
        float diff = (float)p2 - target_p2;
        total += (float)(-lam_util * lu / N + lam_cov * (p2 / N) + lam_budget * diff * diff) / (float)B;
        for (int i = 0; i < N; ++i) {
            int64_t idx = (int64_t)b * N + i;
            float pv = RD(p, idx), uv = RD(util, idx);
            WR(dp_out, idx, (-lam_util * uv + 2.f * lam_cov * pv) / (float)(B * N)
                            + 4.f * lam_budget * diff * pv / (float)B);
        }
    }
    ((float*)loss_f32_out.ptr)[0] = total;
}

void CpuBackend::linear_fwd(Tensor x, Tensor w, Tensor y) {
    int64_t K = w.shape[1], N = w.shape[0], M = x.numel() / K;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float s = 0;
            for (int64_t k = 0; k < K; ++k) s += RD(x, m * K + k) * RD(w, n * K + k);
            WR(y, m * N + n, s);
        }
}
void CpuBackend::linear_dgrad(Tensor dy, Tensor w, Tensor dx) {
    int64_t K = dx.shape.back(), N = dy.shape.back(), M = dy.numel() / N;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) {
            float s = 0;
            for (int64_t n = 0; n < N; ++n) s += RD(dy, m * N + n) * RD(w, n * K + k);
            WR(dx, m * K + k, s);
        }
}
void CpuBackend::linear_wgrad_accum(Tensor dy, Tensor x, Tensor dw) {
    int64_t K = x.shape.back(), N = dy.shape.back(), M = dy.numel() / N;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            float s = 0;
            for (int64_t m = 0; m < M; ++m) s += RD(dy, m * N + n) * RD(x, m * K + k);
            ((float*)dw.ptr)[n * K + k] += s;
        }
}
void CpuBackend::bmm_nt(Tensor a, Tensor b, Tensor out) {
    int64_t B = a.shape[0], M = a.shape[1], K = a.shape[2], N = b.shape[1];
    for (int64_t bi = 0; bi < B; ++bi) for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        float s = 0; for (int64_t k = 0; k < K; ++k) s += RD(a, (bi*M + m)*K + k) * RD(b, (bi*N + n)*K + k);
        WR(out, (bi*M + m)*N + n, s);
    }
}
void CpuBackend::bmm_nn(Tensor a, Tensor b, Tensor out) {
    int64_t B = a.shape[0], M = a.shape[1], K = a.shape[2], N = b.shape[2];
    for (int64_t bi = 0; bi < B; ++bi) for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        float s = 0; for (int64_t k = 0; k < K; ++k) s += RD(a, (bi*M + m)*K + k) * RD(b, (bi*K + k)*N + n);
        WR(out, (bi*M + m)*N + n, s);
    }
}
void CpuBackend::bmm_tn(Tensor a, Tensor b, Tensor out) {
    int64_t B = a.shape[0], K = a.shape[1], M = a.shape[2], N = b.shape[2];
    for (int64_t bi = 0; bi < B; ++bi) for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        float s = 0; for (int64_t k = 0; k < K; ++k) s += RD(a, (bi*K + k)*M + m) * RD(b, (bi*K + k)*N + n);
        WR(out, (bi*M + m)*N + n, s);
    }
}

void CpuBackend::embedding_fwd(Tensor w, Tensor ids, Tensor out) {
    int64_t D = w.shape.back(), M = ids.numel();
    for (int64_t m = 0; m < M; ++m) {
        int id = RII(ids, m);
        for (int64_t d = 0; d < D; ++d) WR(out, m * D + d, RD(w, (int64_t)id * D + d));
    }
}
void CpuBackend::embedding_bwd_accum(Tensor d_emb, Tensor ids, Tensor dw) {
    int64_t D = d_emb.shape.back(), M = ids.numel();
    for (int64_t m = 0; m < M; ++m) {
        int id = RII(ids, m);
        for (int64_t d = 0; d < D; ++d) ((float*)dw.ptr)[(int64_t)id * D + d] += RD(d_emb, m * D + d);
    }
}
void CpuBackend::ce_loss_and_dlogits(Tensor logits, Tensor targets, Tensor pred, Tensor loss_sum, Tensor dlogits, float inv_count) {
    int64_t V = logits.shape.back(), M = logits.numel() / V;
    float tot = 0;
    for (int64_t m = 0; m < M; ++m) {
        float mx = -1e30f; int bi = 0;
        for (int64_t j = 0; j < V; ++j) { float v = RD(logits, m * V + j); if (v > mx) { mx = v; bi = (int)j; } }
        WI(pred, m, bi);
        float sm = 0; for (int64_t j = 0; j < V; ++j) sm += std::exp(RD(logits, m * V + j) - mx);
        int t = RII(targets, m);
        if (t >= 0 && t < V) {
            tot += -(RD(logits, m * V + t) - mx - std::log(sm));
            for (int64_t j = 0; j < V; ++j) WR(dlogits, m * V + j, (std::exp(RD(logits, m * V + j) - mx) / sm - (j == t ? 1.0f : 0.0f)) * inv_count);
        } else {
            for (int64_t j = 0; j < V; ++j) WR(dlogits, m * V + j, 0.0f);
        }
    }
    ((float*)loss_sum.ptr)[0] = tot;
}

void CpuBackend::dwconv_causal_fwd(Tensor x, Tensor kw, Tensor bias, Tensor out, int dil) {
    int64_t B = x.shape[0], T = x.shape[1], C = x.shape[2], Kw = kw.shape[1];
    for (int64_t b = 0; b < B; ++b) for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < C; ++c) {
        float acc = ((float*)bias.ptr)[c];
        for (int64_t j = 0; j < Kw; ++j) {
            int64_t ti = t - (Kw - 1 - j) * dil;
            if (ti >= 0 && ti < T) acc += RD(kw, c * Kw + j) * RD(x, (b * T + ti) * C + c);
        }
        WR(out, (b * T + t) * C + c, acc);
    }
}
void CpuBackend::dwconv_causal_bwd(Tensor dy, Tensor x, Tensor kw, Tensor dx, Tensor dkw, Tensor db, int dil) {
    int64_t B = dy.shape[0], T = dy.shape[1], C = dy.shape[2], Kw = kw.shape[1];
    for (int64_t b = 0; b < B; ++b) for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < C; ++c) {
        float dyv = RD(dy, (b * T + t) * C + c);
        ((float*)db.ptr)[c] += dyv;
        for (int64_t j = 0; j < Kw; ++j) {
            int64_t ti = t - (Kw - 1 - j) * dil;
            if (ti >= 0 && ti < T) ((float*)dkw.ptr)[c * Kw + j] += dyv * RD(x, (b * T + ti) * C + c);
        }
        float acc = 0;
        for (int64_t j = 0; j < Kw; ++j) {
            int64_t tj = t + (Kw - 1 - j) * dil;
            if (tj >= 0 && tj < T) acc += RD(dy, (b * T + tj) * C + c) * RD(kw, c * Kw + j);
        }
        WR(dx, (b * T + t) * C + c, acc);
    }
}
void CpuBackend::causal_scan_fwd(Tensor lam, Tensor u, Tensor m_out) {
    int64_t B = lam.shape[0], T = lam.shape[1], D = lam.shape[2];
    for (int64_t b = 0; b < B; ++b) for (int64_t d = 0; d < D; ++d) {
        float m = 0;
        for (int64_t t = 0; t < T; ++t) {
            int64_t idx = (b * T + t) * D + d;
            float l = RD(lam, idx), uv = RD(u, idx);
            m = l * m + (1.0f - l) * uv;
            WR(m_out, idx, m);
        }
    }
}
void CpuBackend::causal_scan_bwd(Tensor d_m, Tensor lam, Tensor u, Tensor m_out, Tensor d_lam, Tensor d_u) {
    int64_t B = lam.shape[0], T = lam.shape[1], D = lam.shape[2];
    for (int64_t b = 0; b < B; ++b) for (int64_t d = 0; d < D; ++d) {
        float dm_next = 0;
        for (int64_t t = T - 1; t >= 0; --t) {
            int64_t idx = (b * T + t) * D + d;
            float l = RD(lam, idx), uv = RD(u, idx);
            float dm = RD(d_m, idx) + dm_next;
            float mp = (t > 0) ? RD(m_out, idx - D) : 0.0f;
            WR(d_u, idx, dm * (1.0f - l));
            WR(d_lam, idx, dm * (mp - uv));
            dm_next = dm * l;
        }
    }
}

void CpuBackend::sphere_project(Tensor x, Tensor out, float eps) {
    int64_t rows = x.numel() / 3;
    for (int64_t r = 0; r < rows; ++r) {
        float x0 = RD(x, r*3+0), x1 = RD(x, r*3+1), x2 = RD(x, r*3+2);
        float n = std::sqrt(x0*x0 + x1*x1 + x2*x2) + eps;
        WR(out, r*3+0, x0/n); WR(out, r*3+1, x1/n); WR(out, r*3+2, x2/n);
    }
}
void CpuBackend::sphere_project_bwd(Tensor dx_hat, Tensor x_tilde, Tensor dx_tilde, float eps) {
    int64_t rows = x_tilde.numel() / 3;
    for (int64_t r = 0; r < rows; ++r) {
        float x0 = RD(x_tilde, r*3+0), x1 = RD(x_tilde, r*3+1), x2 = RD(x_tilde, r*3+2);
        float rad = std::sqrt(x0*x0 + x1*x1 + x2*x2), n = rad + eps;
        float d0 = RD(dx_hat, r*3+0), d1 = RD(dx_hat, r*3+1), d2 = RD(dx_hat, r*3+2);
        float dot = d0*x0 + d1*x1 + d2*x2;
        WR(dx_tilde, r*3+0, (d0 - x0 * dot / (rad * n)) / n);
        WR(dx_tilde, r*3+1, (d1 - x1 * dot / (rad * n)) / n);
        WR(dx_tilde, r*3+2, (d2 - x2 * dot / (rad * n)) / n);
    }
}
void CpuBackend::anchor_soft_assign(Tensor x_hat, Tensor anchors, Tensor s_fold, float tau, Tensor* hard) {
    int G = (int)s_fold.shape.back();
    int64_t M = s_fold.numel() / G;
    for (int64_t m = 0; m < M; ++m) {
        float mx = -1e30f; int bi = 0;
        std::vector<float> lg(G);
        for (int g = 0; g < G; ++g) {
            float d2 = 0; for (int j = 0; j < 3; ++j) { float df = RD(x_hat, m*3+j) - ((float*)anchors.ptr)[g*3+j]; d2 += df*df; }
            lg[g] = -tau * d2; if (lg[g] > mx) { mx = lg[g]; bi = g; }
        }
        float sm = 0; for (int g = 0; g < G; ++g) { lg[g] = std::exp(lg[g] - mx); sm += lg[g]; }
        for (int g = 0; g < G; ++g) WR(s_fold, m*G + g, lg[g] / sm);
        if (hard) WI(*hard, m, bi);
    }
}
void CpuBackend::anchor_soft_assign_bwd(Tensor ds, Tensor s_fold, Tensor x_hat, Tensor anchors, Tensor dx_hat, Tensor danchors, float tau) {
    int G = (int)s_fold.shape.back();
    int64_t M = s_fold.numel() / G;
    for (int64_t m = 0; m < M; ++m) {
        float dot = 0; for (int g = 0; g < G; ++g) dot += RD(ds, m*G + g) * RD(s_fold, m*G + g);
        std::vector<float> dl(G);
        for (int g = 0; g < G; ++g) {
            dl[g] = RD(s_fold, m*G + g) * (RD(ds, m*G + g) - dot);
            for (int j = 0; j < 3; ++j) {
                float df = RD(x_hat, m*3 + j) - ((float*)anchors.ptr)[g*3 + j];
                ((float*)danchors.ptr)[g*3 + j] += 2.0f * tau * dl[g] * df;
            }
        }
        for (int j = 0; j < 3; ++j) {
            float acc = 0;
            for (int g = 0; g < G; ++g) acc += dl[g] * 2.0f * tau * (((float*)anchors.ptr)[g*3 + j] - RD(x_hat, m*3 + j));
            WR(dx_hat, m*3 + j, acc);
        }
    }
}

void CpuBackend::pair_cfd_loss(Tensor logits, Tensor targets, int P_half, int S, int slot, float margin, float gscale,
                               Tensor loss_out, Tensor dlogits) {
    int B = (int)logits.shape[0] / S, V = (int)logits.shape[1];
    double loss = 0;
    zero(dlogits);
    for (int p = 0; p < P_half; ++p) {
        int yA = RII(targets, p * S + slot), yB = RII(targets, (p + B / 2) * S + slot);
        if (yA < 0 || yA >= V || yB < 0 || yB >= V) continue;
        int64_t oA = ((int64_t)p * S + slot) * V, oB = ((int64_t)(p + B / 2) * S + slot) * V;
        std::vector<float> lA(V), lB(V), pA(V), pB(V);
        float mxA = -1e30f, mxB = -1e30f;
        for (int v = 0; v < V; ++v) {
            lA[v] = RD(logits, oA + v); lB[v] = RD(logits, oB + v);
            mxA = std::max(mxA, lA[v]); mxB = std::max(mxB, lB[v]);
        }
        float sA = 0.f, sB = 0.f;
        for (int v = 0; v < V; ++v) { pA[v] = std::exp(lA[v] - mxA); pB[v] = std::exp(lB[v] - mxB); sA += pA[v]; sB += pB[v]; }
        float lseA = mxA + std::log(sA), lseB = mxB + std::log(sB);
        for (int v = 0; v < V; ++v) { pA[v] /= sA; pB[v] /= sB; }
        float d1 = (lA[yA] - lseA) - (lB[yA] - lseB);
        float d2 = (lB[yB] - lseB) - (lA[yB] - lseA);
        float a1 = d1 < margin ? 1.f : 0.f, a2 = d2 < margin ? 1.f : 0.f;
        loss += (a1 * (margin - d1) + a2 * (margin - d2)) / (float)(2 * P_half);
        for (int v = 0; v < V; ++v) {
            float ia = (v == yA) ? 1.f : 0.f, ib = (v == yB) ? 1.f : 0.f;
            WR(dlogits, oA + v, gscale * (a1 * (pA[v] - ia) + a2 * (ib - pA[v])));
            WR(dlogits, oB + v, gscale * (a1 * (ia - pB[v]) + a2 * (pB[v] - ib)));
        }
    }
    ((float*)loss_out.ptr)[0] = (float)loss;
}

void CpuBackend::pair_cf_sens_loss(Tensor logits, Tensor rt, Tensor targets, Tensor pair_slots,
                                   int P_half, int S, int V, int Ds, float margin, float delta,
                                   float gscale_cf, float gscale_sens, Tensor loss_out, Tensor dlogits, Tensor dr) {
    int B = (int)logits.shape[0] / S;
    double loss = 0;
    zero(dlogits);
    if (gscale_sens > 0.f) zero(dr);
    for (int p = 0; p < P_half; ++p) {
        int slot = RII(pair_slots, p);
        if (slot < 0 || slot >= S) continue;
        int yA = RII(targets, p * S + slot), yB = RII(targets, (p + B / 2) * S + slot);
        int64_t oA = ((int64_t)p * S + slot) * V, oB = ((int64_t)(p + B / 2) * S + slot) * V;
        int64_t rA = ((int64_t)p * S + slot) * Ds, rB = ((int64_t)(p + B / 2) * S + slot) * Ds;
        float mxA = -1e30f, mxB = -1e30f, r2 = 0.f;
        for (int v = 0; v < V; ++v) { mxA = std::max(mxA, RD(logits, oA + v)); mxB = std::max(mxB, RD(logits, oB + v)); }
        for (int d = 0; d < Ds; ++d) { float z = RD(rt, rA + d) - RD(rt, rB + d); r2 += z * z; }
        float sA = 0.f, sB = 0.f;
        for (int v = 0; v < V; ++v) { sA += std::exp(RD(logits, oA + v) - mxA); sB += std::exp(RD(logits, oB + v) - mxB); }
        float lseA = mxA + std::log(sA), lseB = mxB + std::log(sB);
        float dist = std::sqrt(r2), a_sens = (dist < delta) ? 1.f : 0.f;
        float d1 = 0.f, d2 = 0.f;
        if (yA >= 0 && yA < V && yB >= 0 && yB < V) {
            d1 = (RD(logits, oA + yA) - lseA) - (RD(logits, oB + yA) - lseB);
            d2 = (RD(logits, oB + yB) - lseB) - (RD(logits, oA + yB) - lseA);
        }
        float a1 = (yA >= 0 && yA < V && yB >= 0 && yB < V && d1 < margin) ? 1.f : 0.f;
        float a2 = (yA >= 0 && yA < V && yB >= 0 && yB < V && d2 < margin) ? 1.f : 0.f;
        if (gscale_cf > 0.f) loss += (a1 * (margin - d1) + a2 * (margin - d2)) / (float)(2 * P_half);
        if (gscale_sens > 0.f) loss += a_sens * (delta - dist) / (float)(2 * P_half);
        for (int v = 0; v < V; ++v) {
            float ia = (v == yA) ? 1.f : 0.f, ib = (v == yB) ? 1.f : 0.f;
            float pa = std::exp(RD(logits, oA + v) - lseA), pb = std::exp(RD(logits, oB + v) - lseB);
            WR(dlogits, oA + v, gscale_cf * (a1 * (pa - ia) + a2 * (ib - pa)));
            WR(dlogits, oB + v, gscale_cf * (a1 * (ia - pb) + a2 * (pb - ib)));
        }
        float sf = (a_sens && dist > 1e-6f) ? (gscale_sens / (float)(2 * P_half) / dist) : 0.f;
        for (int d = 0; d < Ds; ++d) {
            float z = RD(rt, rA + d) - RD(rt, rB + d);
            WR(dr, rA + d, sf * z); WR(dr, rB + d, -sf * z);
        }
    }
    ((float*)loss_out.ptr)[0] = (float)loss;
}
void CpuBackend::stable_overflow(Tensor H, Tensor loss_out, Tensor factor_out, float r_max) {
    int B = (int)H.shape[0]; int64_t M = H.numel() / B;
    ((float*)loss_out.ptr)[0] = 0.f;
    for (int b = 0; b < B; ++b) {
        double s2 = 0;
        for (int64_t i = 0; i < M; ++i) { float x = RD(H, (int64_t)b * M + i); s2 += (double)x * x; }
        float norm = (float)std::sqrt(s2), ex = std::max(0.f, norm - r_max);
        ((float*)loss_out.ptr)[0] += ex * ex / (float)B;
        ((float*)factor_out.ptr)[b] = norm > 1e-6f ? ex / norm : 0.f;
    }
}
void CpuBackend::stable_overflow_bwd(Tensor H, Tensor factor, Tensor dH, float gscale) {
    int B = (int)H.shape[0]; int64_t M = H.numel() / B;
    for (int b = 0; b < B; ++b) {
        float c = 2.f * gscale * ((const float*)factor.ptr)[b];
        for (int64_t i = 0; i < M; ++i) WR(dH, (int64_t)b * M + i, c * RD(H, (int64_t)b * M + i));
    }
}
void CpuBackend::ast_dast_soft_agg(Tensor es, Tensor xq, Tensor h_all, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                                   float tau, Tensor m_soft_out) {
    int B = (int)es.shape[0], N = (int)es.shape[1], A = (int)act_idx.shape[1], Ds = (int)h_all.shape[2];
    int WS = (int)cand_s.shape[1], WX = (int)cand_x.shape[1];
    std::vector<float> sc(std::max(WS, WX)), p(std::max(WS, WX));
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) {
        int idx = b * A + a, gi = RII(act_idx, idx);
        for (int pass = 0; pass < 2; ++pass) {
            int W = pass == 0 ? WS : WX, d = pass == 0 ? 32 : 64;
            const Tensor& q = pass == 0 ? es : xq;
            const int32_t* cand = pass == 0 ? (const int32_t*)cand_s.ptr : (const int32_t*)cand_x.ptr;
            float mx = -1e30f;
            for (int c = 0; c < W; ++c) {
                int gj = cand[gi * W + c];
                if (gj == gi) { sc[c] = -1e9f; continue; }
                float s = 0.f;
                for (int k = 0; k < d; ++k) s += RD(q, ((int64_t)b * N + gi) * d + k) * RD(q, ((int64_t)b * N + gj) * d + k);
                sc[c] = s / sqrtf((float)d) / tau;
                mx = std::max(mx, sc[c]);
            }
            float sum = 0.f;
            for (int c = 0; c < W; ++c) { p[c] = std::exp(sc[c] - mx); sum += p[c]; }
            for (int c = 0; c < W; ++c) p[c] /= sum;
            for (int dd = 0; dd < Ds; ++dd) {
                float acc = 0.f;
                for (int c = 0; c < W; ++c) {
                    int gj = cand[gi * W + c];
                    acc += p[c] * RD(h_all, ((int64_t)b * N + gj) * Ds + dd);
                }
                int64_t o = (int64_t)idx * Ds + dd;
                WR(m_soft_out, o, (pass == 0 ? 0.5f : 0.5f) * acc + (pass == 0 ? 0.f : RD(m_soft_out, o)));
            }
        }
    }
}
void CpuBackend::ast_dast_soft_agg_bwd(Tensor grad_m, Tensor es, Tensor xq, Tensor h_all, Tensor act_idx,
                                       Tensor cand_s, Tensor cand_x, float tau, Tensor des32, Tensor dxq32) {
    int B = (int)es.shape[0], N = (int)es.shape[1], A = (int)act_idx.shape[1], Ds = (int)h_all.shape[2];
    int WS = (int)cand_s.shape[1], WX = (int)cand_x.shape[1];
    std::vector<float> sc(std::max(WS, WX)), p(std::max(WS, WX)), dp(std::max(WS, WX));
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) {
        int idx = b * A + a, gi = RII(act_idx, idx);
        for (int pass = 0; pass < 2; ++pass) {
            int W = pass == 0 ? WS : WX, d = pass == 0 ? 32 : 64;
            const Tensor& q = pass == 0 ? es : xq;
            const int32_t* cand = pass == 0 ? (const int32_t*)cand_s.ptr : (const int32_t*)cand_x.ptr;
            float* dq = pass == 0 ? (float*)des32.ptr : (float*)dxq32.ptr;
            float mx = -1e30f;
            for (int c = 0; c < W; ++c) {
                int gj = cand[gi * W + c];
                if (gj == gi) { sc[c] = -1e9f; dp[c] = 0.f; continue; }
                float s = 0.f;
                for (int k = 0; k < d; ++k) s += RD(q, ((int64_t)b * N + gi) * d + k) * RD(q, ((int64_t)b * N + gj) * d + k);
                sc[c] = s / sqrtf((float)d) / tau;
                mx = std::max(mx, sc[c]);
                float v = 0.f;
                for (int dd = 0; dd < Ds; ++dd) v += RD(grad_m, (int64_t)idx * Ds + dd) * RD(h_all, ((int64_t)b * N + gj) * Ds + dd);
                dp[c] = 0.5f * v;
            }
            float sum = 0.f, base = 0.f;
            for (int c = 0; c < W; ++c) { p[c] = std::exp(sc[c] - mx); sum += p[c]; }
            for (int c = 0; c < W; ++c) { p[c] /= sum; base += p[c] * dp[c]; }
            for (int c = 0; c < W; ++c) {
                int gj = cand[gi * W + c];
                if (gj == gi) continue;
                float ds = p[c] * (dp[c] - base) / (sqrtf((float)d) * tau);
                for (int k = 0; k < d; ++k) {
                    dq[((int64_t)b * N + gi) * d + k] += ds * RD(q, ((int64_t)b * N + gj) * d + k);
                    dq[((int64_t)b * N + gj) * d + k] += ds * RD(q, ((int64_t)b * N + gi) * d + k);
                }
            }
        }
    }
}
void CpuBackend::ast_select_neighbors(Tensor pos, Tensor es, Tensor xq, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                                      int k_g, int k_s, int k_x, Tensor nbr) {
    // Matches HIP k_ast_select_neighbors: G/S/X segments select independently (typed edges; same neighbor node may appear
    // in different segments), excluding self, tie-break by (score asc, node id asc, slot asc).
    int B = (int)pos.shape[0], N = (int)pos.shape[1], A = (int)act_idx.shape[1], K = k_g + k_s + k_x;
    int WS = (int)cand_s.shape[1], WX = (int)cand_x.shape[1];
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) {
        int gi = RII(act_idx, b*A + a);
        float xi[3] = {RD(pos, (b*N+gi)*3+0), RD(pos, (b*N+gi)*3+1), RD(pos, (b*N+gi)*3+2)};
        std::vector<std::array<float,3>> gc; gc.reserve(N); // {score, (float)node_id, (float)slot}
        std::vector<std::array<float,3>> raw_g; raw_g.reserve(N);
        for (int n = 0; n < N; ++n) {
            float d2 = 0; for (int j = 0; j < 3; ++j) { float df = xi[j] - RD(pos, (b*N+n)*3+j); d2 += df*df; }
            raw_g.push_back({(n == gi) ? 1e30f : d2, (float)n, (float)n});
        }
        std::sort(raw_g.begin(), raw_g.end(), [](auto& x, auto& y){ if (x[0] != y[0]) return x[0] < y[0]; if (x[1] != y[1]) return x[1] < y[1]; return x[2] < y[2]; });
        int outk = 0;
        for (int k = 0; k < k_g; ++k) WI(nbr, (b*A + a)*K + outk++, (k < (int)raw_g.size() && raw_g[k][0] < 1e29f) ? (int)raw_g[k][1] : gi);

        int32_t* cs = (int32_t*)cand_s.ptr + (int64_t)gi * WS;
        std::vector<std::array<float,3>> sc_vec; sc_vec.reserve(WS);
        for (int c = 0; c < WS; ++c) {
            int n = cs[c]; float s = 0;
            for (int e = 0; e < 32; ++e) s += RD(es, (b*N+gi)*32 + e) * RD(es, (b*N+n)*32 + e);
            sc_vec.push_back({(n == gi) ? 1e30f : -s, (float)n, (float)c});
        }
        std::sort(sc_vec.begin(), sc_vec.end(), [](auto& x, auto& y){ if (x[0] != y[0]) return x[0] < y[0]; if (x[1] != y[1]) return x[1] < y[1]; return x[2] < y[2]; });
        for (int k = 0; k < k_s; ++k) WI(nbr, (b*A + a)*K + outk++, (k < (int)sc_vec.size() && sc_vec[k][0] < 1e29f) ? (int)sc_vec[k][1] : gi);

        int32_t* cx = (int32_t*)cand_x.ptr + (int64_t)gi * WX;
        std::vector<std::array<float,3>> xc_vec; xc_vec.reserve(WX);
        for (int c = 0; c < WX; ++c) {
            int n = cx[c]; float s = 0;
            for (int e = 0; e < 64; ++e) s += RD(xq, (b*N+gi)*64 + e) * RD(xq, (b*N+n)*64 + e);
            xc_vec.push_back({(n == gi) ? 1e30f : -s, (float)n, (float)c});
        }
        std::sort(xc_vec.begin(), xc_vec.end(), [](auto& x, auto& y){ if (x[0] != y[0]) return x[0] < y[0]; if (x[1] != y[1]) return x[1] < y[1]; return x[2] < y[2]; });
        for (int k = 0; k < k_x; ++k) WI(nbr, (b*A + a)*K + outk++, (k < (int)xc_vec.size() && xc_vec[k][0] < 1e29f) ? (int)xc_vec[k][1] : gi);
    }
}

void CpuBackend::ast_edge_feat(Tensor nbr, Tensor act_idx, Tensor pos, Tensor z, Tensor es, Tensor xq, int k_g, int k_s, Tensor out) {
    int B = (int)pos.shape[0], N = (int)pos.shape[1], A = (int)act_idx.shape[1], K = (int)nbr.shape[2];
    (void)k_g; (void)k_s;
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) for (int k = 0; k < K; ++k) {
        int64_t e = (b * A + a) * K + k;
        int gi = RII(act_idx, b * A + a), gj = RII(nbr, e);
        float xi[3], xj[3]; float ddot = 0, ni = 0, nj = 0;
        for (int j = 0; j < 3; ++j) {
            xi[j] = RD(pos, ((int64_t)b*N + gi)*3 + j); xj[j] = RD(pos, ((int64_t)b*N + gj)*3 + j);
            ddot += xi[j]*xj[j]; ni += xi[j]*xi[j]; nj += xj[j]*xj[j];
        }
        float dM = std::acos(std::max(-1.0f, std::min(1.0f, ddot / (std::sqrt(ni*nj) + 1e-12f))));
        float dz2 = 0, r_ij = 0, c_ij = 0;
        for (int q = 0; q < 4; ++q) { float dzq = RD(z, ((int64_t)b*N + gi)*4 + q) - RD(z, ((int64_t)b*N + gj)*4 + q); dz2 += dzq*dzq; }
        for (int q = 0; q < 32; ++q) r_ij += RD(es, ((int64_t)b*N + gi)*32 + q) * RD(es, ((int64_t)b*N + gj)*32 + q);
        for (int q = 0; q < 64; ++q) c_ij += RD(xq, ((int64_t)b*N + gi)*64 + q) * RD(xq, ((int64_t)b*N + gj)*64 + q);
        WR(out, e*16 + 0, dM);
        WR(out, e*16 + 1, std::sqrt(dz2 + 1e-6f));
        WR(out, e*16 + 2, r_ij / 32.0f);
        WR(out, e*16 + 3, c_ij / 8.0f);
        WR(out, e*16 + 4, k < k_g ? 1.0f : 0.0f);
        WR(out, e*16 + 5, (k >= k_g && k < k_g + k_s) ? 1.0f : 0.0f);
        WR(out, e*16 + 6, k >= k_g + k_s ? 1.0f : 0.0f);
        WR(out, e*16 + 7, 1.0f);
        for (int q = 0; q < 4; ++q) WR(out, e*16 + 8 + q, RD(z, ((int64_t)b*N + gi)*4 + q));
        for (int q = 0; q < 4; ++q) WR(out, e*16 + 12 + q, RD(z, ((int64_t)b*N + gj)*4 + q));
    }
}
void CpuBackend::ast_edge_feat_bwd(Tensor d_edge_feat, Tensor nbr, Tensor act_idx, Tensor pos, Tensor z, Tensor es, Tensor xq,
                                   Tensor rev_off, Tensor rev_edges, int n_nodes, int k_g, int k_s,
                                   Tensor dpos, Tensor dz, Tensor des, Tensor dxq) {
    zero(dpos); zero(dz); zero(des); zero(dxq);
    int B = (int)pos.shape[0], A = (int)act_idx.shape[1], K = (int)nbr.shape[2];
    (void)k_g; (void)k_s; (void)rev_off; (void)rev_edges;
    auto accP = [](Tensor t, int64_t idx, float v) { ((float*)t.ptr)[idx] += v; };
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) for (int k = 0; k < K; ++k) {
        int64_t e = ((int64_t)b * A + a) * K + k;
        int gi = RII(act_idx, b * A + a), gj = RII(nbr, e);
        float df[16]; for (int q = 0; q < 16; ++q) df[q] = RD(d_edge_feat, e*16 + q);
        float xi[3], xj[3]; float ddot = 0, ni = 0, nj = 0;
        for (int j = 0; j < 3; ++j) {
            xi[j] = RD(pos, ((int64_t)b*n_nodes + gi)*3 + j); xj[j] = RD(pos, ((int64_t)b*n_nodes + gj)*3 + j);
            ddot += xi[j]*xj[j]; ni += xi[j]*xi[j]; nj += xj[j]*xj[j];
        }
        float rad_i = std::sqrt(ni), rad_j = std::sqrt(nj);
        float u = std::max(-0.9999f, std::min(0.9999f, ddot / (rad_i * rad_j)));
        float denom = std::sqrt(std::max(1e-4f, 1.0f - u*u));
        // d(acos(u))/dxi = -1/sqrt(1-u^2) * (xj/(ri*rj) - u*xi/ri^2)
        for (int j = 0; j < 3; ++j) {
            float dui = -(xj[j] / (rad_i*rad_j) - u * xi[j] / (ni + 1e-20f)) / denom;
            float duj = -(xi[j] / (rad_i*rad_j) - u * xj[j] / (nj + 1e-20f)) / denom;
            accP(dpos, ((int64_t)b*n_nodes + gi)*3 + j, df[0] * dui);
            accP(dpos, ((int64_t)b*n_nodes + gj)*3 + j, df[0] * duj);
        }
        float sum_dz2 = 0;
        for (int q = 0; q < 4; ++q) { float dzq = RD(z, ((int64_t)b*n_nodes + gi)*4 + q) - RD(z, ((int64_t)b*n_nodes + gj)*4 + q); sum_dz2 += dzq*dzq; }
        float dZn = std::sqrt(sum_dz2 + 1e-6f);
        for (int q = 0; q < 4; ++q) {
            float dzq = RD(z, ((int64_t)b*n_nodes + gi)*4 + q) - RD(z, ((int64_t)b*n_nodes + gj)*4 + q);
            float g_z = df[1] * dzq / dZn + df[8 + q];
            float gz_j = -df[1] * dzq / dZn + df[12 + q];
            accP(dz, ((int64_t)b*n_nodes + gi)*4 + q, g_z);
            accP(dz, ((int64_t)b*n_nodes + gj)*4 + q, gz_j);
        }
        for (int q = 0; q < 32; ++q) {
            float ei = RD(es, ((int64_t)b*n_nodes + gi)*32 + q), ej = RD(es, ((int64_t)b*n_nodes + gj)*32 + q);
            accP(des, ((int64_t)b*n_nodes + gi)*32 + q, df[2] * ej / 32.0f);
            accP(des, ((int64_t)b*n_nodes + gj)*32 + q, df[2] * ei / 32.0f);
        }
        for (int q = 0; q < 64; ++q) {
            float xi_q = RD(xq, ((int64_t)b*n_nodes + gi)*64 + q), xj_q = RD(xq, ((int64_t)b*n_nodes + gj)*64 + q);
            accP(dxq, ((int64_t)b*n_nodes + gi)*64 + q, df[3] * xj_q / 8.0f);
            accP(dxq, ((int64_t)b*n_nodes + gj)*64 + q, df[3] * xi_q / 8.0f);
        }
    }
}

void CpuBackend::ast_build_reverse_csr(Tensor nbr, int n_nodes, Tensor rev_off, Tensor rev_edges) {
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], K = (int)nbr.shape[2];
    int A_K = A * K;
    std::vector<std::vector<int>> lists((size_t)B * (n_nodes + 1));
    for (int b = 0; b < B; ++b) for (int e = 0; e < A_K; ++e) {
        int g = RII(nbr, b * A_K + e);
        if (g >= 0 && g < n_nodes) lists[b * (n_nodes + 1) + g].push_back(b * A_K + e);
    }
    for (int b = 0; b < B; ++b) {
        int cur = 0;
        WI(rev_off, b * (n_nodes + 1), 0);
        for (int g = 0; g < n_nodes; ++g) {
            WI(rev_off, b * (n_nodes + 1) + g, cur);
            for (int e : lists[b * (n_nodes + 1) + g]) WI(rev_edges, b * A_K + cur++, e);
        }
        WI(rev_off, b * (n_nodes + 1) + n_nodes, cur);
    }
}

void CpuBackend::ast_agg_fwd(Tensor h_all, Tensor nbr, Tensor w_edge, Tensor w_rel, Tensor d_rel, Tensor agg_cat, int k_g, int k_s) {
    int B = (int)nbr.shape[0], N = (int)h_all.shape[1], A = (int)nbr.shape[1], Ds = (int)h_all.shape[2], K = (int)nbr.shape[2];
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) for (int d = 0; d < Ds; ++d) {
        float acc[3] = {0, 0, 0};
        for (int k = 0; k < K; ++k) {
            int ba = b * A + a, e = ba * K + k;
            float m = 0;
            for (int r = 0; r < 7; ++r) m += RD(w_rel, e*7 + r) * RD(d_rel, r*Ds + d);
            int gj = RII(nbr, e);
            float contrib = RD(w_edge, ba*K + k) * m * RD(h_all, ((int64_t)b*N + gj)*Ds + d);
            int bk = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
            acc[bk] += contrib;
        }
        int64_t ba = (int64_t)b * A + a;
        WR(agg_cat, (ba * 3 + 0)*Ds + d, acc[0]);
        WR(agg_cat, (ba * 3 + 1)*Ds + d, acc[1]);
        WR(agg_cat, (ba * 3 + 2)*Ds + d, acc[2]);
    }
}
void CpuBackend::ast_agg_bwd(Tensor dagg_cat, Tensor h_all, Tensor nbr, Tensor w_edge, Tensor w_rel, Tensor d_rel,
                             Tensor rev_off, Tensor rev_edges, int n_nodes, int k_g, int k_s,
                             Tensor dh_all_f32, Tensor dw_edge, Tensor dw_rel, Tensor dd_rel_f32) {
    (void)rev_off; (void)rev_edges;
    zero(dh_all_f32);
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], Ds = (int)h_all.shape[2], K = (int)nbr.shape[2];
    for (int b = 0; b < B; ++b) for (int a = 0; a < A; ++a) for (int k = 0; k < K; ++k) {
        int ba = b * A + a, e = ba * K + k, gj = RII(nbr, e);
        int bk = (k < k_g) ? 0 : ((k < k_g + k_s) ? 1 : 2);
        float s_we = 0;
        std::vector<float> k_row(Ds);
        for (int d = 0; d < Ds; ++d) {
            float m = 0;
            for (int r = 0; r < 7; ++r) m += RD(w_rel, e*7 + r) * RD(d_rel, r*Ds + d);
            float G = RD(dagg_cat, (ba*3 + bk)*Ds + d);
            float hv = RD(h_all, ((int64_t)b*n_nodes + gj)*Ds + d);
            float we = RD(w_edge, ba*K + k);
            k_row[d] = we * G * hv;
            ((float*)dh_all_f32.ptr)[((int64_t)b*n_nodes + gj)*Ds + d] += we * m * G;
            s_we += G * m * hv;
        }
        WR(dw_edge, ba*K + k, s_we);
        for (int r = 0; r < 7; ++r) {
            float s_wr = 0, wr_e = RD(w_rel, e*7 + r);
            for (int d = 0; d < Ds; ++d) {
                s_wr += k_row[d] * RD(d_rel, r*Ds + d);
                ((float*)dd_rel_f32.ptr)[r*Ds + d] += wr_e * k_row[d];
            }
            WR(dw_rel, e*7 + r, s_wr);
        }
    }
}

void CpuBackend::age_select_active(Tensor scores, int A, Tensor out) {
    int B = (int)scores.shape[0], N = (int)scores.shape[1];
    for (int b = 0; b < B; ++b) {
        std::vector<std::pair<float,int>> v(N);
        for (int n = 0; n < N; ++n) v[n] = {-RD(scores, b*N + n), n}; // highest score first, tie smaller node id
        std::sort(v.begin(), v.end());
        for (int a = 0; a < A; ++a) WI(out, b*A + a, v[a].second);
    }
}
void CpuBackend::gather_nodes(Tensor full, Tensor idx, Tensor out) {
    int B = (int)full.shape[0], N = (int)full.shape[1], M = (int)idx.shape[1], Ds = (int)full.shape[2];
    for (int b = 0; b < B; ++b) for (int m = 0; m < M; ++m) {
        int j = RII(idx, b*M + m);
        for (int d = 0; d < Ds; ++d) WR(out, ((int64_t)b*M + m)*Ds + d, RD(full, ((int64_t)b*N + j)*Ds + d));
    }
}
void CpuBackend::scatter_set_nodes(Tensor full, Tensor idx, Tensor vals) {
    int B = (int)full.shape[0], N = (int)full.shape[1], M = (int)idx.shape[1], Ds = (int)full.shape[2];
    for (int b = 0; b < B; ++b) for (int m = 0; m < M; ++m) {
        int j = RII(idx, b*M + m);
        for (int d = 0; d < Ds; ++d) WR(full, ((int64_t)b*N + j)*Ds + d, RD(vals, ((int64_t)b*M + m)*Ds + d));
    }
}

void CpuBackend::rational_sxpl(Tensor input, Tensor ast, Tensor overlap, Tensor output) {
    Tensor u(nullptr, DType::BF16, {input.shape[0], input.shape[1]}, true);
    u.ptr = std::malloc((size_t)u.nbytes());
    add(input, ast, u); add_(u, overlap);
    int C = (int)input.shape.back();
    std::vector<float> ha(20, 0.f), hb(20, 0.f), hg(C, 1.f), hsh(C, 0.f);
    for (int g = 0; g < 4; ++g) { ha[g*5 + 1] = 1.f; hb[g*5 + 0] = 0.46f; }
    Tensor ta(ha.data(), DType::F32, {4, 5}, true), tb(hb.data(), DType::F32, {4, 5}, true), tg(hg.data(), DType::F32, {C}, true), tsh(hsh.data(), DType::F32, {C}, true);
    rational_fwd(u, ta, tb, tg, tsh, output, 0.05f);
    std::free(u.ptr);
}
void CpuBackend::folding_map(Tensor coordinates, Tensor latent, Tensor folded) { (void)latent; sphere_project(coordinates, folded, 1e-6f); }
void CpuBackend::overlap_reduce(Tensor states, Tensor groups, Tensor output) {
    int B = (int)states.shape[0], N = (int)states.shape[1], Ds = (int)states.shape[2], G = (int)output.shape[1];
    for (int b = 0; b < B; ++b) for (int g = 0; g < G; ++g) {
        std::vector<float> sum(Ds, 0.f); int cnt = 0;
        for (int n = 0; n < N; ++n) if (RII(groups, b*N + n) == g) {
            ++cnt; for (int d = 0; d < Ds; ++d) sum[d] += RD(states, ((int64_t)b*N + n)*Ds + d);
        }
        for (int d = 0; d < Ds; ++d) WR(output, ((int64_t)b*G + g)*Ds + d, cnt ? sum[d] / cnt : 0.f);
    }
}
void CpuBackend::propagate(Tensor states, Tensor topology, Tensor output) {
    int B = (int)states.shape[0], N = (int)states.shape[1], Ds = (int)states.shape[2], K = (int)topology.shape[2];
    for (int b = 0; b < B; ++b) for (int n = 0; n < N; ++n) for (int d = 0; d < Ds; ++d) {
        float s = 0;
        for (int k = 0; k < K; ++k) { int j = RII(topology, ((int64_t)b*N + n)*K + k); s += RD(states, ((int64_t)b*N + j)*Ds + d); }
        WR(output, ((int64_t)b*N + n)*Ds + d, s / K);
    }
}

// v0.4 G1: host reference for per-edge discrete curvature proxy (must match kernels/propagation k_ast_edge_curv).
void CpuBackend::ast_edge_curv(Tensor pos, Tensor act_idx, Tensor nbr, Tensor out) {
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], K = (int)nbr.shape[2], N = (int)pos.shape[1];
    std::vector<float> sp((size_t)K * 3), scos(K);
    for (int ba = 0; ba < B * A; ++ba) {
        int b = ba / A;
        int gi = RII(act_idx, ba);
        for (int k = 0; k < K; ++k) {
            int gm = RII(nbr, (int64_t)ba * K + k);
            int64_t pb = ((int64_t)b * N + gm) * 3;
            float x = RD(pos, pb), y = RD(pos, pb + 1), z = RD(pos, pb + 2);
            float n = 1.0f / std::sqrt(x * x + y * y + z * z + 1e-12f);
            sp[(size_t)k * 3 + 0] = x * n; sp[(size_t)k * 3 + 1] = y * n; sp[(size_t)k * 3 + 2] = z * n;
        }
        int64_t pib = ((int64_t)b * N + gi) * 3;
        float ix = RD(pos, pib), iy = RD(pos, pib + 1), iz = RD(pos, pib + 2);
        float ni = 1.0f / std::sqrt(ix * ix + iy * iy + iz * iz + 1e-12f);
        ix *= ni; iy *= ni; iz *= ni;
        for (int k = 0; k < K; ++k) scos[k] = ix * sp[(size_t)k * 3] + iy * sp[(size_t)k * 3 + 1] + iz * sp[(size_t)k * 3 + 2];
        for (int k = 0; k < K; ++k) {
            int gj = RII(nbr, (int64_t)ba * K + k);
            int n_close = 0, n_tot = 0;
            float jx = sp[(size_t)k * 3], jy = sp[(size_t)k * 3 + 1], jz = sp[(size_t)k * 3 + 2];
            for (int m = 0; m < K; ++m) {
                if (m == k || RII(nbr, (int64_t)ba * K + m) == gj) continue;
                float c_jm = jx * sp[(size_t)m * 3] + jy * sp[(size_t)m * 3 + 1] + jz * sp[(size_t)m * 3 + 2];
                if (c_jm >= scos[k]) ++n_close;
                ++n_tot;
            }
            float c = (n_tot > 0) ? (2.0f * (float)n_close / (float)n_tot - 1.0f) : 0.0f;
            WR(out, (int64_t)ba * K + k, c);
        }
    }
}
void CpuBackend::curv_add_fwd(Tensor curv, Tensor w, Tensor x, Tensor out) {
    int64_t D = x.shape.back(), E = x.numel() / D;
    for (int64_t e = 0; e < E; ++e) {
        float c = RD(curv, e);
        for (int64_t d = 0; d < D; ++d)
            WR(out, e * D + d, RD(x, e * D + d) + c * RD(w, d));
    }
}
void CpuBackend::curv_add_bwd(Tensor dout, Tensor curv, Tensor dw_acc) {
    int64_t D = dout.shape.back(), E = dout.numel() / D;
    float* dw = (float*)dw_acc.ptr;
    for (int64_t e = 0; e < E; ++e) {
        float c = RD(curv, e);
        for (int64_t d = 0; d < D; ++d) dw[d] += c * RD(dout, e * D + d);
    }
}
void CpuBackend::dual_update_fwd(Tensor S_old, Tensor F_old, Tensor h_k, Tensor pre, Tensor v_split, Tensor a_slow,
                                 Tensor a_fast, Tensor outS, Tensor outF) {
    int64_t D = h_k.shape.back(), M = h_k.numel() / D;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t d = 0; d < D; ++d) {
            int64_t i = m * D + d;
            float so = RD(S_old, i), fo = RD(F_old, i), hk = RD(h_k, i);
            float beta = RD(pre, i); beta = (float)Backend::bf16_bits_to_f32(Backend::f32_to_bf16_bits(sigf(beta)));
            float g = std::tanh(RD(v_split, d));
            float lam_s = 1.0f - sigf(RD(a_slow, d));
            float lam_f = 1.0f - sigf(RD(a_fast, d));
            float e = hk - (so + fo);
            WR(outS, i, lam_s * so + beta * (1.0f - g) * e);
            WR(outF, i, lam_f * fo + beta * g * e);
        }
    }
}
void CpuBackend::dual_update_bwd(Tensor gS, Tensor gF, Tensor S_old, Tensor F_old, Tensor h_k, Tensor pre,
                                 Tensor v_split, Tensor a_slow, Tensor a_fast,
                                 Tensor dS, Tensor dF, Tensor dhk, Tensor dpre, Tensor dw_v, Tensor dw_as, Tensor dw_af) {
    int64_t D = h_k.shape.back(), M = h_k.numel() / D;
    float* dv = (float*)dw_v.ptr; float* das = (float*)dw_as.ptr; float* daf = (float*)dw_af.ptr;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t d = 0; d < D; ++d) {
            int64_t i = m * D + d;
            float gs = RD(gS, i), gf = RD(gF, i);
            float so = RD(S_old, i), fo = RD(F_old, i), hk = RD(h_k, i);
            float beta = RD(pre, i); beta = (float)Backend::bf16_bits_to_f32(Backend::f32_to_bf16_bits(sigf(beta)));
            float g = std::tanh(RD(v_split, d));
            float ds = sigf(RD(a_slow, d)), df = sigf(RD(a_fast, d));
            float lam_s = 1.0f - ds, lam_f = 1.0f - df;
            float e = hk - (so + fo);
            float bs = beta * (1.0f - g), bf_ = beta * g;
            float de = bs * gs + bf_ * gf;
            WR(dS, i, lam_s * gs - de);
            WR(dF, i, lam_f * gf - de);
            WR(dhk, i, de);
            float dbs = gs * e, dbf = gf * e;
            float dbeta = dbs * (1.0f - g) + dbf * g;
            WR(dpre, i, dbeta * beta * (1.0f - beta));
            float dg = beta * (dbf - dbs);
            dv[d] += dg * (1.0f - g * g);
            das[d] += gs * so * (-ds * (1.0f - ds));
            daf[d] += gf * fo * (-df * (1.0f - df));
        }
    }
}

} // namespace sxpl

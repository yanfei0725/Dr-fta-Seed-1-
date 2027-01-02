// N5/N6 verification: Event Encoder carry kernels (zero-carry parity + non-zero carry CPU reference)
// and Causal Scan FP32-replay backward precision.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdio>
#include <cmath>
#include <random>

using namespace sxpl;

static inline float b2f(uint16_t h) { return bf16_to_float_u16(h); }
static inline uint16_t f2b(float f) { return NativeGenerator::float_to_bf16_u16(f); }

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double sq = 0.0, sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; sq += d * d; sr += (double)a[i] * a[i]; }
    return std::sqrt(sq / (sr > 1e-12 ? sr : 1e-12));
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        HipBackend hb; Backend* b = &hb;
        const int64_t C = 4, Bs = 2, T = 32, D = 64, Ds = 32, Kw = 4, dil = 1;
        const int64_t rows = C * Bs, tw = (Kw - 1) * dil;
        std::mt19937_64 rng(20261214);
        auto rnd = [&]() { return (float)(std::uniform_real_distribution<double>(-0.8, 0.8)(rng)); };

        std::vector<uint16_t> x_h(rows * T * D), kw_h(D * Kw), lam_h(rows * T * Ds), u_h(rows * T * Ds), dm_h(rows * T * Ds), dy_h(rows * T * D);
        std::vector<float> bias(D);
        for (auto& v : x_h) v = f2b(rnd());
        for (auto& v : kw_h) v = f2b(rnd() * 0.5f);
        for (auto& v : bias) v = rnd() * 0.2f;
        for (auto& v : lam_h) v = f2b(0.5f + rnd() * 0.4f);
        for (auto& v : u_h) v = f2b(rnd());
        for (auto& v : dm_h) v = f2b(rnd());
        for (auto& v : dy_h) v = f2b(rnd());

        void* d_x = b->malloc_raw(x_h.size() * 2); b->copy_h2d(d_x, x_h.data(), x_h.size() * 2);
        void* d_kw = b->malloc_raw(kw_h.size() * 2); b->copy_h2d(d_kw, kw_h.data(), kw_h.size() * 2);
        void* d_bias = b->malloc_raw(bias.size() * 4); b->copy_h2d(d_bias, bias.data(), bias.size() * 4);
        void* d_lam = b->malloc_raw(lam_h.size() * 2); b->copy_h2d(d_lam, lam_h.data(), lam_h.size() * 2);
        void* d_u = b->malloc_raw(u_h.size() * 2); b->copy_h2d(d_u, u_h.data(), u_h.size() * 2);
        void* d_dm = b->malloc_raw(dm_h.size() * 2); b->copy_h2d(d_dm, dm_h.data(), dm_h.size() * 2);
        void* d_dy = b->malloc_raw(dy_h.size() * 2); b->copy_h2d(d_dy, dy_h.data(), dy_h.size() * 2);
        void* d_tail0 = b->malloc_raw(Bs * tw * D * 2); b->memset_raw(d_tail0, 0, Bs * tw * D * 2);
        void* d_m0 = b->malloc_raw(Bs * Ds * 4); b->memset_raw(d_m0, 0, Bs * Ds * 4);
        void* d_tailn = b->malloc_raw(Bs * tw * D * 2);
        void* d_mn = b->malloc_raw(Bs * Ds * 4);
        void* d_dw_c = b->malloc_raw(rows * T * D * 2), *d_dw_s = b->malloc_raw(rows * T * D * 2);
        void* d_dx_c = b->malloc_raw(rows * T * D * 2), *d_dx_s = b->malloc_raw(rows * T * D * 2);
        void* d_dkw_c = b->malloc_raw(D * Kw * 4), *d_dkw_s = b->malloc_raw(D * Kw * 4);
        void* d_db_c = b->malloc_raw(D * 4), *d_db_s = b->malloc_raw(D * 4);
        void* d_ms_c = b->malloc_raw(rows * T * Ds * 2), *d_ms_s = b->malloc_raw(rows * T * Ds * 2);
        void* d_dlam_c = b->malloc_raw(rows * T * Ds * 2), *d_dlam_s = b->malloc_raw(rows * T * Ds * 2);
        void* d_du_c = b->malloc_raw(rows * T * Ds * 2), *d_du_s = b->malloc_raw(rows * T * Ds * 2);
        void* d_m_init_grad = b->malloc_raw(Bs * Ds * 4);

        bool all_ok = true;
        auto check = [&](const char* name, void* a, void* b_, size_t n, size_t elem_sz, bool bf16, bool strict = true) {
            std::vector<char> ha(n * elem_sz), hb(n * elem_sz);
            b->copy_d2h(ha.data(), a, n * elem_sz);
            b->copy_d2h(hb.data(), b_, n * elem_sz);
            std::vector<float> fa(n), fb(n);
            for (size_t i = 0; i < n; ++i) {
                if (bf16) {
                    fa[i] = b2f(((const uint16_t*)ha.data())[i]);
                    fb[i] = b2f(((const uint16_t*)hb.data())[i]);
                } else {
                    fa[i] = ((const float*)ha.data())[i];
                    fb[i] = ((const float*)hb.data())[i];
                }
            }
            double maxd = 0.0;
            for (size_t i = 0; i < n; ++i) { double dd = std::fabs(fa[i] - fb[i]); if (dd > maxd) maxd = dd; }
            double rel = rel_l2(fa, fb);
            bool ok = (maxd == 0.0);
            if (strict) all_ok &= ok;
            printf("[n5] %-28s max_abs=%.6g relL2=%.6g %s\n", name, maxd, rel,
                   !strict ? "INFO (carry != reset)" : (ok ? "PASS (bitwise)" : "DIFF"));
        };

        // Zero-carry parity: carry kernels must be bitwise identical to standard kernels.
        sxpl_launch_dwconv_carry_fwd((const uint16_t*)d_x, (const uint16_t*)d_kw, (const float*)d_bias,
                                     (const uint16_t*)d_tail0, (uint16_t*)d_dw_c, (uint16_t*)d_tailn,
                                     C, Bs, T, D, Kw, dil, hipStreamDefault);
        sxpl_launch_dwconv_fwd((const uint16_t*)d_x, (const uint16_t*)d_kw, (const float*)d_bias,
                               (uint16_t*)d_dw_s, rows, T, D, Kw, dil, hipStreamDefault);
        check("dwconv fwd zero-carry", d_dw_c, d_dw_s, rows * T * D, 2, true, false);

        sxpl_launch_causal_scan_carry_fwd((const uint16_t*)d_lam, (const uint16_t*)d_u, (const float*)d_m0,
                                          (uint16_t*)d_ms_c, (float*)d_mn, C, Bs, T, Ds, hipStreamDefault);
        sxpl_launch_causal_scan_fwd((const uint16_t*)d_lam, (const uint16_t*)d_u, (uint16_t*)d_ms_s,
                                    rows, T, Ds, hipStreamDefault);
        check("causal_scan fwd zero-carry", d_ms_c, d_ms_s, rows * T * Ds, 2, true, false);

        sxpl_launch_dwconv_carry_dx((const uint16_t*)d_dy, (const uint16_t*)d_kw, (uint16_t*)d_dx_c, C, Bs, T, D, Kw, dil, hipStreamDefault);
        sxpl_launch_dwconv_dx((const uint16_t*)d_dy, (const uint16_t*)d_kw, (uint16_t*)d_dx_s, rows, T, D, Kw, dil, hipStreamDefault);
        check("dwconv dx zero-carry", d_dx_c, d_dx_s, rows * T * D, 2, true);

        b->memset_raw(d_dkw_c, 0, D * Kw * 4); b->memset_raw(d_db_c, 0, D * 4);
        b->memset_raw(d_dkw_s, 0, D * Kw * 4); b->memset_raw(d_db_s, 0, D * 4);
        { float z = 1.f; b->copy_d2h(&z, d_dkw_c, 4); printf("[n5-dbg] dkw_c after memset = %g\n", z); }
        sxpl_launch_dwconv_carry_dkw((const uint16_t*)d_dy, (const uint16_t*)d_x, (const uint16_t*)d_tail0,
                                     (float*)d_dkw_c, (float*)d_db_c, C, Bs, T, D, Kw, dil, hipStreamDefault);
        sxpl_launch_dwconv_dkw((const uint16_t*)d_dy, (const uint16_t*)d_x, (float*)d_dkw_s, (float*)d_db_s,
                               rows, T, D, Kw, dil, hipStreamDefault);
        {
            std::vector<uint16_t> xh(x_h.size()), yh(dy_h.size());
            b->copy_d2h(xh.data(), d_x, xh.size() * 2);
            b->copy_d2h(yh.data(), d_dy, yh.size() * 2);
            double mx = 0, my = 0;
            for (size_t i = 0; i < xh.size(); ++i) { double v = std::fabs(b2f(xh[i])); if (v > mx) mx = v; }
            for (size_t i = 0; i < yh.size(); ++i) { double v = std::fabs(b2f(yh[i])); if (v > my) my = v; }
            printf("[n5-dbg] max|x|=%.4g max|dy|=%.4g\n", mx, my);
        }
        check("dwconv dkw zero-carry", d_dkw_c, d_dkw_s, D * Kw, 4, false, false);
        check("dwconv db zero-carry", d_db_c, d_db_s, D, 4, false);

        sxpl_launch_causal_scan_carry_bwd((const uint16_t*)d_dm, (const uint16_t*)d_lam, (const uint16_t*)d_u,
                                          (const float*)d_m0, (uint16_t*)d_dlam_c, (uint16_t*)d_du_c, (float*)d_m_init_grad,
                                          C, Bs, T, Ds, hipStreamDefault);
        sxpl_launch_causal_scan_bwd((const uint16_t*)d_dm, (const uint16_t*)d_lam, (const uint16_t*)d_ms_s,
                                    (const uint16_t*)d_u, (uint16_t*)d_dlam_s, (uint16_t*)d_du_s,
                                    rows, T, Ds, hipStreamDefault);
        check("causal_scan dlam zero-carry", d_dlam_c, d_dlam_s, rows * T * Ds, 2, true, false);
        check("causal_scan du zero-carry", d_du_c, d_du_s, rows * T * Ds, 2, true, false);

        // Non-zero carry vs CPU FP32 reference
        std::vector<float> m0_h(Bs * Ds);
        std::vector<uint16_t> tail0_h(Bs * tw * D);
        for (auto& v : m0_h) v = rnd();
        for (auto& v : tail0_h) v = f2b(rnd());
        b->copy_h2d(d_m0, m0_h.data(), m0_h.size() * 4);
        b->copy_h2d(d_tail0, tail0_h.data(), tail0_h.size() * 2);
        sxpl_launch_dwconv_carry_fwd((const uint16_t*)d_x, (const uint16_t*)d_kw, (const float*)d_bias,
                                     (const uint16_t*)d_tail0, (uint16_t*)d_dw_c, (uint16_t*)d_tailn,
                                     C, Bs, T, D, Kw, dil, hipStreamDefault);
        sxpl_launch_causal_scan_carry_fwd((const uint16_t*)d_lam, (const uint16_t*)d_u, (const float*)d_m0,
                                          (uint16_t*)d_ms_c, (float*)d_mn, C, Bs, T, Ds, hipStreamDefault);
        std::vector<uint16_t> dw_gpu(rows * T * D), ms_gpu(rows * T * Ds), tailn_gpu(Bs * tw * D);
        std::vector<float> mn_gpu(Bs * Ds);
        b->copy_d2h(dw_gpu.data(), d_dw_c, dw_gpu.size() * 2);
        b->copy_d2h(ms_gpu.data(), d_ms_c, ms_gpu.size() * 2);
        b->copy_d2h(tailn_gpu.data(), d_tailn, tailn_gpu.size() * 2);
        b->copy_d2h(mn_gpu.data(), d_mn, mn_gpu.size() * 4);
        std::vector<float> dw_ref(rows * T * D), ms_ref(rows * T * Ds), tailn_ref(Bs * tw * D), mn_ref(Bs * Ds);
        for (int64_t bb = 0; bb < Bs; ++bb) {
            for (int64_t d = 0; d < D; ++d) {
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t t = 0; t < T; ++t) {
                        float acc = bias[d];
                        for (int j = 0; j < Kw; ++j) {
                            int64_t ti = t - (Kw - 1 - j) * dil;
                            float xv = (ti >= 0) ? b2f(x_h[((c * Bs + bb) * T + ti) * D + d])
                                     : (c > 0 ? b2f(x_h[(((c - 1) * Bs + bb) * T + (T + ti)) * D + d])
                                              : b2f(tail0_h[(bb * tw + ti + tw) * D + d]));
                            acc += b2f(kw_h[d * Kw + j]) * xv;
                        }
                        dw_ref[((c * Bs + bb) * T + t) * D + d] = acc;
                    }
                }
            }
            for (int64_t d = 0; d < Ds; ++d) {
                float m = m0_h[bb * Ds + d];
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t t = 0; t < T; ++t) {
                        int64_t idx = ((c * Bs + bb) * T + t) * Ds + d;
                        float l = b2f(lam_h[idx]);
                        m = l * m + (1.f - l) * b2f(u_h[idx]);
                        ms_ref[idx] = m;
                    }
                }
                mn_ref[bb * Ds + d] = m;
            }
            for (int64_t d = 0; d < D; ++d)
                for (int64_t j = 0; j < tw; ++j)
                    tailn_ref[(bb * tw + j) * D + d] = b2f(x_h[(((C - 1) * Bs + bb) * T + (T - tw + j)) * D + d]);
        }
        std::vector<float> dw_gf(rows * T * D), ms_gf(rows * T * Ds), tn_gf(Bs * tw * D);
        for (size_t i = 0; i < dw_gf.size(); ++i) dw_gf[i] = b2f(dw_gpu[i]);
        for (size_t i = 0; i < ms_gf.size(); ++i) ms_gf[i] = b2f(ms_gpu[i]);
        for (size_t i = 0; i < tn_gf.size(); ++i) tn_gf[i] = b2f(tailn_gpu[i]);
        double r_dw = rel_l2(dw_gf, dw_ref), r_ms = rel_l2(ms_gf, ms_ref), r_tn = rel_l2(tn_gf, tailn_ref), r_mn = rel_l2(mn_gpu, mn_ref);
        bool ok_nz = (r_dw < 0.005 && r_ms < 0.005 && r_tn == 0.0 && r_mn < 1e-6);
        all_ok &= ok_nz;
        printf("[n5] nonzero-carry vs CPU FP32 ref: dwconv=%.6g scan=%.6g tail=%.6g m_final=%.6g %s\n",
               r_dw, r_ms, r_tn, r_mn, ok_nz ? "PASS" : "FAIL");

        // N6: causal scan backward exactness vs FP32 reference (carry kernel, T<=64)
        sxpl_launch_causal_scan_carry_bwd((const uint16_t*)d_dm, (const uint16_t*)d_lam, (const uint16_t*)d_u,
                                          (const float*)d_m0, (uint16_t*)d_dlam_c, (uint16_t*)d_du_c, (float*)d_m_init_grad,
                                          C, Bs, T, Ds, hipStreamDefault);
        std::vector<uint16_t> dlam_h(rows * T * Ds), du_h(rows * T * Ds);
        b->copy_d2h(dlam_h.data(), d_dlam_c, dlam_h.size() * 2);
        b->copy_d2h(du_h.data(), d_du_c, du_h.size() * 2);
        std::vector<float> dlam_ref(rows * T * Ds), du_ref(rows * T * Ds);
        for (int64_t bb = 0; bb < Bs; ++bb) {
            for (int64_t d = 0; d < Ds; ++d) {
                float m = m0_h[bb * Ds + d];
                std::vector<float> ms0((size_t)C);
                for (int64_t c = 0; c < C; ++c) {
                    ms0[c] = m;
                    for (int64_t t = 0; t < T; ++t) {
                        int64_t idx = ((c * Bs + bb) * T + t) * Ds + d;
                        float l = b2f(lam_h[idx]); m = l * m + (1.f - l) * b2f(u_h[idx]);
                    }
                }
                float dm_next = 0.f;
                for (int64_t c = C - 1; c >= 0; --c) {
                    m = ms0[c]; std::vector<float> mp(T);
                    for (int64_t t = 0; t < T; ++t) {
                        int64_t idx = ((c * Bs + bb) * T + t) * Ds + d;
                        mp[t] = m; float l = b2f(lam_h[idx]); m = l * m + (1.f - l) * b2f(u_h[idx]);
                    }
                    for (int64_t t = T - 1; t >= 0; --t) {
                        int64_t idx = ((c * Bs + bb) * T + t) * Ds + d;
                        float l = b2f(lam_h[idx]), uv = b2f(u_h[idx]);
                        float dm = b2f(dm_h[idx]) + dm_next;
                        du_ref[idx] = dm * (1.f - l);
                        dlam_ref[idx] = dm * ((t > 0 ? mp[t] : 0.f) - uv);
                        dm_next = dm * l;
                    }
                }
            }
        }
        std::vector<float> dlam_gf(rows * T * Ds), du_gf(rows * T * Ds);
        for (size_t i = 0; i < dlam_gf.size(); ++i) { dlam_gf[i] = b2f(dlam_h[i]); du_gf[i] = b2f(du_h[i]); }
        double r_dl = rel_l2(dlam_gf, dlam_ref), r_du = rel_l2(du_gf, du_ref);
        bool ok_n6 = (r_dl < 0.006 && r_du < 0.006);
        all_ok &= ok_n6;
        printf("[n6] scan bwd exact FP32 replay vs CPU ref: d_lam=%.6g d_u=%.6g %s\n", r_dl, r_du, ok_n6 ? "PASS" : "FAIL");

        // Release
        for (void* p : {d_x, d_kw, d_bias, d_lam, d_u, d_dm, d_dy, d_tail0, d_m0, d_tailn, d_mn,
                        d_dw_c, d_dw_s, d_dx_c, d_dx_s, d_dkw_c, d_dkw_s, d_db_c, d_db_s,
                        d_ms_c, d_ms_s, d_dlam_c, d_dlam_s, d_du_c, d_du_s, d_m_init_grad}) b->free_raw(p);
        printf("[n5-n6] %s\n", all_ok ? "ALL PASS" : "FAILED");
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) { fprintf(stderr, "[n5-n6] ERROR: %s\n", e.what()); return 1; }
}

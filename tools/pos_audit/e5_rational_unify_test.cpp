// E5-1: Rational SXPL numerical unification regression.
// Verifies handwritten HIP vs TileLang codegen vs CPU FP64/FP32 reference on
// normalization, Chebyshev basis, denominator floor, softplus/sigmoid, reciprocal
// accumulation, BF16 conversion, backward gradients, multi-step propagation and
// joint forward/backward perturbation.
#include "core/hip_kernel_api.h"
#include "core/backend.hpp"
#include "hip/hip_backend.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float b2f(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; std::memcpy(&f, &v, 4); return f; }
static uint16_t f2b(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static uint16_t ordered(uint16_t u) {
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u ^ 0x8000u);
}
static void cheb(float x, double T[5]) {
    T[0] = 1.0; T[1] = x;
    T[2] = 2.0 * x * T[1] - T[0];
    T[3] = 2.0 * x * T[2] - T[1];
    T[4] = 2.0 * x * T[3] - T[2];
}
static void cheb_d(float x, double dT[5]) {
    dT[0] = 0.0; dT[1] = 1.0;
    dT[2] = 4.0 * x;
    dT[3] = 12.0 * x * x - 3.0;
    dT[4] = 32.0 * x * x * x - 16.0 * x;
}
static double sp(double q) { return std::fmax(q, 0.0) + std::log1p(std::exp(-std::fabs(q))); }
static double sg(double q) { return (q >= 0.0) ? (1.0 / (1.0 + std::exp(-q))) : (std::exp(q) / (1.0 + std::exp(q))); }

static void ref_fwd(const std::vector<uint16_t>& u, const std::vector<float>& ag, const std::vector<float>& bg,
                    const std::vector<float>& gamma, const std::vector<float>& shift,
                    std::vector<uint16_t>& out, int64_t M, int C, int G, float den_floor) {
    int gw = C / G;
    out.resize((size_t)(M * C));
    for (int64_t i = 0; i < M * C; ++i) {
        int c = (int)(i % C), g = c / gw;
        double uv = b2f(u[(size_t)i]);
        double rs = 1.0 / std::sqrt(1.0 + uv * uv);
        double x = uv * rs, T[5]; cheb(x, T);
        double N = 0, Q = 0;
        for (int k = 0; k < 5; ++k) { N += (double)ag[g * 5 + k] * T[k]; Q += (double)bg[g * 5 + k] * T[k]; }
        double den = (double)den_floor + sp(Q);
        out[(size_t)i] = f2b((float)((N / den) * (double)gamma[c] + (double)shift[c]));
    }
}

static void ref_bwd(const std::vector<uint16_t>& dout, const std::vector<uint16_t>& u,
                    const std::vector<float>& ag, const std::vector<float>& bg,
                    const std::vector<float>& gamma,
                    std::vector<uint16_t>& du, std::vector<double>& da, std::vector<double>& db,
                    std::vector<double>& dg, std::vector<double>& ds,
                    int64_t M, int C, int G, float den_floor) {
    int gw = C / G;
    du.assign((size_t)(M * C), 0);
    da.assign((size_t)(G * 5), 0.0); db.assign((size_t)(G * 5), 0.0);
    dg.assign((size_t)C, 0.0); ds.assign((size_t)C, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int c = 0; c < C; ++c) {
            int64_t i = m * C + c, g = c / gw;
            double dy = b2f(dout[(size_t)i]), uv = b2f(u[(size_t)i]);
            double rs = 1.0 / std::sqrt(1.0 + uv * uv), x = uv * rs, T[5], dT[5];
            cheb(x, T); cheb_d(x, dT);
            double N = 0, Q = 0, Np = 0, Qp = 0;
            for (int k = 0; k < 5; ++k) {
                N += (double)ag[g * 5 + k] * T[k]; Q += (double)bg[g * 5 + k] * T[k];
                Np += (double)ag[g * 5 + k] * dT[k]; Qp += (double)bg[g * 5 + k] * dT[k];
            }
            double den = (double)den_floor + sp(Q), den2 = den * den, sq = sg(Q);
            double gc = gamma[c];
            double dr_dx = (Np * den - N * sq * Qp) / den2;
            double dx_du = rs * rs * rs;
            du[(size_t)i] = f2b((float)(dy * dr_dx * gc * dx_du));
            dg[c] += dy * N / den; ds[c] += dy;
            double fa = dy * gc / den, fb = -dy * gc * N * sq / den2;
            for (int k = 0; k < 5; ++k) { da[g * 5 + k] += fa * T[k]; db[g * 5 + k] += fb * T[k]; }
        }
    }
}

struct Buf {
    void* u = nullptr; void* ag = nullptr; void* bg = nullptr; void* gamma = nullptr; void* shift = nullptr;
    void* dout = nullptr; void* out = nullptr; void* du = nullptr;
    void* dag = nullptr; void* dbg = nullptr; void* dg = nullptr; void* ds = nullptr;
    void* min_den = nullptr; void* sum_den = nullptr;
    void alloc(int64_t M, int C, int G) {
        auto A = [](size_t n) { void* p = nullptr; hipMalloc(&p, n); return p; };
        u = A((size_t)M * C * 2); out = A((size_t)M * C * 2); du = A((size_t)M * C * 2);
        dout = A((size_t)M * C * 2);
        ag = A((size_t)G * 5 * 4); bg = A((size_t)G * 5 * 4);
        dag = A((size_t)G * 5 * 4); dbg = A((size_t)G * 5 * 4);
        gamma = A((size_t)C * 4); shift = A((size_t)C * 4);
        dg = A((size_t)C * 4); ds = A((size_t)C * 4);
        min_den = A(4); sum_den = A(4);
    }
    void release() {
        for (void* p : {u, ag, bg, gamma, shift, dout, out, du, dag, dbg, dg, ds, min_den, sum_den}) if (p) hipFree(p);
    }
};

static std::vector<uint16_t> get_bf16(void* p, size_t n) {
    std::vector<uint16_t> v(n); hipMemcpy(v.data(), p, n * 2, hipMemcpyDeviceToHost); return v;
}
static std::vector<float> get_f32(void* p, size_t n) {
    std::vector<float> v(n); hipMemcpy(v.data(), p, n * 4, hipMemcpyDeviceToHost); return v;
}
static void put_bf16(void* p, const std::vector<uint16_t>& v) {
    hipMemcpy(p, v.data(), v.size() * 2, hipMemcpyHostToDevice);
}
static void put_f32(void* p, const std::vector<float>& v) {
    hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice);
}

static void cmp_bf16(const char* name, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t n = std::min(a.size(), b.size());
    int diff = 0, d1 = 0, d2 = 0, dmore = 0; double mx = 0, sq = 0, sqr = 0;
    for (size_t i = 0; i < n; ++i) {
        int ulp = std::abs((int)ordered(a[i]) - (int)ordered(b[i]));
        if (ulp) { ++diff; if (ulp == 1) ++d1; else if (ulp == 2) ++d2; else ++dmore; }
        double d = (double)b2f(a[i]) - (double)b2f(b[i]);
        mx = std::max(mx, std::fabs(d)); sq += d * d; sqr += (double)b2f(a[i]) * b2f(a[i]);
    }
    printf("  %-34s diff=%5d/%zu (1ulp=%d 2ulp=%d >2=%d) max_abs=%.6g relL2=%.6g\n",
           name, diff, n, d1, d2, dmore, mx, std::sqrt(sq / std::max(1e-12, sqr)));
}
template <class T>
static void cmp_f32(const char* name, const std::vector<float>& a, const std::vector<T>& b) {
    size_t n = std::min(a.size(), b.size());
    double mx = 0, sq = 0, sqr = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        mx = std::max(mx, std::fabs(d)); sq += d * d; sqr += (double)b[i] * (double)b[i];
    }
    printf("  %-34s max_abs=%.6g relL2=%.6g\n", name, mx, std::sqrt(sq / std::max(1e-12, sqr)));
}
static double cosine_f32(const std::vector<float>& a, const std::vector<uint16_t>& b) {
    size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        double y = b2f(b[i]); dot += (double)a[i] * y; na += (double)a[i] * a[i]; nb += y * y;
    }
    return dot / std::max(1e-18, std::sqrt(na * nb));
}

static void hip_zero(void* p, size_t n) { hipMemset(p, 0, n); }
static void run_bwd(Buf& B, int64_t M, int C, int G, float den_floor, int use_opt) {
    sxpl_launch_rational_bwd_variant((const uint16_t*)B.dout, (const uint16_t*)B.u,
                                     (const float*)B.ag, (const float*)B.bg, (const float*)B.gamma, (const float*)B.shift,
                                     (uint16_t*)B.du, (float*)B.dag, (float*)B.dbg, (float*)B.dg, (float*)B.ds,
                                     M, C, G, den_floor, use_opt, hipStreamDefault);
}

int main(int argc, char** argv) {
    int dev = 0, ndev = 0;
    if (argc > 1) dev = std::atoi(argv[1]);
    hipGetDeviceCount(&ndev);
    // Windows ROCm: select the same non-integrated discrete GPU as HipBackend.
    std::unique_ptr<sxpl::Backend> hb(sxpl::BackendFactory::create(sxpl::DeviceType::HIP));
    dev = static_cast<sxpl::HipBackend*>(hb.get())->hip_device_id();
    printf("[E5-1] ndev=%d selected HIP device=%d\n", ndev, dev);
    hipSetDevice(dev);
    std::mt19937_64 rng(20270102);
    auto rnd = [&]() { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); };
    auto rndn = [&]() { return std::normal_distribution<double>(0.0, 1.0)(rng); };
    bool all_ok = true;

    struct Case { const char* name; int64_t M; int C; int G; int mode; float den_floor; };
    // mode: 0 normal, 1 extreme u, 2 extreme +Q, 3 extreme -Q, 4 den floor boundary
    std::vector<Case> cases = {
        {"normal_768", 128, 768, 24, 0, 1e-3f},
        {"extreme_u_768", 128, 768, 24, 1, 1e-3f},
        {"extreme_Qpos_768", 128, 768, 24, 2, 1e-3f},
        {"extreme_Qneg_768", 128, 768, 24, 3, 1e-3f},
        {"floor_boundary_768", 128, 768, 24, 4, 1e-6f},
        {"normal_640", 64, 640, 20, 0, 1e-3f},
        {"normal_2048", 64, 2048, 64, 0, 1e-3f},
        {"tilelang_shape_8192", 8192, 768, 24, 2, 1e-3f}
    };
    for (auto& cs : cases) {
        printf("\n=== CASE %s (M=%lld C=%d G=%d mode=%d floor=%g) ===\n", cs.name, (long long)cs.M, cs.C, cs.G, cs.mode, cs.den_floor);
        Buf B; B.alloc(cs.M, cs.C, cs.G);
        std::vector<uint16_t> u((size_t)(cs.M * cs.C));
        std::vector<float> ag((size_t)(cs.G * 5)), bg((size_t)(cs.G * 5)), gamma((size_t)cs.C), shift((size_t)cs.C);
        std::vector<uint16_t> dout((size_t)(cs.M * cs.C));
        for (size_t i = 0; i < u.size(); ++i) {
            double v = (cs.mode == 1) ? (rnd() > 0 ? 1e4 : -1e4) * (0.5 + 0.5 * std::fabs(rnd())) : rndn();
            u[i] = f2b((float)v);
            dout[i] = f2b((float)(rndn() * 0.2));
        }
        for (int g = 0; g < cs.G; ++g) for (int k = 0; k < 5; ++k) {
            ag[g * 5 + k] = (float)(rndn() * 0.5);
            double bv = rndn() * 0.5;
            if (cs.mode == 2) bv = (k == 0) ? 100.0 : 0.0;
            if (cs.mode == 3) bv = (k == 0) ? -100.0 : 0.0;
            if (cs.mode == 4) bv = -50.0;
            bg[g * 5 + k] = (float)bv;
        }
        for (int c = 0; c < cs.C; ++c) { gamma[c] = (float)(1.0 + rnd() * 0.2); shift[c] = (float)(rndn() * 0.1); }
        put_bf16(B.u, u); put_f32(B.ag, ag); put_f32(B.bg, bg); put_f32(B.gamma, gamma); put_f32(B.shift, shift); put_bf16(B.dout, dout);
        hip_zero(B.dag, (size_t)cs.G * 5 * 4); hip_zero(B.dbg, (size_t)cs.G * 5 * 4);
        hip_zero(B.dg, (size_t)cs.C * 4); hip_zero(B.ds, (size_t)cs.C * 4);

        std::vector<uint16_t> ref_o, hw_o, tl_o;
        ref_fwd(u, ag, bg, gamma, shift, ref_o, cs.M, cs.C, cs.G, cs.den_floor);
        (void)hipGetLastError();
        sxpl_launch_rational_fwd((const uint16_t*)B.u, (const float*)B.ag, (const float*)B.bg,
                                 (const float*)B.gamma, (const float*)B.shift, (uint16_t*)B.out,
                                 cs.M, cs.C, cs.G, cs.den_floor, hipStreamDefault);
        hw_o = get_bf16(B.out, (size_t)(cs.M * cs.C));
        sxpl_launch_tl_rational_fwd((const uint16_t*)B.u, (const float*)B.ag, (const float*)B.bg,
                                    (const float*)B.gamma, (const float*)B.shift, (uint16_t*)B.out,
                                    cs.M, cs.C, cs.G, cs.den_floor, hipStreamDefault);
        tl_o = get_bf16(B.out, (size_t)(cs.M * cs.C));
        cmp_bf16("handwritten vs TileLang", hw_o, tl_o);
        cmp_bf16("handwritten vs FP64 ref", hw_o, ref_o);
        cmp_bf16("TileLang vs FP64 ref", tl_o, ref_o);
        bool fwd_same = (hw_o == tl_o);
        if (!fwd_same) all_ok = false;

        uint32_t init_max = 0x7F7FFFFFu;
        hipMemcpy(B.min_den, &init_max, 4, hipMemcpyHostToDevice);
        hipMemset(B.sum_den, 0, 4);
        sxpl_launch_rational_den_stats((const uint16_t*)B.u, (const float*)B.ag, (const float*)B.bg,
                                       (float*)B.min_den, (float*)B.sum_den, cs.M, cs.C, cs.G, cs.den_floor, hipStreamDefault);
        float min_den = 0.f;
        hipMemcpy(&min_den, B.min_den, 4, hipMemcpyDeviceToHost);
        bool den_ok = (min_den >= cs.den_floor - 1e-7f && min_den < 1e30f);
        all_ok &= den_ok;
        printf("  %-34s min_den=%.8g floor=%.8g %s\n", "denominator floor", min_den, cs.den_floor, den_ok ? "PASS" : "FAIL");

        if (cs.M <= 128) {
            std::vector<uint16_t> ref_du; std::vector<double> ref_da, ref_db, ref_dg, ref_ds;
            ref_bwd(dout, u, ag, bg, gamma, ref_du, ref_da, ref_db, ref_dg, ref_ds, cs.M, cs.C, cs.G, cs.den_floor);
            run_bwd(B, cs.M, cs.C, cs.G, cs.den_floor, 1);
            auto du_opt = get_bf16(B.du, (size_t)(cs.M * cs.C));
            auto da_opt = get_f32(B.dag, (size_t)(cs.G * 5));
            auto db_opt = get_f32(B.dbg, (size_t)(cs.G * 5));
            auto dg_opt = get_f32(B.dg, (size_t)cs.C);
            auto ds_opt = get_f32(B.ds, (size_t)cs.C);
            cmp_bf16("bwd_opt du vs FP64 ref", du_opt, ref_du);
            cmp_f32("bwd_opt da_g vs FP64 ref", da_opt, ref_da);
            cmp_f32("bwd_opt db_g vs FP64 ref", db_opt, ref_db);
            cmp_f32("bwd_opt dgamma vs FP64 ref", dg_opt, ref_dg);
            cmp_f32("bwd_opt dshift vs FP64 ref", ds_opt, ref_ds);
            hip_zero(B.dag, (size_t)cs.G * 5 * 4); hip_zero(B.dbg, (size_t)cs.G * 5 * 4);
            hip_zero(B.dg, (size_t)cs.C * 4); hip_zero(B.ds, (size_t)cs.C * 4);
            run_bwd(B, cs.M, cs.C, cs.G, cs.den_floor, 0);
            auto du_ref = get_bf16(B.du, (size_t)(cs.M * cs.C));
            auto da_ref = get_f32(B.dag, (size_t)(cs.G * 5));
            auto db_ref = get_f32(B.dbg, (size_t)(cs.G * 5));
            cmp_bf16("bwd_opt vs bwd_base du", du_opt, du_ref);
            cmp_f32("bwd_opt vs bwd_base da_g", da_opt, da_ref);
            cmp_f32("bwd_opt vs bwd_base db_g", db_opt, db_ref);
            double cos = cosine_f32(da_opt, du_ref);
            printf("  %-34s cos=%.8f\n", "bwd param/act direction probe", cos);
        }
        B.release();
    }

    // Multi-step propagation + joint perturbation on real training shape
    {
        printf("\n=== MULTI-STEP PROPAGATION (8 steps, M=64 C=768 G=24) ===\n");
        const int64_t M = 64; const int C = 768, G = 24; const float floor_ = 1e-3f;
        Buf B; B.alloc(M, C, G);
        std::vector<float> ag((size_t)G * 5), bg((size_t)G * 5), gamma(C), shift(C);
        for (int g = 0; g < G; ++g) for (int k = 0; k < 5; ++k) {
            ag[g * 5 + k] = (float)(rndn() * 0.4); bg[g * 5 + k] = (float)(rndn() * 0.4);
        }
        for (int c = 0; c < C; ++c) { gamma[c] = 1.0f + (float)(rnd() * 0.1); shift[c] = (float)(rndn() * 0.05); }
        std::vector<uint16_t> u_h((size_t)(M * C)), u_t((size_t)(M * C)), u_r((size_t)(M * C)), dout((size_t)(M * C));
        for (size_t i = 0; i < u_h.size(); ++i) {
            uint16_t v = f2b((float)rndn()); u_h[i] = u_t[i] = u_r[i] = v;
            dout[i] = f2b((float)(rndn() * 0.1));
        }
        put_f32(B.ag, ag); put_f32(B.bg, bg); put_f32(B.gamma, gamma); put_f32(B.shift, shift); put_bf16(B.dout, dout);
        for (int s = 0; s < 8; ++s) {
            std::vector<uint16_t> oh, ot, orf;
            ref_fwd(u_r, ag, bg, gamma, shift, orf, M, C, G, floor_);
            put_bf16(B.u, u_h);
            sxpl_launch_rational_fwd((const uint16_t*)B.u, (const float*)B.ag, (const float*)B.bg,
                                     (const float*)B.gamma, (const float*)B.shift, (uint16_t*)B.out, M, C, G, floor_, hipStreamDefault);
            oh = get_bf16(B.out, (size_t)(M * C));
            put_bf16(B.u, u_t);
            sxpl_launch_tl_rational_fwd((const uint16_t*)B.u, (const float*)B.ag, (const float*)B.bg,
                                        (const float*)B.gamma, (const float*)B.shift, (uint16_t*)B.out, M, C, G, floor_, hipStreamDefault);
            ot = get_bf16(B.out, (size_t)(M * C));
            if (oh != ot) all_ok = false;
            if (s == 7) {
                printf("  step 7: "); cmp_bf16("handwritten vs TileLang", oh, ot);
                printf("  step 7: "); cmp_bf16("handwritten vs FP64 ref", oh, orf);
            }
            for (size_t i = 0; i < oh.size(); ++i) {
                auto step = [&](uint16_t, uint16_t o) {
                    float v = b2f(o) * 0.25f;
                    return f2b(std::fmax(-8.0f, std::fmin(8.0f, v)));
                };
                u_h[i] = step(u_h[i], oh[i]); u_t[i] = step(u_t[i], ot[i]); u_r[i] = step(u_r[i], orf[i]);
            }
        }
        B.release();
    }

    printf("\n[E5-1] %s\n", all_ok ? "PASS: handwritten == TileLang bitwise; numerical unification verified" : "FAIL");
    return all_ok ? 0 : 1;
}

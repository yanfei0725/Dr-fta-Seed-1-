#include "core/backend.hpp"
#include "core/memory.hpp"
#include "training/autograd.hpp"
#include "hip/hip_backend.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <string>
#include <set>
#include <fstream>
#include <algorithm>
#include <numeric>

using namespace sxpl;

namespace {
struct TestLog {
    int passed = 0, failed = 0;
    std::vector<std::string> names, details;
    void check(bool ok, const std::string& name, const std::string& detail = "") {
        std::string line = std::string(ok ? "[PASS] " : "[FAIL] ") + name + (detail.empty() ? "" : (" | " + detail));
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (ok) ++passed; else ++failed;
        names.push_back(name);
        details.push_back((ok ? "PASS: " : "FAIL: ") + detail);
    }
} T;

std::vector<float> randn(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double sa = 0, sb = 0, sd = 0;
    for (size_t i = 0; i < a.size(); ++i) { sa += (double)a[i]*a[i]; sb += (double)b[i]*b[i]; double d = a[i]-b[i]; sd += d*d; }
    return (float)(std::sqrt(sd) / (std::sqrt(sa) + std::sqrt(sb) + 1e-20));
}
bool all_finite(const std::vector<float>& v) { for (float x : v) if (!std::isfinite(x)) return false; return true; }

struct Buf {
    Backend* b;
    void* p = nullptr;
    size_t bytes = 0;
    DType dt;
    std::vector<int64_t> shp;
    Buf(Backend* bb, std::vector<int64_t> s, DType d) : b(bb), dt(d), shp(std::move(s)) {
        int64_t n = 1; for (auto x : shp) n *= x;
        bytes = (size_t)n * dtype_size(dt);
        p = b->malloc_raw(bytes);
        b->memset_raw(p, 0, bytes);
    }
    ~Buf() { if (p) b->free_raw(p); }
    Tensor t() { return Tensor(p, dt, shp, b->type() == DeviceType::CPU); }
    void zero() { b->memset_raw(p, 0, bytes); }
    void upload_f(const std::vector<float>& h) {
        if (dt == DType::F32) {
            if (b->type() == DeviceType::CPU) std::memcpy(p, h.data(), bytes); else b->upload_f32(t(), h.data());
        } else {
            b->upload_f32_to_bf16(t(), h.data());
        }
    }
    void upload_i(const std::vector<int32_t>& h) {
        if (b->type() == DeviceType::CPU) std::memcpy(p, h.data(), bytes); else b->upload_i32(t(), h.data());
    }
};

void fill_param(Backend* b, ParamTensor* p, const std::vector<float>& vals) {
    if (b->type() == DeviceType::CPU) std::memcpy(p->w_f32, vals.data(), vals.size()*4);
    else b->upload_f32(Tensor(p->w_f32, DType::F32, p->shape), vals.data());
}
std::vector<float> get_dw_all(Backend* b, TensorPool& pool) {
    std::vector<float> out;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}, b->type() == DeviceType::CPU));
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

struct AGContext {
    TensorPool pool;
    Arena act_a, grad_a;
    Autograd ag;
    ParamTensor *w1, *w2, *wln, *ra, *rb, *rg, *rs, *kw, *kb, *wq, *wnn, *wb1, *wb2, *wr, *wrec;
    Buf *xb, *gm0, *gm1, *gm2;
    std::vector<float> hg0, hg1, hg2;
    int B = 3, S = 20, C0 = 96, H = 128, M = 60, G_rat = 4;

    void init(Backend* b) {
        bool is_cpu = (b->type() == DeviceType::CPU);
        pool.init(is_cpu, -1);
        w1   = pool.add_param("w1",   {H, C0}, 2, "test");
        w2   = pool.add_param("w2",   {C0, H}, 2, "test");
        wln  = pool.add_param("wln",  {C0}, 4, "test", 0, 1, 1024);
        ra   = pool.add_param("ra",   {G_rat, 5}, 4, "test", 0, 1, 1024);
        rb   = pool.add_param("rb",   {G_rat, 5}, 4, "test", 0, 1, 1024);
        rg   = pool.add_param("rg",   {C0}, 4, "test", 0, 1, 1024);
        rs   = pool.add_param("rs",   {C0}, 4, "test", 0, 1, 1024);
        kw   = pool.add_param("kw",   {C0, 5}, 1, "test");
        kb   = pool.add_param("kb",   {C0}, 4, "test", 0, 1, 1024);
        wq   = pool.add_param("wq",   {32, C0}, 2, "test");
        wnn  = pool.add_param("wnn",  {16, C0}, 2, "test");
        wb1  = pool.add_param("wb1",  {48, 16}, 2, "test");
        wb2  = pool.add_param("wb2",  {48, 32}, 2, "test");
        wr   = pool.add_param("wr",   {1, C0}, 2, "test");
        wrec = pool.add_param("wrec", {C0, C0}, 2, "test");
        int sb = 900;
        for (auto* p : pool.params()) {
            float sc = (p->shape.size() == 2 && p->shape[0] > 1) ? std::sqrt(1.0 / p->shape[1]) : 0.2f;
            auto vals = randn(p->numel, sb++, sc);
            if (p->name == "wln" || p->name == "rg") for (auto& v : vals) v = 1.0f + 0.05f*v;
            if (p->name == "rs") for (auto& v : vals) v = 0.05f*v;
            fill_param(b, p, vals);
        }
        pool.refresh_bf16_shadows(b);
        xb  = new Buf(b, {B, S, C0}, DType::BF16); xb->upload_f(randn(B*S*C0, 901, 0.6f));
        gm0 = new Buf(b, {M, C0}, DType::BF16);    gm0->upload_f(randn(M*C0, 911, 0.4f));
        gm1 = new Buf(b, {B, S, C0}, DType::BF16); gm1->upload_f(randn(B*S*C0, 912, 0.4f));
        gm2 = new Buf(b, {B, 1, C0}, DType::BF16); gm2->upload_f(randn(B*C0, 913, 0.4f));
        act_a.init(512u << 20, is_cpu, b->hip_device_id());
        grad_a.init(512u << 20, is_cpu, b->hip_device_id());
        ag.init(b, &act_a, &grad_a);
    }
    ~AGContext() { delete xb; delete gm0; delete gm1; delete gm2; pool.release(); act_a.release(); grad_a.release(); }

    // 3 roots: mout [M,C0], rec [B,S,C0], ms [B,1,C0] (mutually non-ancestors)
    std::vector<Autograd::Var> forward_roots() {
        ag.clear(); act_a.reset(); grad_a.reset(); pool.zero_grads(ag.b);
        auto x = ag.leaf(xb->t());                                       // [B,S,96]
        auto xc = ag.reshape(x, {M, C0});                                // [60,96]
        auto y1 = ag.silu(ag.linear(xc, w1));                            // [60,128]
        auto y2 = ag.linear(y1, w2);                                     // [60,96]
        auto y2_3d = ag.reshape(y2, {B, S, C0});                         // [B,S,96]
        auto dc = ag.dwconv_causal(y2_3d, kw, kb, 5, 2);                 // [B,S,96]
        auto lam_c = ag.sigmoid(dc);                                     // [B,S,96]
        auto m_sc = ag.causal_scan(lam_c, x);                            // [B,S,96]
        auto rn = ag.rmsnorm(dc, wln);                                   // [B,S,96]
        auto rat = ag.rational(rn, ra, rb, rg, rs, G_rat, C0, 0.05f);    // [B,S,96]
        auto U_a = ag.reshape(ag.linear(ag.reshape(rat, {M, C0}), wq), {B, S, 32}); // [B,20,32]
        auto U_b = ag.reshape(ag.linear(xc, wq), {B, S, 32});            // [B,20,32]
        auto r_nt = ag.bmm_nt(U_a, U_b);                                 // [B,20,20]
        auto r_nn = ag.bmm_nn(r_nt, ag.reshape(ag.linear(xc, wnn), {B, S, 16})); // [B,20,16] (inner K=20)
        auto r_tn = ag.bmm_tn(ag.slice_last(rat, 0, 20), ag.slice_last(rat, 32, 32)); // [B,20,32]
        auto b1 = ag.reshape(ag.linear(ag.reshape(r_nn, {M, 16}), wb1), {B, S, 48}); // [B,20,48]
        auto b2 = ag.reshape(ag.linear(ag.reshape(r_tn, {M, 32}), wb2), {B, S, 48}); // [B,20,48]
        auto cc = ag.concat({b1, b2});                                   // [B,20,96]
        auto row_s0 = ag.sigmoid(ag.linear(ag.reshape(rat, {M, C0}), wr)); // [60,1]
        Autograd::Var row_s(row_s0.t.view({M}), row_s0.idx);
        auto mout = ag.mul_rows(ag.reshape(cc, {M, C0}), row_s);         // [60,96]
        auto rec = ag.reshape(ag.recip(ag.sigmoid(ag.linear(ag.reshape(m_sc, {M, C0}), wrec))), {B, S, C0}); // [B,20,96]
        auto ms = ag.mean_seq(rat);                                      // [B,1,96]
        return {mout, rec, ms};
    }
};
} // namespace

int main_impl() {
    std::printf("=== SXPL-4D P0 Primitive Verification (CPU vs HIP + FD) ===\n");
    std::fflush(stdout);
    Backend* bhip = BackendFactory::create(DeviceType::HIP);
    Backend* bcpu = BackendFactory::create(DeviceType::CPU);
    bhip->synchronize();
    std::printf("HIP device free mem MB: %.1f / %.1f\n", bhip->free_mem_mb(), bhip->total_mem_mb());
    std::fflush(stdout);

    // 1. GEMM mappings
    {
        int M = 37, K = 96, N = 65;
        auto hx = randn(M*K, 1, 0.5f), hw = randn(N*K, 2, 0.5f), hdy = randn(M*N, 3, 0.5f);
        std::vector<float> wgrad0(N*K, 0.37f);
        Buf xh(bhip, {M, K}, DType::BF16), wh(bhip, {N, K}, DType::BF16), yh_b(bhip, {M, N}, DType::BF16), dyh(bhip, {M, N}, DType::BF16), dxh(bhip, {M, K}, DType::BF16), dwh(bhip, {N, K}, DType::F32);
        Buf xc(bcpu, {M, K}, DType::BF16), wc(bcpu, {N, K}, DType::BF16), yc_b(bcpu, {M, N}, DType::BF16), dyc(bcpu, {M, N}, DType::BF16), dxc(bcpu, {M, K}, DType::BF16), dwc(bcpu, {N, K}, DType::F32);
        xh.upload_f(hx); wh.upload_f(hw); dyh.upload_f(hdy);
        xc.upload_f(hx); wc.upload_f(hw); dyc.upload_f(hdy);
        bhip->linear_fwd(xh.t(), wh.t(), yh_b.t()); bcpu->linear_fwd(xc.t(), wc.t(), yc_b.t());
        bhip->linear_dgrad(dyh.t(), wh.t(), dxh.t()); bcpu->linear_dgrad(dyc.t(), wc.t(), dxc.t());
        dwh.upload_f(wgrad0); dwc.upload_f(wgrad0);
        bhip->linear_wgrad_accum(dyh.t(), xh.t(), dwh.t()); bcpu->linear_wgrad_accum(dyc.t(), xc.t(), dwc.t());
        auto dy_h = bhip->to_host_vec<float>(yh_b.t()), dy_c = bcpu->to_host_vec<float>(yc_b.t());
        auto dx_h = bhip->to_host_vec<float>(dxh.t()), dx_c = bcpu->to_host_vec<float>(dxc.t());
        auto dw_h = bhip->to_host_vec<float>(dwh.t()), dw_c = bcpu->to_host_vec<float>(dwc.t());
        T.check(rel_l2(dy_h, dy_c) < 0.02f, "linear_fwd HIP vs CPU (37x96->65)", "relL2=" + std::to_string(rel_l2(dy_h, dy_c)));
        T.check(rel_l2(dx_h, dx_c) < 0.02f, "linear_dgrad HIP vs CPU", "relL2=" + std::to_string(rel_l2(dx_h, dx_c)));
        T.check(rel_l2(dw_h, dw_c) < 0.03f, "linear_wgrad_accum beta=1 HIP vs CPU", "relL2=" + std::to_string(rel_l2(dw_h, dw_c)));
        std::vector<float> ref_dw = wgrad0;
        for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
            double s = 0; for (int m = 0; m < M; ++m) s += (double)hdy[m*N+n] * hx[m*K+k];
            ref_dw[n*K+k] += (float)s;
        }
        T.check(rel_l2(dw_h, ref_dw) < 0.03f, "linear_wgrad_accum orientation & beta=1 vs float ref", "relL2=" + std::to_string(rel_l2(dw_h, ref_dw)));

        int B = 4, BM = 17, BK = 48, BN = 29;
        auto ha = randn(B*BM*BK, 11, 0.5f), hb = randn(B*BN*BK, 12, 0.5f), hb2 = randn(B*BK*BN, 13, 0.5f), hat = randn(B*BK*BM, 14, 0.5f);
        Buf ah(bhip, {B, BM, BK}, DType::BF16), bh1(bhip, {B, BN, BK}, DType::BF16), bh2(bhip, {B, BK, BN}, DType::BF16), at_h(bhip, {B, BK, BM}, DType::BF16);
        Buf ac(bcpu, {B, BM, BK}, DType::BF16), bc1(bcpu, {B, BN, BK}, DType::BF16), bc2(bcpu, {B, BK, BN}, DType::BF16), at_c(bcpu, {B, BK, BM}, DType::BF16);
        ah.upload_f(ha); ac.upload_f(ha); bh1.upload_f(hb); bc1.upload_f(hb); bh2.upload_f(hb2); bc2.upload_f(hb2); at_h.upload_f(hat); at_c.upload_f(hat);
        Buf o1h(bhip, {B, BM, BN}, DType::BF16), o2h(bhip, {B, BM, BN}, DType::BF16), o3h(bhip, {B, BM, BN}, DType::BF16);
        Buf o1c(bcpu, {B, BM, BN}, DType::BF16), o2c(bcpu, {B, BM, BN}, DType::BF16), o3c(bcpu, {B, BM, BN}, DType::BF16);
        std::printf("running bmm_nt...\n"); std::fflush(stdout);
        bhip->bmm_nt(ah.t(), bh1.t(), o1h.t()); std::printf("bhip bmm_nt ok\n"); std::fflush(stdout);
        bcpu->bmm_nt(ac.t(), bc1.t(), o1c.t());
        std::printf("running bmm_nn...\n"); std::fflush(stdout);
        bhip->bmm_nn(ah.t(), bh2.t(), o2h.t()); std::printf("bhip bmm_nn ok\n"); std::fflush(stdout);
        bcpu->bmm_nn(ac.t(), bc2.t(), o2c.t());
        std::printf("running bmm_tn...\n"); std::fflush(stdout);
        bhip->bmm_tn(at_h.t(), bh2.t(), o3h.t()); std::printf("bhip bmm_tn ok\n"); std::fflush(stdout);
        bcpu->bmm_tn(at_c.t(), bc2.t(), o3c.t());
        float r1 = rel_l2(bhip->to_host_vec<float>(o1h.t()), bcpu->to_host_vec<float>(o1c.t()));
        float r2 = rel_l2(bhip->to_host_vec<float>(o2h.t()), bcpu->to_host_vec<float>(o2c.t()));
        float r3 = rel_l2(bhip->to_host_vec<float>(o3h.t()), bcpu->to_host_vec<float>(o3c.t()));
        T.check(r1 < 0.02f && r2 < 0.02f && r3 < 0.02f, "bmm_nt / bmm_nn / bmm_tn HIP vs CPU",
                "relL2=" + std::to_string(r1) + "," + std::to_string(r2) + "," + std::to_string(r3));
    }

    // 2a. RMSNorm
    {
        int M = 19, N = 640;
        auto hx = randn(M*N, 101, 0.7f), hw = randn(N, 102, 0.4f), hdy = randn(M*N, 103, 0.5f);
        for (int j = 0; j < N; ++j) hw[j] += 1.0f;
        std::vector<float> outs[2];
        for (int s = 0; s < 2; ++s) {
            Backend* b = s ? bhip : bcpu;
            Buf x(b, {M,N}, DType::BF16), w(b, {N}, DType::F32), y(b, {M,N}, DType::BF16), rstd(b, {M}, DType::F32);
            Buf dy(b, {M,N}, DType::BF16), dx(b, {M,N}, DType::BF16), dw(b, {N}, DType::F32);
            x.upload_f(hx); w.upload_f(hw); dy.upload_f(hdy); dw.zero();
            b->rmsnorm(x.t(), w.t(), y.t(), rstd.t(), 1e-5f);
            b->rmsnorm_bwd(dy.t(), x.t(), w.t(), rstd.t(), dx.t(), dw.t());
            for (auto* bf : {&y, &dx, &dw}) { auto v = b->to_host_vec<float>(bf->t()); outs[s].insert(outs[s].end(), v.begin(), v.end()); }
        }
        float r = rel_l2(outs[0], outs[1]);
        T.check(r < 0.03f, "rmsnorm fwd+bwd HIP vs CPU (N=640 non-256)", "relL2=" + std::to_string(r));
    }

    // 2b. Rational multi-CTA non-256 C + min_den + FD
    {
        int M = 333, C = 640, G = 20; float floor_v = 0.05f;
        auto hu = randn(M*C, 201, 1.2f), ha = randn(G*5, 202, 0.35f), hb = randn(G*5, 203, 0.35f);
        auto hg = randn(C, 204, 0.5f), hsh = randn(C, 205, 0.2f), hdo = randn(M*C, 206, 0.5f);
        for (int i = 0; i < G*5; ++i) hb[i] *= 0.5f;
        std::vector<float> outs[2]; float minden[2];
        for (int s = 0; s < 2; ++s) {
            Backend* b = s ? bhip : bcpu;
            Buf u(b, {M,C}, DType::BF16), a(b, {G,5}, DType::F32), bb(b, {G,5}, DType::F32), g(b, {C}, DType::F32), sh(b, {C}, DType::F32);
            Buf out(b, {M,C}, DType::BF16), do_t(b, {M,C}, DType::BF16), du(b, {M,C}, DType::BF16);
            Buf da(b, {G,5}, DType::F32), db(b, {G,5}, DType::F32), dg(b, {C}, DType::F32), dsh(b, {C}, DType::F32);
            u.upload_f(hu); a.upload_f(ha); bb.upload_f(hb); g.upload_f(hg); sh.upload_f(hsh); do_t.upload_f(hdo);
            da.zero(); db.zero(); dg.zero(); dsh.zero();
            b->rational_fwd(u.t(), a.t(), bb.t(), g.t(), sh.t(), out.t(), floor_v);
            b->rational_bwd(do_t.t(), u.t(), a.t(), bb.t(), g.t(), sh.t(), du.t(), da.t(), db.t(), dg.t(), dsh.t(), floor_v);
            for (auto* bf : {&du, &da, &db, &dg, &dsh}) { auto v = b->to_host_vec<float>(bf->t()); outs[s].insert(outs[s].end(), v.begin(), v.end()); }
            if (s == 1) {
                float mean_den = 0;
                static_cast<HipBackend*>(bhip)->rational_den_stats(u.t(), a.t(), bb.t(), floor_v, minden[s], mean_den);
                std::printf("  rational min_den=%.6f mean_den=%.6f (floor=%.4f)\n", minden[s], mean_den, floor_v);
            } else minden[s] = 0;
        }
        float r = rel_l2(outs[0], outs[1]);
        T.check(r < 0.04f && all_finite(outs[1]), "rational fwd+bwd HIP vs CPU (C=640 G=20 multi-CTA)", "relL2=" + std::to_string(r));
        T.check(minden[1] >= floor_v - 1e-6f, "rational denominator >= floor (Gate A denominator)", "min_den=" + std::to_string(minden[1]));
        {
            Backend* b = bcpu;
            Buf u(b, {M,C}, DType::BF16), a(b, {G,5}, DType::F32), bb(b, {G,5}, DType::F32), g(b, {C}, DType::F32), sh(b, {C}, DType::F32), out(b, {M,C}, DType::BF16);
            u.upload_f(hu); a.upload_f(ha); bb.upload_f(hb); g.upload_f(hg); sh.upload_f(hsh);
            b->rational_fwd(u.t(), a.t(), bb.t(), g.t(), sh.t(), out.t(), floor_v);
            auto base_hu = b->to_host_vec<float>(u.t());
            auto proj = randn(M*C, 299, 0.2f);
            auto scalar_L = [&](const std::vector<float>& xu) {
                Buf uu(b, {M,C}, DType::BF16), oo(b, {M,C}, DType::BF16);
                uu.upload_f(xu);
                b->rational_fwd(uu.t(), a.t(), bb.t(), g.t(), sh.t(), oo.t(), floor_v);
                auto ov = b->to_host_vec<float>(oo.t());
                double s = 0; for (size_t i = 0; i < ov.size(); ++i) s += (double)ov[i] * proj[i];
                return (float)s;
            };
            auto dir = randn(M*C, 301, 1.0f);
            std::vector<float> xp = base_hu, xm = base_hu;
            float eps = 0.05f;
            for (size_t i = 0; i < base_hu.size(); ++i) { xp[i] += eps*dir[i]; xm[i] -= eps*dir[i]; }
            float fd = (scalar_L(xp) - scalar_L(xm)) / (2.0f*eps);
            Buf do_t(b, {M,C}, DType::BF16), du(b, {M,C}, DType::BF16), da(b, {G,5}, DType::F32), db(b, {G,5}, DType::F32), dg(b, {C}, DType::F32), dsh(b, {C}, DType::F32);
            do_t.upload_f(proj); da.zero(); db.zero(); dg.zero(); dsh.zero();
            b->rational_bwd(do_t.t(), u.t(), a.t(), bb.t(), g.t(), sh.t(), du.t(), da.t(), db.t(), dg.t(), dsh.t(), floor_v);
            auto du_h = b->to_host_vec<float>(du.t());
            double dot = 0; for (size_t i = 0; i < du_h.size(); ++i) dot += (double)du_h[i] * dir[i];
            float an = (float)dot, relerr = std::fabs(fd - an) / (std::fabs(fd) + std::fabs(an) + 1e-6f);
            T.check(relerr < 0.05f, "rational directional FD gradient", "fd=" + std::to_string(fd) + " an=" + std::to_string(an) + " relerr=" + std::to_string(relerr));
        }
    }

    // 2c. CE V=24000
    {
        int M = 24, V = 24000;
        auto hl = randn(M*V, 401, 1.0f);
        std::vector<int32_t> ht(M, -1);
        for (int i = 0; i < M; ++i) ht[i] = (i % 5 == 0) ? -1 : (i * 977) % V;
        std::vector<float> outs[2]; std::vector<int32_t> preds[2];
        for (int s = 0; s < 2; ++s) {
            Backend* b = s ? bhip : bcpu;
            Buf lg(b, {M,V}, DType::BF16), tg(b, {M}, DType::I32), pr(b, {M}, DType::I32), ls(b, {1}, DType::F32), dl(b, {M,V}, DType::BF16);
            lg.upload_f(hl); tg.upload_i(ht);
            b->ce_loss_and_dlogits(lg.t(), tg.t(), pr.t(), ls.t(), dl.t(), 1.0f / 19.0f);
            outs[s] = b->to_host_vec<float>(ls.t());
            auto dlv = b->to_host_vec<float>(dl.t());
            outs[s].insert(outs[s].end(), dlv.begin(), dlv.end());
            preds[s] = b->to_host_vec<int32_t>(pr.t());
        }
        T.check(rel_l2(outs[0], outs[1]) < 0.02f && preds[0] == preds[1], "ce_loss_and_dlogits HIP vs CPU (V=24000, ignore -1)", "relL2=" + std::to_string(rel_l2(outs[0], outs[1])));
    }

    // 2d. DWConv + causality, causal_scan
    {
        int B = 2, Tt = 41, C = 96, Kw = 9, dil = 2;
        auto hx = randn(B*Tt*C, 501, 0.6f), hkw = randn(C*Kw, 502, 0.2f), hb = randn(C, 503, 0.1f), hdy = randn(B*Tt*C, 504, 0.5f);
        std::vector<float> res[2];
        for (int s = 0; s < 2; ++s) {
            Backend* b = s ? bhip : bcpu;
            Buf x(b, {B,Tt,C}, DType::BF16), kw(b, {C,Kw}, DType::BF16), bi(b, {C}, DType::F32), o(b, {B,Tt,C}, DType::BF16);
            Buf dy(b, {B,Tt,C}, DType::BF16), dx(b, {B,Tt,C}, DType::BF16), dkw(b, {C,Kw}, DType::F32), db(b, {C}, DType::F32);
            x.upload_f(hx); kw.upload_f(hkw); bi.upload_f(hb); dy.upload_f(hdy); dkw.zero(); db.zero();
            b->dwconv_causal_fwd(x.t(), kw.t(), bi.t(), o.t(), dil);
            b->dwconv_causal_bwd(dy.t(), x.t(), kw.t(), dx.t(), dkw.t(), db.t(), dil);
            for (auto* bf : {&o, &dx, &dkw, &db}) { auto v = b->to_host_vec<float>(bf->t()); res[s].insert(res[s].end(), v.begin(), v.end()); }
        }
        float r = rel_l2(res[0], res[1]);
        Backend* b = bhip;
        Buf x(b, {B,Tt,C}, DType::BF16), x2(b, {B,Tt,C}, DType::BF16), kw(b, {C,Kw}, DType::BF16), bi(b, {C}, DType::F32), o1(b, {B,Tt,C}, DType::BF16), o2(b, {B,Tt,C}, DType::BF16);
        x.upload_f(hx); kw.upload_f(hkw); bi.upload_f(hb);
        b->dwconv_causal_fwd(x.t(), kw.t(), bi.t(), o1.t(), dil);
        auto hx2 = hx; for (int bb = 0; bb < B; ++bb) for (int t = 25; t < Tt; ++t) for (int c = 0; c < C; ++c) hx2[(bb*Tt+t)*C+c] += 7.0f;
        x2.upload_f(hx2); b->dwconv_causal_fwd(x2.t(), kw.t(), bi.t(), o2.t(), dil);
        auto v1 = b->to_host_vec<float>(o1.t()), v2 = b->to_host_vec<float>(o2.t());
        float diff_pre = 0; for (int bb = 0; bb < B; ++bb) for (int t = 0; t < 9; ++t) for (int c = 0; c < C; ++c) diff_pre = std::max(diff_pre, std::fabs(v1[(bb*Tt+t)*C+c] - v2[(bb*Tt+t)*C+c]));
        T.check(r < 0.03f && diff_pre == 0.0f, "dwconv_causal parity + causality invariance (dil=2)", "relL2=" + std::to_string(r) + " pre_diff=" + std::to_string(diff_pre));

        int Dsc = 48;
        auto hl = randn(B*Tt*Dsc, 511, 0.8f), hu = randn(B*Tt*Dsc, 512, 0.7f), hdm = randn(B*Tt*Dsc, 513, 0.5f);
        for (auto& x : hl) x = 1.0f / (1.0f + std::exp(-x));
        std::vector<float> cs_res[2];
        for (int s = 0; s < 2; ++s) {
            Backend* bb2 = s ? bhip : bcpu;
            Buf lam(bb2, {B,Tt,Dsc}, DType::BF16), u(bb2, {B,Tt,Dsc}, DType::BF16), m(bb2, {B,Tt,Dsc}, DType::BF16);
            Buf dm(bb2, {B,Tt,Dsc}, DType::BF16), dl(bb2, {B,Tt,Dsc}, DType::BF16), du(bb2, {B,Tt,Dsc}, DType::BF16);
            lam.upload_f(hl); u.upload_f(hu); dm.upload_f(hdm);
            bb2->causal_scan_fwd(lam.t(), u.t(), m.t());
            bb2->causal_scan_bwd(dm.t(), lam.t(), u.t(), m.t(), dl.t(), du.t());
            for (auto* bf : {&m, &dl, &du}) { auto v = bb2->to_host_vec<float>(bf->t()); cs_res[s].insert(cs_res[s].end(), v.begin(), v.end()); }
        }
        float csr = rel_l2(cs_res[0], cs_res[1]);
        T.check(csr < 0.03f, "causal_scan fwd+bwd HIP vs CPU", "relL2=" + std::to_string(csr));
    }

    // 2d-2. v0.3 FFE Stage-A fused propagation kernels (gate_residual / delta_lerp) vs float reference
    {
        auto bf = [](float v) { return Backend::bf16_bits_to_f32(Backend::f32_to_bf16_bits(v)); };
        int M = 97, D = 48;
        float s = 0.5f, rw = 0.5f;
        auto hh = randn(M*D, 701, 0.7f), hmr = randn(M*D, 702, 0.6f), hrdn = randn(M*D, 703, 0.6f), hpre = randn(M, 704, 1.5f), hdo = randn(M*D, 705, 0.5f);
        Buf h(bhip, {M,D}, DType::BF16), mr(bhip, {M,D}, DType::BF16), rdn(bhip, {M,D}, DType::BF16), pre(bhip, {M,1}, DType::BF16), dout(bhip, {M,D}, DType::BF16);
        Buf outf(bhip, {M,D}, DType::BF16), dmr(bhip, {M,D}, DType::BF16), drdn(bhip, {M,D}, DType::BF16), dpre(bhip, {M,1}, DType::BF16);
        h.upload_f(hh); mr.upload_f(hmr); rdn.upload_f(hrdn); pre.upload_f(hpre); dout.upload_f(hdo);
        bhip->gate_residual_fwd(h.t(), mr.t(), rdn.t(), pre.t(), outf.t(), s, rw);
        bhip->gate_residual_bwd(dout.t(), mr.t(), rdn.t(), pre.t(), dmr.t(), drdn.t(), dpre.t(), s, rw);
        auto got_out = bhip->to_host_vec<float>(outf.t()), got_dmr = bhip->to_host_vec<float>(dmr.t());
        auto got_drdn = bhip->to_host_vec<float>(drdn.t()), got_dpre = bhip->to_host_vec<float>(dpre.t());
        std::vector<float> ref_out(M*D), ref_dmr(M*D), ref_drdn(M*D), ref_dpre(M, 0.f);
        for (int m = 0; m < M; ++m) {
            float tr = 1.0f / (1.0f + std::exp(-bf(hpre[m])));
            double acc = 0;
            for (int d = 0; d < D; ++d) {
                size_t i = (size_t)m*D + d;
                float R = bf(hmr[i]) + rw * bf(hrdn[i]);
                ref_out[i] = bf(hh[i]) + s * tr * R;
                float dy = bf(hdo[i]);
                ref_dmr[i] = dy * (s * tr);
                ref_drdn[i] = dy * (s * rw * tr);
                acc += dy * R;
            }
            ref_dpre[m] = s * tr * (1.0f - tr) * (float)acc;
        }
        float r1 = rel_l2(got_out, ref_out), r2 = rel_l2(got_dmr, ref_dmr) + rel_l2(got_drdn, ref_drdn) + rel_l2(got_dpre, ref_dpre);
        T.check(r1 < 0.02f && r2 < 0.02f, "FFE gate_residual fwd+bwd HIP vs float reference", "relL2=" + std::to_string(r1) + "/" + std::to_string(r2));

        auto hho = randn(M*D, 711, 0.7f), hhk = randn(M*D, 712, 0.7f), hpd = randn(M*D, 713, 1.2f), hdl = randn(M*D, 714, 0.5f);
        Buf ho(bhip, {M,D}, DType::BF16), hk(bhip, {M,D}, DType::BF16), pd(bhip, {M,D}, DType::BF16), dl(bhip, {M,D}, DType::BF16);
        Buf od(bhip, {M,D}, DType::BF16), gho(bhip, {M,D}, DType::BF16), ghk(bhip, {M,D}, DType::BF16), gpd(bhip, {M,D}, DType::BF16);
        ho.upload_f(hho); hk.upload_f(hhk); pd.upload_f(hpd); dl.upload_f(hdl);
        bhip->delta_lerp_fwd(ho.t(), hk.t(), pd.t(), od.t());
        bhip->delta_lerp_bwd(dl.t(), ho.t(), hk.t(), pd.t(), gho.t(), ghk.t(), gpd.t());
        auto g_od = bhip->to_host_vec<float>(od.t()), g_gho = bhip->to_host_vec<float>(gho.t());
        auto g_ghk = bhip->to_host_vec<float>(ghk.t()), g_gpd = bhip->to_host_vec<float>(gpd.t());
        std::vector<float> r_od(M*D), r_gho(M*D), r_ghk(M*D), r_gpd(M*D);
        for (size_t i = 0; i < (size_t)M*D; ++i) {
            float beta = 1.0f / (1.0f + std::exp(-bf(hpd[i])));
            float a = bf(hho[i]), k = bf(hhk[i]), dy = bf(hdl[i]);
            r_od[i] = a + beta * (k - a);
            r_gho[i] = dy * (1.0f - beta);
            r_ghk[i] = dy * beta;
            r_gpd[i] = dy * (k - a) * beta * (1.0f - beta);
        }
        float r3 = rel_l2(g_od, r_od), r4 = rel_l2(g_gho, r_gho) + rel_l2(g_ghk, r_ghk) + rel_l2(g_gpd, r_gpd);
        T.check(r3 < 0.02f && r4 < 0.02f, "FFE delta_lerp fwd+bwd HIP vs float reference", "relL2=" + std::to_string(r3) + "/" + std::to_string(r4));
    }

    // 2d-3. v0.4 G1 fused curv_add + G3 dual_update (HIP vs float reference, CPU backend parity)
    {
        auto bf = [](float v) { return Backend::bf16_bits_to_f32(Backend::f32_to_bf16_bits(v)); };
        // --- curv_add: out[e,d] = x[e,d] + curv[e]*w[d]; dw[d] += sum_e curv[e]*dout[e,d]
        int E = 133, D = 64;
        auto hcurv = randn(E, 801, 0.5f), hw = randn(D, 802, 0.4f), hx = randn(E * D, 803, 0.5f), hdo = randn(E * D, 804, 0.4f);
        for (auto& v : hcurv) v = std::max(-1.f, std::min(1.f, v));
        Buf curv(bhip, {E, 1}, DType::BF16), w(bhip, {D, 1}, DType::BF16), x(bhip, {E, D}, DType::BF16);
        Buf out(bhip, {E, D}, DType::BF16), dout(bhip, {E, D}, DType::BF16), dw(bhip, {D}, DType::F32);
        curv.upload_f(hcurv); w.upload_f(hw); x.upload_f(hx); dout.upload_f(hdo); dw.zero();
        bhip->curv_add_fwd(curv.t(), w.t(), x.t(), out.t());
        bhip->curv_add_bwd(dout.t(), curv.t(), dw.t());
        auto g_out = bhip->to_host_vec<float>(out.t()), g_dw = bhip->to_host_vec<float>(dw.t());
        std::vector<float> r_out(E * D), r_dw(D, 0.f), r_dw_cpu(D, 0.f), r_out_cpu(E * D);
        for (int e = 0; e < E; ++e) {
            float c = bf(hcurv[e]);
            for (int d = 0; d < D; ++d) {
                size_t i = (size_t)e * D + d;
                r_out[i] = bf(hx[i]) + c * bf(hw[d]);
                r_dw[d] += c * bf(hdo[i]);
            }
        }
        Buf curvc(bcpu, {E, 1}, DType::BF16), wc(bcpu, {D, 1}, DType::BF16), xc(bcpu, {E, D}, DType::BF16);
        Buf outc(bcpu, {E, D}, DType::BF16), douc(bcpu, {E, D}, DType::BF16), dwc(bcpu, {D}, DType::F32);
        curvc.upload_f(hcurv); wc.upload_f(hw); xc.upload_f(hx); douc.upload_f(hdo); dwc.zero();
        bcpu->curv_add_fwd(curvc.t(), wc.t(), xc.t(), outc.t());
        bcpu->curv_add_bwd(douc.t(), curvc.t(), dwc.t());
        r_out_cpu = bcpu->to_host_vec<float>(outc.t()); r_dw_cpu = bcpu->to_host_vec<float>(dwc.t());
        float c1 = rel_l2(g_out, r_out), c2 = rel_l2(g_dw, r_dw);
        float c3 = rel_l2(g_out, r_out_cpu) + rel_l2(g_dw, r_dw_cpu);
        T.check(c1 < 0.02f && c2 < 0.03f && c3 < 0.02f, "G1 curv_add fwd+bwd HIP vs float ref & CPU",
                "relL2=" + std::to_string(c1) + "/" + std::to_string(c2) + "/" + std::to_string(c3));

        // --- G3 dual_update: S/F dual-bank state (M=97 rows, D=288 exercises >256 column chunks)
        int M = 97, Dd = 288;
        auto hso = randn(M * Dd, 811, 0.5f), hfo = randn(M * Dd, 812, 0.3f), hhk = randn(M * Dd, 813, 0.6f), hpr = randn(M * Dd, 814, 1.5f);
        auto hvs = randn(Dd, 815, 0.6f), has = randn(Dd, 816, 0.7f), haf = randn(Dd, 817, 0.4f);
        for (auto& v : has) v += -10.0f; for (auto& v : haf) v += -2.5f;
        auto hgs = randn(M * Dd, 818, 0.4f), hgf = randn(M * Dd, 819, 0.4f);
        Buf so(bhip, {M, Dd}, DType::BF16), fo(bhip, {M, Dd}, DType::BF16), hk(bhip, {M, Dd}, DType::BF16), pr(bhip, {M, Dd}, DType::BF16);
        Buf vs(bhip, {Dd}, DType::F32), as_(bhip, {Dd}, DType::F32), af(bhip, {Dd}, DType::F32);
        Buf oS(bhip, {M, Dd}, DType::BF16), oF(bhip, {M, Dd}, DType::BF16);
        Buf gS(bhip, {M, Dd}, DType::BF16), gF(bhip, {M, Dd}, DType::BF16);
        Buf dS(bhip, {M, Dd}, DType::BF16), dF(bhip, {M, Dd}, DType::BF16), dhk(bhip, {M, Dd}, DType::BF16), dpr(bhip, {M, Dd}, DType::BF16);
        Buf dwv(bhip, {Dd}, DType::F32), dwas(bhip, {Dd}, DType::F32), dwaf(bhip, {Dd}, DType::F32);
        so.upload_f(hso); fo.upload_f(hfo); hk.upload_f(hhk); pr.upload_f(hpr);
        vs.upload_f(hvs); as_.upload_f(has); af.upload_f(haf); gS.upload_f(hgs); gF.upload_f(hgf);
        dwv.zero(); dwas.zero(); dwaf.zero();
        bhip->dual_update_fwd(so.t(), fo.t(), hk.t(), pr.t(), vs.t(), as_.t(), af.t(), oS.t(), oF.t());
        bhip->dual_update_bwd(gS.t(), gF.t(), so.t(), fo.t(), hk.t(), pr.t(), vs.t(), as_.t(), af.t(),
                              dS.t(), dF.t(), dhk.t(), dpr.t(), dwv.t(), dwas.t(), dwaf.t());
        auto G_oS = bhip->to_host_vec<float>(oS.t()), G_oF = bhip->to_host_vec<float>(oF.t());
        auto G_dS = bhip->to_host_vec<float>(dS.t()), G_dF = bhip->to_host_vec<float>(dF.t());
        auto G_dhk = bhip->to_host_vec<float>(dhk.t()), G_dpr = bhip->to_host_vec<float>(dpr.t());
        auto G_dwv = bhip->to_host_vec<float>(dwv.t()), G_dwas = bhip->to_host_vec<float>(dwas.t()), G_dwaf = bhip->to_host_vec<float>(dwaf.t());
        std::vector<float> R_oS(M * Dd), R_oF(M * Dd), R_dS(M * Dd), R_dF(M * Dd), R_dhk(M * Dd), R_dpr(M * Dd);
        std::vector<float> R_dwv(Dd, 0.f), R_dwas(Dd, 0.f), R_dwaf(Dd, 0.f);
        for (int m = 0; m < M; ++m) for (int d = 0; d < Dd; ++d) {
            size_t i = (size_t)m * Dd + d;
            float s0 = bf(hso[i]), f0 = bf(hfo[i]), kk = bf(hhk[i]);
            float beta = bf(1.0f / (1.0f + std::exp(-bf(hpr[i]))));
            float g = std::tanh(hvs[d]);
            float ds = 1.0f / (1.0f + std::exp(-has[d])), df = 1.0f / (1.0f + std::exp(-haf[d]));
            float lam_s = 1.0f - ds, lam_f = 1.0f - df;
            float e = kk - (s0 + f0);
            float bs = beta * (1.0f - g), bff = beta * g;
            R_oS[i] = lam_s * s0 + bs * e;
            R_oF[i] = lam_f * f0 + bff * e;
            float gs = bf(hgs[i]), gf = bf(hgf[i]);
            float de = bs * gs + bff * gf;
            R_dS[i] = lam_s * gs - de;
            R_dF[i] = lam_f * gf - de;
            R_dhk[i] = de;
            float dbs = gs * e, dbf = gf * e;
            R_dpr[i] = (dbs * (1.0f - g) + dbf * g) * beta * (1.0f - beta);
            R_dwv[d] += beta * (dbf - dbs) * (1.0f - g * g);
            R_dwas[d] += gs * s0 * (-ds * (1.0f - ds));
            R_dwaf[d] += gf * f0 * (-df * (1.0f - df));
        }
        float d1 = rel_l2(G_oS, R_oS) + rel_l2(G_oF, R_oF);
        float d2 = rel_l2(G_dS, R_dS) + rel_l2(G_dF, R_dF) + rel_l2(G_dhk, R_dhk) + rel_l2(G_dpr, R_dpr);
        float d3 = rel_l2(G_dwv, R_dwv) + rel_l2(G_dwas, R_dwas) + rel_l2(G_dwaf, R_dwaf);
        T.check(d1 < 0.02f && d2 < 0.03f && d3 < 0.03f, "G3 dual_update fwd+bwd HIP vs float ref",
                "relL2=" + std::to_string(d1) + "/" + std::to_string(d2) + "/" + std::to_string(d3));
        // CPU backend parity for the same op
        Buf so2(bcpu, {M, Dd}, DType::BF16), fo2(bcpu, {M, Dd}, DType::BF16), hk2(bcpu, {M, Dd}, DType::BF16), pr2(bcpu, {M, Dd}, DType::BF16);
        Buf vs2(bcpu, {Dd}, DType::F32), as2(bcpu, {Dd}, DType::F32), af2(bcpu, {Dd}, DType::F32);
        Buf oS2(bcpu, {M, Dd}, DType::BF16), oF2(bcpu, {M, Dd}, DType::BF16);
        Buf gS2(bcpu, {M, Dd}, DType::BF16), gF2(bcpu, {M, Dd}, DType::BF16);
        Buf dS2(bcpu, {M, Dd}, DType::BF16), dF2(bcpu, {M, Dd}, DType::BF16), dhk2(bcpu, {M, Dd}, DType::BF16), dpr2(bcpu, {M, Dd}, DType::BF16);
        Buf dwv2(bcpu, {Dd}, DType::F32), dwas2(bcpu, {Dd}, DType::F32), dwaf2(bcpu, {Dd}, DType::F32);
        so2.upload_f(hso); fo2.upload_f(hfo); hk2.upload_f(hhk); pr2.upload_f(hpr);
        vs2.upload_f(hvs); as2.upload_f(has); af2.upload_f(haf); gS2.upload_f(hgs); gF2.upload_f(hgf);
        dwv2.zero(); dwas2.zero(); dwaf2.zero();
        bcpu->dual_update_fwd(so2.t(), fo2.t(), hk2.t(), pr2.t(), vs2.t(), as2.t(), af2.t(), oS2.t(), oF2.t());
        bcpu->dual_update_bwd(gS2.t(), gF2.t(), so2.t(), fo2.t(), hk2.t(), pr2.t(), vs2.t(), as2.t(), af2.t(),
                              dS2.t(), dF2.t(), dhk2.t(), dpr2.t(), dwv2.t(), dwas2.t(), dwaf2.t());
        float d4 = rel_l2(G_oS, bcpu->to_host_vec<float>(oS2.t())) + rel_l2(G_oF, bcpu->to_host_vec<float>(oF2.t()))
                 + rel_l2(G_dS, bcpu->to_host_vec<float>(dS2.t())) + rel_l2(G_dF, bcpu->to_host_vec<float>(dF2.t()))
                 + rel_l2(G_dhk, bcpu->to_host_vec<float>(dhk2.t())) + rel_l2(G_dpr, bcpu->to_host_vec<float>(dpr2.t()))
                 + rel_l2(G_dwv, bcpu->to_host_vec<float>(dwv2.t())) + rel_l2(G_dwas, bcpu->to_host_vec<float>(dwas2.t()))
                 + rel_l2(G_dwaf, bcpu->to_host_vec<float>(dwaf2.t()));
        T.check(d4 < 0.03f, "G3 dual_update HIP vs CPU backend parity", "relL2=" + std::to_string(d4));
    }

    // 2e. FCPE/AGE/AST + CSR + named interfaces
    {
        int B = 2, N = 512, A = 128, Ds = 64, kg = 8, ks = 4, kx = 24, K = kg + ks + kx, G = 32;
        std::vector<float> pos_h(B*N*3);
        std::mt19937 rng(601); std::normal_distribution<float> nd(0.f, 1.f);
        for (int i = 0; i < B*N; ++i) {
            float x0 = nd(rng), x1 = nd(rng), x2 = nd(rng), n = std::sqrt(x0*x0+x1*x1+x2*x2);
            pos_h[i*3+0] = x0/n; pos_h[i*3+1] = x1/n; pos_h[i*3+2] = x2/n;
        }
        auto z_h = randn(B*N*4, 602, 0.8f), es_h = randn(B*N*32, 603, 0.5f), xq_h = randn(B*N*64, 604, 0.5f);
        std::vector<float> anc_h(G*3);
        for (int g = 0; g < G; ++g) {
            float y = 1.0f - 2.0f*(g+0.5f)/G, r = std::sqrt(std::max(0.0f, 1.0f - y*y)), phi = g * 2.39996323f;
            anc_h[g*3+0] = r*std::cos(phi); anc_h[g*3+1] = y; anc_h[g*3+2] = r*std::sin(phi);
        }
        auto scores_h = randn(B*N, 605, 1.0f);
        auto cand_s_h = std::vector<int32_t>(N*64);
        auto cand_x_h = std::vector<int32_t>(N*48);
        for (int i = 0; i < N; ++i) {
            std::vector<int32_t> pool; for (int j = 0; j < N; ++j) if (j != i) pool.push_back(j);
            std::mt19937 r2(7000 + i); std::shuffle(pool.begin(), pool.end(), r2);
            for (int c = 0; c < 64; ++c) cand_s_h[i*64 + c] = pool[c];
            for (int c = 0; c < 48; ++c) cand_x_h[i*48 + c] = pool[64 + c];
        }
        std::vector<std::vector<float>> named_st[2];
        std::vector<std::string> bnames = {"xhat","sf","dxh","danc","ef","dpos","dz","des","dxq","agg","dw_edge","dw_rel","dd_rel","dh_all"};
        std::vector<float> st[2]; std::vector<int32_t> act[2], nbr[2];
        std::vector<float> curv_hip, pos_bf;
        for (int s = 0; s < 2; ++s) {
            Backend* b = s ? bhip : bcpu;
            Buf pos(b, {B,N,3}, DType::BF16), z(b, {B,N,4}, DType::BF16), es(b, {B,N,32}, DType::BF16), xq(b, {B,N,64}, DType::BF16);
            Buf anch(b, {G,3}, DType::F32), sf(b, {B*N,G}, DType::BF16), hard(b, {B*N}, DType::I32), ds(b, {B*N,G}, DType::BF16), dxh(b, {B*N,3}, DType::BF16), danc(b, {G,3}, DType::F32);
            Buf xhat(b, {B*N,3}, DType::BF16), sc(b, {B,N}, DType::BF16), act_t(b, {B,A}, DType::I32);
            Buf cs(b, {N,64}, DType::I32), cx(b, {N,48}, DType::I32), nbr_t(b, {B,A,K}, DType::I32);
            Buf ro(b, {B*(N+1)}, DType::I32), re(b, {B*A*K}, DType::I32);
            Buf ef(b, {B*A*K,16}, DType::BF16), def(b, {B*A*K,16}, DType::BF16);
            Buf dpos(b, {B*N,3}, DType::F32), dz(b, {B*N,4}, DType::F32), des(b, {B*N,32}, DType::F32), dxq(b, {B*N,64}, DType::F32);
            Buf agg(b, {B*A, 3*Ds}, DType::BF16), dagg(b, {B*A, 3*Ds}, DType::BF16), h_all(b, {B,N,Ds}, DType::BF16);
            Buf w_edge(b, {B*A,K}, DType::BF16), w_rel(b, {B*A*K,7}, DType::BF16), d_rel(b, {7,Ds}, DType::BF16);
            Buf dh_all(b, {B*N,Ds}, DType::F32), dw_edge(b, {B*A,K}, DType::BF16), dw_rel(b, {B*A*K,7}, DType::BF16), dd_rel(b, {7,Ds}, DType::F32);
            pos.upload_f(pos_h); z.upload_f(z_h); es.upload_f(es_h); xq.upload_f(xq_h); anch.upload_f(anc_h); sc.upload_f(scores_h);
            cs.upload_i(cand_s_h); cx.upload_i(cand_x_h);
            b->sphere_project(pos.t(), xhat.t(), 1e-6f);
            Tensor hard_tt = hard.t();
            b->anchor_soft_assign(xhat.t(), anch.t(), sf.t(), 8.0f, &hard_tt);
            ds.upload_f(randn(B*N*G, 611, 0.3f)); danc.zero();
            b->anchor_soft_assign_bwd(ds.t(), sf.t(), xhat.t(), anch.t(), dxh.t(), danc.t(), 8.0f);
            b->age_select_active(sc.t(), A, act_t.t());
            act[s] = b->to_host_vec<int32_t>(act_t.t());
            b->ast_select_neighbors(pos.t(), es.t(), xq.t(), act_t.t(), cs.t(), cx.t(), kg, ks, kx, nbr_t.t());
            nbr[s] = b->to_host_vec<int32_t>(nbr_t.t());
            b->ast_build_reverse_csr(nbr_t.t(), N, ro.t(), re.t());
            b->ast_edge_feat(nbr_t.t(), act_t.t(), pos.t(), z.t(), es.t(), xq.t(), kg, ks, ef.t());
            if (s == 1) {
                Buf curv(b, {B*A*K}, DType::BF16);
                b->ast_edge_curv(pos.t(), act_t.t(), nbr_t.t(), curv.t());
                curv_hip = b->to_host_vec<float>(curv.t()); pos_bf = b->to_host_vec<float>(pos.t());
            }
            def.upload_f(randn(B*A*K*16, 612, 0.4f));
            b->ast_edge_feat_bwd(def.t(), nbr_t.t(), act_t.t(), pos.t(), z.t(), es.t(), xq.t(), ro.t(), re.t(), N, kg, ks, dpos.t(), dz.t(), des.t(), dxq.t());
            auto hh = randn(B*N*Ds, 613, 0.6f), weh = randn(B*A*K, 614, 0.4f), wrh = randn(B*A*K*7, 615, 0.3f), drh = randn(7*Ds, 616, 0.3f), daggh = randn(B*A*3*Ds, 617, 0.5f);
            for (auto& w : weh) w = 0.5f + 0.4f * w;
            h_all.upload_f(hh); w_edge.upload_f(weh); w_rel.upload_f(wrh); d_rel.upload_f(drh); dagg.upload_f(daggh); dd_rel.zero();
            b->ast_agg_fwd(h_all.t(), nbr_t.t(), w_edge.t(), w_rel.t(), d_rel.t(), agg.t(), kg, ks);
            b->ast_agg_bwd(dagg.t(), h_all.t(), nbr_t.t(), w_edge.t(), w_rel.t(), d_rel.t(), ro.t(), re.t(), N, kg, ks, dh_all.t(), dw_edge.t(), dw_rel.t(), dd_rel.t());
            std::vector<std::vector<float>> cur;
            for (auto* bf : {&xhat, &sf, &dxh, &danc, &ef, &dpos, &dz, &des, &dxq, &agg, &dw_edge, &dw_rel, &dd_rel, &dh_all}) {
                auto v = b->to_host_vec<float>(bf->t()); cur.push_back(v);
                st[s].insert(st[s].end(), v.begin(), v.end());
            }
            named_st[s] = cur;
        }
        bool act_match = true;
        for (int b = 0; b < B; ++b) {
            std::vector<int> s0(act[0].begin()+b*A, act[0].begin()+(b+1)*A), s1(act[1].begin()+b*A, act[1].begin()+(b+1)*A);
            std::sort(s0.begin(), s0.end()); std::sort(s1.begin(), s1.end());
            std::set<int> uniq(s1.begin(), s1.end());
            if (s0 != s1 || (int)uniq.size() != A) act_match = false;
        }
        T.check(act_match, "age_select_active exact top-A distinct node ids (A=128)");
        std::string per_name;
        bool each_ok = all_finite(st[1]);
        for (size_t i = 0; i < bnames.size(); ++i) {
            float rr = rel_l2(named_st[0][i], named_st[1][i]);
            per_name += bnames[i] + "=" + std::to_string(rr) + " ";
            float lim = (bnames[i] == "dpos" ? 0.06f : 0.03f);
            if (rr > lim) each_ok = false;
        }
        T.check(each_ok, "FCPE + AST per-tensor parity HIP vs CPU", per_name);
        {
            // v0.3 G1 curvature proxy: HIP kernel vs host reference (ties tolerated via tolerant strict count)
            double sum_abs = 0; int nbad = 0;
            auto unit = [&](int bb, int g, float* o) {
                const float* p = &pos_bf[((size_t)bb * N + g) * 3];
                float n = sqrtf(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]) + 1e-12f;
                o[0] = p[0] / n; o[1] = p[1] / n; o[2] = p[2] / n;
            };
            for (int bb = 0; bb < B; ++bb) for (int aa = 0; aa < A; ++aa) for (int k = 0; k < K; ++k) {
                int gi = act[1][bb*A+aa], gj = nbr[1][(bb*A+aa)*K+k];
                float ui[3], uj[3], um[3]; unit(bb, gi, ui); unit(bb, gj, uj);
                float cij = ui[0]*uj[0] + ui[1]*uj[1] + ui[2]*uj[2];
                int n_close = 0, n_tot = 0;
                for (int m = 0; m < K; ++m) {
                    if (m == k) continue;
                    int gm = nbr[1][(bb*A+aa)*K+m]; if (gm == gj) continue;
                    unit(bb, gm, um); float cjm = uj[0]*um[0] + uj[1]*um[1] + uj[2]*um[2];
                    if (cjm > cij + 1e-4f) ++n_close;
                    ++n_tot;
                }
                float ref = n_tot > 0 ? (2.0f * n_close / (float)n_tot - 1.0f) : 0.0f;
                float got = curv_hip[(size_t)(bb*A+aa)*K+k];
                if (!(got == got)) { ++nbad; continue; }
                sum_abs += fabs(got - ref);
            }
            double mad = sum_abs / ((double)B*A*K);
            T.check(nbad == 0 && mad < 0.08, "G1 ast_edge_curv HIP vs host reference", "mean_abs_diff=" + std::to_string(mad));
        }
        {
            Backend* b = bhip;
            Buf nbr_t(b, {B,A,K}, DType::I32), ro(b, {B*(N+1)}, DType::I32), re(b, {B*A*K}, DType::I32);
            nbr_t.upload_i(nbr[1]);
            b->ast_build_reverse_csr(nbr_t.t(), N, ro.t(), re.t());
            auto ro_h = b->to_host_vec<int32_t>(ro.t()), re_h = b->to_host_vec<int32_t>(re.t());
            bool csr_ok = true;
            std::vector<int> seen(B*A*K, 0);
            for (int bb = 0; bb < B; ++bb) {
                if (ro_h[bb*(N+1)] != 0 || ro_h[bb*(N+1)+N] != A*K) csr_ok = false;
                for (int g = 0; g < N; ++g) {
                    int p0 = ro_h[bb*(N+1)+g], p1 = ro_h[bb*(N+1)+g+1];
                    if (p1 < p0) csr_ok = false;
                    for (int p = p0; p < p1; ++p) {
                        int e = re_h[bb*A*K + p];
                        if (e < bb*A*K || e >= (bb+1)*A*K) { csr_ok = false; continue; }
                        if (nbr[1][e] != g) csr_ok = false;
                        seen[e]++;
                    }
                }
            }
            for (int cnt : seen) if (cnt != 1) csr_ok = false;
            T.check(csr_ok, "AST reverse CSR: exact permutation of all flat edges, correct destination bucket");
            Buf inp(b, {256, 128}, DType::BF16), ast(b, {256, 128}, DType::BF16), ov(b, {256, 128}, DType::BF16), outp(b, {256, 128}, DType::BF16);
            inp.upload_f(randn(256*128, 621, 0.5f)); ast.upload_f(randn(256*128, 622, 0.5f)); ov.upload_f(randn(256*128, 623, 0.5f));
            b->rational_sxpl(inp.t(), ast.t(), ov.t(), outp.t());
            auto o1 = b->to_host_vec<float>(outp.t());
            Buf stt(b, {B,N,64}, DType::BF16), gr(b, {B,N}, DType::I32), go(b, {B,16,64}, DType::BF16), tp(b, {B,N,8}, DType::I32), po(b, {B,N,64}, DType::BF16);
            stt.upload_f(randn(B*N*64, 624, 0.5f));
            std::vector<int32_t> gh(B*N), th(B*N*8);
            for (int i = 0; i < B*N; ++i) gh[i] = i % 16;
            for (int i = 0; i < B*N*8; ++i) th[i] = (i * 37) % N;
            gr.upload_i(gh); tp.upload_i(th);
            b->overlap_reduce(stt.t(), gr.t(), go.t());
            b->propagate(stt.t(), tp.t(), po.t());
            T.check(all_finite(o1) && all_finite(b->to_host_vec<float>(go.t())) && all_finite(b->to_host_vec<float>(po.t())),
                    "Named Backend interface rational_sxpl/folding/overlap_reduce/propagate finite");
        }
    }

    // 3. Autograd composite graph: CPU vs HIP + multi-root equivalence
    {
        AGContext cpu_c, hip_c;
        cpu_c.init(bcpu);
        hip_c.init(bhip);
        // CPU multi-root
        auto roots_c = cpu_c.forward_roots();
        cpu_c.ag.backward_from_many(roots_c, {cpu_c.gm0->t(), cpu_c.gm1->t(), cpu_c.gm2->t()});
        auto dw_c_multi = get_dw_all(bcpu, cpu_c.pool);
        // HIP multi-root
        auto roots_h = hip_c.forward_roots();
        hip_c.ag.backward_from_many(roots_h, {hip_c.gm0->t(), hip_c.gm1->t(), hip_c.gm2->t()});
        auto dw_h_multi = get_dw_all(bhip, hip_c.pool);
        float rc = rel_l2(dw_c_multi, dw_h_multi);
        T.check(all_finite(dw_h_multi) && rc < 0.05f, "Autograd composite graph dw_f32 HIP vs CPU (14 param tensors, all ops)",
                "relL2=" + std::to_string(rc) + " num_dw_floats=" + std::to_string(dw_h_multi.size()));

        // Multi-root vs sum of single-root on HIP
        auto r0 = hip_c.forward_roots();
        hip_c.ag.backward_from(r0[0], hip_c.gm0->t());
        auto dw_s0 = get_dw_all(bhip, hip_c.pool);
        auto r1 = hip_c.forward_roots();
        hip_c.ag.backward_from(r1[1], hip_c.gm1->t());
        auto dw_s1 = get_dw_all(bhip, hip_c.pool);
        auto r2 = hip_c.forward_roots();
        hip_c.ag.backward_from(r2[2], hip_c.gm2->t());
        auto dw_s2 = get_dw_all(bhip, hip_c.pool);
        std::vector<float> dw_sum(dw_s0.size(), 0.f);
        for (size_t i = 0; i < dw_sum.size(); ++i) dw_sum[i] = dw_s0[i] + dw_s1[i] + dw_s2[i];
        float rsum = rel_l2(dw_h_multi, dw_sum);
        T.check(rsum < 0.02f, "backward_from_many equals sum of individual single-root gradients", "relL2=" + std::to_string(rsum));

        // Directional FD w.r.t. parameter w1 on CPU (BF16 forward noise averaged over 4 directions)
        auto param_fd_check = [&](ParamTensor* p) {
            float relerrs[4];
            float eps = 0.03f;
            for (int d = 0; d < 4; ++d) {
                auto dir = randn(p->numel, 5000 + d, 0.25f);
                auto w_orig = std::vector<float>(p->numel);
                std::memcpy(w_orig.data(), p->w_f32, p->numel*4);
                auto perturb_and_loss = [&](float sign) {
                    std::vector<float> wn(p->numel);
                    for (int64_t i = 0; i < p->numel; ++i) wn[i] = w_orig[i] + sign * eps * dir[i];
                    std::memcpy(p->w_f32, wn.data(), p->numel*4);
                    Tensor tf(p->w_f32, DType::F32, p->shape, true), tb(p->w_bf16, DType::BF16, p->shape, true);
                    bcpu->cast_f32_to_bf16(tf, tb);
                    auto roots = cpu_c.forward_roots();
                    std::vector<Tensor> gs = {cpu_c.gm0->t(), cpu_c.gm1->t(), cpu_c.gm2->t()};
                    std::vector<float> gsh[3];
                    float L = 0;
                    for (int k = 0; k < 3; ++k) {
                        gsh[k] = bcpu->to_host_vec<float>(gs[k]);
                        auto rv = bcpu->to_host_vec<float>(roots[k].t);
                        for (size_t i = 0; i < rv.size(); ++i) L += rv[i] * gsh[k][i];
                    }
                    return L;
                };
                float lp = perturb_and_loss(+1.0f), lm = perturb_and_loss(-1.0f);
                float fd = (lp - lm) / (2.0f * eps);
                std::memcpy(p->w_f32, w_orig.data(), p->numel*4);
                Tensor tf(p->w_f32, DType::F32, p->shape, true), tb(p->w_bf16, DType::BF16, p->shape, true);
                bcpu->cast_f32_to_bf16(tf, tb);
                auto roots = cpu_c.forward_roots();
                cpu_c.ag.backward_from_many(roots, {cpu_c.gm0->t(), cpu_c.gm1->t(), cpu_c.gm2->t()});
                auto dw = get_dw_all(bcpu, cpu_c.pool);
                // find offset of p in params
                size_t off = 0; for (auto* q : cpu_c.pool.params()) { if (q == p) break; off += q->numel; }
                double dot = 0; for (int64_t i = 0; i < p->numel; ++i) dot += (double)dw[off + i] * dir[i];
                float an = (float)dot;
                relerrs[d] = std::fabs(fd - an) / (std::fabs(fd) + std::fabs(an) + 1e-4f);
            }
            float avg = 0; for (float r : relerrs) avg += r; avg /= 4.0f;
            return avg;
        };
        float fe1 = param_fd_check(cpu_c.wb2);
        float fe2 = param_fd_check(cpu_c.wq);
        T.check(fe1 < 0.08f && fe2 < 0.08f, "End-to-end Autograd directional FD on composite graph (wb2 & wq)",
                "avg relerr wb2=" + std::to_string(fe1) + " wq=" + std::to_string(fe2));
    }

    std::printf("=== P0 SUMMARY: passed=%d failed=%d ===\n", T.passed, T.failed);
    {
        std::ofstream f("K:\\SXPL4D\\runs\\p0_results.json");
        f << "{\n  \"passed\": " << T.passed << ",\n  \"failed\": " << T.failed << ",\n  \"items\": [\n";
        for (size_t i = 0; i < T.names.size(); ++i) {
            f << "    {\"name\": \"" << T.names[i] << "\", \"detail\": \"" << T.details[i] << "\"}" << (i+1 < T.names.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    return T.failed ? 1 : 0;
}

int main() {
    try { return main_impl(); }
    catch (const std::exception& e) { std::printf("[FATAL EXCEPTION] %s\n", e.what()); std::fflush(stdout); return 2; }
    catch (...) { std::printf("[FATAL UNKNOWN EXCEPTION]\n"); std::fflush(stdout); return 3; }
}

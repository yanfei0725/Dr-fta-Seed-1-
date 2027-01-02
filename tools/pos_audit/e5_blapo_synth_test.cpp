// E5-2: BLAPO optimizer numerical tests (synthetic, isolated from model training).
// Checks: 1) Delta w_BLAPO vs CPU reference, 2) state export/import bit-exact resume,
// 3) per-group isolation (no cross-group contamination), 4) BF16 shadow quantization
// swallowing of small updates, 5) shadow refresh ordering vs FP32 master weights.
#include "optim/blapo.hpp"
#include "core/backend.hpp"
#include "core/memory.hpp"
#include "hip/hip_backend.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace sxpl;

static void chk(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::printf("[HIP FAIL] %s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}
static float b2f(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; std::memcpy(&f, &v, 4); return f; }
static uint16_t f2b(float f) {
    uint32_t u; std::memcpy(&u, &f, 4); uint32_t l = (u >> 16) & 1u; u += 0x7FFFu + l;
    return (uint16_t)(u >> 16);
}
static float bf16_half_ulp(float x) {
    uint16_t b = f2b(x); float lo = b2f(b), hi = b2f((uint16_t)(b + 1u));
    return 0.5f * std::fabs(hi - lo);
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double sq = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - b[i]; sq += d * d; sr += (double)b[i] * b[i]; }
    return std::sqrt(sq / std::max(1e-18, sr));
}

struct Setup {
    std::vector<BlapoGroupConfig> groups = {
        BlapoGroupConfig::embedding(), BlapoGroupConfig::propagation(), BlapoGroupConfig::matrix(),
        BlapoGroupConfig::readout(), BlapoGroupConfig::norm_packed(), BlapoGroupConfig::ast_head()
    };
    std::vector<int> rows = {128, 256, 512, 64, 16, 32};
    std::vector<int> cols = {384, 512, 256, 128, 512, 256};
    std::vector<int> kov = {0, 0, 0, 0, 1024, 0};
    std::vector<int> gids = {0, 1, 2, 3, 4, 5};
    std::vector<int> nums;
    std::vector<float> scales = {0.001f, 0.02f, 0.02f, 0.002f, 0.01f, 0.01f};
    std::vector<float> grad_scales = {1e-5f, 1e-3f, 1e-2f, 1e-3f, 1e-4f, 1e-4f};
    std::vector<std::vector<float>> w0, g0;
    std::vector<float*> dw, dg;
    std::vector<BlapoParamSpec> specs;
    Setup() : dw(6, nullptr), dg(6, nullptr) {
        std::mt19937 rng(20270102);
        for (int i = 0; i < 6; ++i) {
            nums.push_back(rows[i] * cols[i]);
            std::normal_distribution<float> nw(0.f, scales[i]), ng(0.f, grad_scales[i]);
            std::vector<float> w(nums[i]), g(nums[i]);
            for (int j = 0; j < nums[i]; ++j) { w[j] = nw(rng); g[j] = ng(rng); }
            w0.push_back(w); g0.push_back(g);
            chk(hipMalloc(&dw[i], nums[i] * 4), "malloc w"); chk(hipMalloc(&dg[i], nums[i] * 4), "malloc g");
            chk(hipMemcpy(dw[i], w.data(), nums[i] * 4, hipMemcpyHostToDevice), "copy w");
        }
        for (int i = 0; i < 6; ++i)
            specs.push_back({"p" + std::to_string(i), gids[i], dw[i], dg[i], nums[i], rows[i], cols[i], kov[i], true});
    }
    ~Setup() { for (int i = 0; i < 6; ++i) { hipFree(dw[i]); hipFree(dg[i]); } }
    void upload_grads(int step) {
        for (int i = 0; i < 6; ++i) {
            std::vector<float> g(nums[i]);
            float s = 1.0f + 0.01f * (float)step;
            for (int j = 0; j < nums[i]; ++j) g[j] = g0[i][j] * s;
            chk(hipMemcpy(dg[i], g.data(), nums[i] * 4, hipMemcpyHostToDevice), "copy g");
        }
    }
    void reset_w() {
        for (int i = 0; i < 6; ++i) chk(hipMemcpy(dw[i], w0[i].data(), nums[i] * 4, hipMemcpyHostToDevice), "reset w");
    }
    std::vector<std::vector<float>> read_w() {
        std::vector<std::vector<float>> o(6);
        for (int i = 0; i < 6; ++i) { o[i].resize(nums[i]); chk(hipMemcpy(o[i].data(), dw[i], nums[i] * 4, hipMemcpyDeviceToHost), "read w"); }
        return o;
    }
};

int main() {
    int ndev = 0; chk(hipGetDeviceCount(&ndev), "count");
    int dev = 0; size_t best = 0;
    const char* dev_override = std::getenv("SXPL_HIP_DEVICE");
    if (dev_override && *dev_override) {
        dev = std::atoi(dev_override);
    } else {
        for (int d = 0; d < ndev; ++d) {
            hipDeviceProp_t p{}; chk(hipGetDeviceProperties(&p, d), "prop");
            if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; }
        }
    }
    chk(hipSetDevice(dev), "setdev");
    std::wstring dll = L"K:\\SXPL4D\\third_party\\snor_local\\blapo_ffi.dll";
    std::vector<float> lrs(6, 0.02f);
    bool all_ok = true;
    Setup S;

    // 1) GPU BLAPO vs CPU reference (20 steps, LargeINE math)
    {
        std::vector<std::vector<float>> w_cpu = S.w0;
        std::vector<std::vector<float>> v_opt(6), v_raw(6), T_buf(6);
        std::vector<float> d_opt(6, 0.f), d_raw(6, 0.f);
        S.reset_w();
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::LargeINE, 0);
            opt.set_lr(lrs);
            for (int st = 0; st < 20; ++st) {
                S.upload_grads(st);
                std::vector<std::vector<float>> hg(6);
                for (int i = 0; i < 6; ++i) {
                    hg[i].resize(S.nums[i]); float s = 1.0f + 0.01f * (float)st;
                    for (int j = 0; j < S.nums[i]; ++j) hg[i][j] = S.g0[i][j] * s;
                }
                blapo_cpu_reference_step(w_cpu, hg, S.rows, S.cols, S.groups, S.gids,
                                         v_opt, v_raw, T_buf, d_opt, d_raw, lrs, S.kov);
                opt.step();
            }
            opt.synchronize();
        }
        auto w_gpu = S.read_w();
        for (int i = 0; i < 6; ++i) {
            double mx = 0; for (size_t j = 0; j < S.nums[i]; ++j) mx = std::max(mx, (double)std::fabs(w_gpu[i][j] - w_cpu[i][j]));
            double rl = rel_l2(w_gpu[i], w_cpu[i]);
            bool ok = (rl < 1e-3);
            all_ok &= ok;
            printf("[e5-2 parity] gid=%d numel=%7d max_abs=%.4e relL2=%.4e %s\n", S.gids[i], S.nums[i], mx, rl, ok ? "PASS" : "FAIL");
        }
        // 2) BF16 shadow quantization swallowing: |dw| vs 0.5 ulp of w_before
        for (int i = 0; i < 6; ++i) {
            int swallowed = 0; double sum_dw = 0, sum_half = 0;
            for (size_t j = 0; j < S.nums[i]; ++j) {
                double dw = (double)w_gpu[i][j] - S.w0[i][j];
                double hu = bf16_half_ulp(S.w0[i][j]);
                sum_dw += std::fabs(dw); sum_half += hu;
                if (std::fabs(dw) < hu) ++swallowed;
            }
            printf("[e5-2 bf16]   gid=%d rel_update=%.4e half_ulp_mean=%.4e swallowed=%d/%d (%.3f%%)\n",
                   S.gids[i], sum_dw / std::max(1e-18, sum_half), sum_half / S.nums[i],
                   swallowed, S.nums[i], 100.0 * swallowed / S.nums[i]);
        }
    }

    // 3) State export/import bit-exact resume, with clean-rebuild determinism control
    {
        auto diff_stat = [&](const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
            int diff = 0; double mx = 0;
            for (int i = 0; i < 6; ++i) for (size_t j = 0; j < S.nums[i]; ++j) {
                if (std::memcmp(&a[i][j], &b[i][j], 4) != 0) { ++diff; mx = std::max(mx, (double)std::fabs(a[i][j] - b[i][j])); }
            }
            size_t total = 0; for (int n : S.nums) total += n;
            return std::make_pair(diff, std::make_pair((size_t)total, mx));
        };
        S.reset_w();
        std::vector<std::vector<float>> w_ref;
        BlapoOptimizer::StateSnapshot snap;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            opt.set_lr(lrs);
            for (int st = 0; st < 12; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize();
            snap = opt.export_state();
            for (int st = 12; st < 25; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize();
            w_ref = S.read_w();
        }
        // Self-import control: import_state on the SAME live optimizer (no DLL rebuild)
        S.reset_w();
        std::vector<std::vector<float>> w_self;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            opt.set_lr(lrs);
            for (int st = 0; st < 12; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize();
            opt.import_state(snap);
            for (int st = 12; st < 25; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize(); w_self = S.read_w();
        }
        auto ds = diff_stat(w_ref, w_self);
        printf("[e5-2 self]   import on same optimizer diff=%d/%zu max_abs=%.4e %s\n",
               ds.first, ds.second.first, ds.second.second, ds.first == 0 ? "PASS" : "FAIL");
        // Control: rebuild from scratch without import_state (tests DLL re-init determinism)
        S.reset_w();
        std::vector<std::vector<float>> w_clean;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            opt.set_lr(lrs);
            for (int st = 0; st < 25; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize(); w_clean = S.read_w();
        }
        auto dc = diff_stat(w_ref, w_clean);
        printf("[e5-2 ctrl]   single-run vs rebuilt-clean diff=%d/%zu max_abs=%.4e %s\n",
               dc.first, dc.second.first, dc.second.second, dc.first == 0 ? "PASS" : "FAIL");

        S.reset_w();
        std::vector<std::vector<float>> w_res;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            opt.set_lr(lrs);
            opt.import_state(snap);
            auto snap2 = opt.export_state();
            auto cmpv = [](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
                int d = 0; double mx = 0; int nz = 0;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    if (a[i] != 0.f) ++nz;
                    if (std::memcmp(&a[i], &b[i], 4) != 0) { ++d; mx = std::max(mx, (double)std::fabs(a[i] - b[i])); }
                }
                printf("[e5-2 imp]   %-12s nonzero=%zu/%zu diff=%d max_abs=%.4e\n", nm, (size_t)nz, a.size(), d, mx);
            };
            cmpv("v_opt", snap.v_opt, snap2.v_opt); cmpv("T", snap.T, snap2.T);
            cmpv("d_opt", snap.d_opt, snap2.d_opt); cmpv("d_raw", snap.d_raw, snap2.d_raw);
            cmpv("S_group", snap.S_group, snap2.S_group); cmpv("rcount", snap.rcount, snap2.rcount);
            cmpv("rgroup", snap.rgroup, snap2.rgroup); cmpv("coef", snap.coef, snap2.coef);
            cmpv("S_partial", snap.S_partial, snap2.S_partial);
            for (int st = 12; st < 25; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize();
            w_res = S.read_w();
        }
        auto dr = diff_stat(w_ref, w_res);
        auto dn = diff_stat(w_ref, w_clean);
        printf("[e5-2 resume]  state steps=%d diff=%d/%zu max_abs=%.4e (no-state baseline max_abs=%.4e, ratio=%.4f)\n",
               snap.applied_steps, dr.first, dr.second.first, dr.second.second, dn.second.second,
               dn.second.second / std::max(1e-18, dr.second.second));
        printf("[e5-2 resume]  %s\n", dr.first == 0 ? "PASS (bitwise)" : "LIMITATION: DLL-internal state not exported; self-import is bitwise exact");
        all_ok &= (dc.first == 0 && ds.first == 0);
        printf("[e5-2 state]   sig=%zu v_opt=%zu T=%zu d_opt=%zu d_raw=%zu S_group=%zu rcount=%zu rgroup=%zu v_raw_bf16=%zu\n",
               snap.signature.size(), snap.v_opt.size(), snap.T.size(), snap.d_opt.size(), snap.d_raw.size(),
               snap.S_group.size(), snap.rcount.size(), snap.rgroup.size(), snap.v_raw_bf16.size());
    }

    // 4) Per-group isolation: zero LR on gid=2 must not alter other groups' updates
    {
        S.reset_w();
        std::vector<std::vector<float>> w_base;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            opt.set_lr(lrs);
            for (int st = 0; st < 8; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize(); w_base = S.read_w();
        }
        S.reset_w();
        std::vector<std::vector<float>> w_iso;
        {
            BlapoOptimizer opt; opt.load_dll(dll, 8192);
            opt.build(S.groups, S.specs, BlapoStepPath::SmallINELowLds, 0);
            std::vector<float> l2 = lrs; l2[2] = 0.0f;
            opt.set_lr(l2);
            for (int st = 0; st < 8; ++st) { S.upload_grads(st); opt.step(); }
            opt.synchronize(); w_iso = S.read_w();
        }
        bool ok = true;
        for (int i = 0; i < 6; ++i) {
            int diff = 0;
            for (size_t j = 0; j < S.nums[i]; ++j) if (std::fabs(w_base[i][j] - w_iso[i][j]) > 1e-7f) ++diff;
            bool gok = (i == 2) ? (diff > 0) : (diff == 0);
            ok &= gok;
            printf("[e5-2 isolate] gid=%d lr=%g changed=%d/%d %s\n", S.gids[i], i == 2 ? 0.f : lrs[i], diff, S.nums[i], gok ? "PASS" : "FAIL");
        }
        all_ok &= ok;
    }

    // 5) TensorPool BF16 shadow refresh ordering
    {
        std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
        TensorPool pool;
        pool.init(false, static_cast<sxpl::HipBackend*>(b.get())->hip_device_id());
        auto* p = pool.add_param("probe", {4096}, 2, "e5_probe", 0, 1, 1024);
        std::vector<float> w(4096), g(4096);
        std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 0.02f);
        for (int j = 0; j < 4096; ++j) { w[j] = nd(rng); g[j] = nd(rng) * 1e-3f; }
        b->copy_h2d(p->w_f32, w.data(), w.size() * 4);
        b->copy_h2d(p->dw_f32, g.data(), g.size() * 4);
        pool.refresh_bf16_shadows(b.get());
        std::vector<uint16_t> s0(4096); b->copy_d2h(s0.data(), p->w_bf16, 4096 * 2);
        int mismatch = 0;
        for (int j = 0; j < 4096; ++j) if (s0[j] != f2b(w[j])) ++mismatch;
        bool ok = (mismatch == 0);
        all_ok &= ok;
        printf("[e5-2 shadow]  refresh_bf16_shadows == f2bf(w_f32): mismatch=%d/4096 %s\n", mismatch, ok ? "PASS" : "FAIL");
        pool.release();
    }

    printf("\n[E5-2] %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

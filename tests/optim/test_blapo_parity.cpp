// BLAPO native FFI tests: 1) parity on 3 native paths, 2) LR sweep (trust-scale LR),
// 3) real 2D-shaped ~64M param throughput benchmark across step paths & workers.
#include "optim/blapo.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <string>
#include <algorithm>

using namespace sxpl;

static void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::printf("HIP FAIL %s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}

static int select_dgpu() {
    int ndev = 0; hip_ok(hipGetDeviceCount(&ndev), "count");
    int chosen = 0; size_t best = 0;
    const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
    if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
    else {
        for (int d = 0; d < ndev; ++d) {
            hipDeviceProp_t p; hip_ok(hipGetDeviceProperties(&p, d), "prop");
            if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; chosen = d; }
        }
    }
    hip_ok(hipSetDevice(chosen), "setdev");
    return chosen;
}

int main() {
    int dev = select_dgpu();
    hipDeviceProp_t cp; hip_ok(hipGetDeviceProperties(&cp, dev), "prop2");
    std::printf("[GPU] device %d %s (%s)\n", dev, cp.name, cp.gcnArchName);
    std::wstring dll = L"K:\\SXPL4D\\third_party\\snor_local\\blapo_ffi.dll";

    std::vector<BlapoGroupConfig> groups = {
        BlapoGroupConfig::embedding(), BlapoGroupConfig::propagation(),
        BlapoGroupConfig::matrix(), BlapoGroupConfig::readout(), BlapoGroupConfig::norm_packed()
    };
    // 2D shapes give k~block_min (not 1 giant block!)
    std::vector<int> rows = {128, 256, 512, 64, 8};
    std::vector<int> cols = {384, 512, 256, 128, 1000}; // tensor 4 is 8000 packed norm/bias/gates (k_override=1024)
    std::vector<int> kov = {0, 0, 0, 0, 1024};
    std::vector<int> gids = {0, 1, 2, 3, 4};
    std::vector<int> nums(5);
    for (int i = 0; i < 5; ++i) nums[i] = rows[i] * cols[i];

    std::mt19937 rng(777);
    std::vector<float> stds = {0.001f, 0.02f, 0.02f, 0.002f, 0.01f};
    std::vector<std::vector<float>> w_init(5), target(5);
    for (int i = 0; i < 5; ++i) {
        std::normal_distribution<float> nd(0.0f, stds[i]);
        std::normal_distribution<float> nt(0.05f, 0.02f); // target far from tiny init -> real displacement needed!
        w_init[i].resize(nums[i]); target[i].resize(nums[i]);
        for (int j = 0; j < nums[i]; ++j) { w_init[i][j] = nd(rng); target[i][j] = nt(rng); }
    }

    auto eval_loss = [&](const std::vector<std::vector<float>>& w) {
        double s = 0;
        for (int i = 0; i < 5; ++i) for (int j = 0; j < nums[i]; ++j) {
            double d = w[i][j] - target[i][j]; s += 0.5 * d * d;
        }
        return s / 5.0;
    };
    double l0 = eval_loss(w_init);

    // 1) Parity at lr=0.05 across 3 native paths
    for (auto path : {BlapoStepPath::LargeINE, BlapoStepPath::SmallINE, BlapoStepPath::SmallINELowLds}) {
        std::vector<float> lr_list = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        std::vector<std::vector<float>> w_cpu = w_init;
        std::vector<std::vector<float>> v_opt(5), v_raw(5), T_buf(5);
        std::vector<float> d_opt(5, 0.0f), d_raw(5, 0.0f);

        std::vector<std::vector<float>> h_w = w_init;
        std::vector<float*> dw(5), dg(5);
        for (int i = 0; i < 5; ++i) {
            hip_ok(hipMalloc(&dw[i], nums[i] * 4), "mw"); hip_ok(hipMalloc(&dg[i], nums[i] * 4), "mg");
            hip_ok(hipMemcpy(dw[i], w_init[i].data(), nums[i] * 4, hipMemcpyHostToDevice), "cw");
        }
        std::vector<BlapoParamSpec> specs;
        for (int i = 0; i < 5; ++i) {
            BlapoParamSpec sp{"p" + std::to_string(i), gids[i], dw[i], dg[i], nums[i], rows[i], cols[i], kov[i], true};
            specs.push_back(sp);
        }
        BlapoOptimizer opt; opt.load_dll(dll, 8192);
        opt.build(groups, specs, path, 0);
        opt.set_lr(lr_list);
        std::vector<std::vector<float>> hg(5, std::vector<float>(1));
        for (int step = 0; step < 50; ++step) {
            for (int i = 0; i < 5; ++i) {
                hg[i].resize(nums[i]);
                for (int j = 0; j < nums[i]; ++j) hg[i][j] = w_cpu[i][j] - target[i][j];
                hip_ok(hipMemcpy(dg[i], hg[i].data(), nums[i] * 4, hipMemcpyHostToDevice), "cg");
            }
            blapo_cpu_reference_step(w_cpu, hg, rows, cols, groups, gids, v_opt, v_raw, T_buf, d_opt, d_raw, lr_list, kov);
            opt.step();
        }
        opt.synchronize();
        for (int i = 0; i < 5; ++i) hip_ok(hipMemcpy(h_w[i].data(), dw[i], nums[i] * 4, hipMemcpyDeviceToHost), "rw");
        double max_abs = 0;
        for (int i = 0; i < 5; ++i) for (int j = 0; j < nums[i]; ++j) max_abs = std::max(max_abs, (double)std::fabs(h_w[i][j] - w_cpu[i][j]));
        const char* pname = path == BlapoStepPath::LargeINE ? "LargeINE" : (path == BlapoStepPath::SmallINE ? "SmallINE" : "SmallINELowLds");
        std::printf("[PARITY %-15s] 50-step lr=0.05 loss %.4f -> GPU %.4f vs CPU %.4f | max_abs_diff=%.3e\n",
                    pname, l0, eval_loss(h_w), eval_loss(w_cpu), max_abs);
        for (int i = 0; i < 5; ++i) { hip_ok(hipFree(dw[i]), "fw"); hip_ok(hipFree(dg[i]), "fg"); }
    }

    // 2) LR sweep on clean quadratic for 120 steps (checks trust-scale lr and stability)
    std::printf("\n[LR SWEEP] quadratic 0.5||w-target||^2, target mean 0.05, 120 steps (SmallINELowLds)\n");
    for (float lr : {0.001f, 0.005f, 0.01f, 0.03f, 0.1f, 0.3f, 1.0f, 3.0f}) {
        std::vector<float*> dw(5), dg(5);
        for (int i = 0; i < 5; ++i) {
            hip_ok(hipMalloc(&dw[i], nums[i] * 4), "mw"); hip_ok(hipMalloc(&dg[i], nums[i] * 4), "mg");
            hip_ok(hipMemcpy(dw[i], w_init[i].data(), nums[i] * 4, hipMemcpyHostToDevice), "cw");
        }
        std::vector<BlapoParamSpec> specs;
        for (int i = 0; i < 5; ++i) specs.push_back({"p", gids[i], dw[i], dg[i], nums[i], rows[i], cols[i], kov[i], true});
        BlapoOptimizer opt; opt.load_dll(dll, 8192);
        opt.build(groups, specs, BlapoStepPath::SmallINELowLds, 0);
        std::vector<float> lrs(5, lr);
        opt.set_lr(lrs);
        std::vector<std::vector<float>> hw(5, std::vector<float>(1)), hg(5, std::vector<float>(1));
        std::vector<float> log_at = {};
        for (int step = 0; step <= 120; ++step) {
            double ls = 0;
            for (int i = 0; i < 5; ++i) {
                hw[i].resize(nums[i]); hg[i].resize(nums[i]);
                hip_ok(hipMemcpy(hw[i].data(), dw[i], nums[i] * 4, hipMemcpyDeviceToHost), "rw");
                for (int j = 0; j < nums[i]; ++j) {
                    float d = hw[i][j] - target[i][j];
                    ls += 0.5 * (double)d * d;
                    hg[i][j] = d;
                }
                hip_ok(hipMemcpy(dg[i], hg[i].data(), nums[i] * 4, hipMemcpyHostToDevice), "cg");
            }
            if (step == 10 || step == 50 || step == 120) log_at.push_back((float)(ls / 5.0));
            if (step < 120) { opt.step(); opt.synchronize(); }
        }
        std::printf("  lr=%-6g : loss@10=%-10.6f loss@50=%-10.6f loss@120=%-10.6f (init %.4f)\n",
                    lr, log_at[0], log_at[1], log_at[2], l0);
        for (int i = 0; i < 5; ++i) { hip_ok(hipFree(dw[i]), "fw"); hip_ok(hipFree(dg[i]), "fg"); }
    }

    // 3) Realistic 2D-shaped ~64M param benchmark across paths
    std::printf("\n[THROUGHPUT] realistic 2D shapes, ~64M params\n");
    struct PDef { int r, c, gid; };
    std::vector<PDef> defs = {
        {24000, 1024, 0},                    // 24.576M embedding (k=4096)
        {768, 4096, 1}, {768, 4096, 1},      // 6.29M
        {768, 4096, 2}, {768, 4096, 2},      // 6.29M
        {4096, 768, 2}, {4096, 768, 2}, {4096, 768, 2}, {4096, 768, 2}, // 12.58M propagation
        {768, 768, 2}, {768, 768, 2}, {768, 768, 2}, {768, 768, 2},     // 2.36M
        {1024, 768, 3}, {1024, 768, 3},      // 1.57M
        {64, 2048, 4}                        // 131K packed norm/bias/gates (k_override=1024)
    };
    long long total_p = 0;
    for (auto& d : defs) total_p += (long long)d.r * d.c;

    for (int workers : {4096, 8192}) {
        for (auto path : {BlapoStepPath::LargeINE, BlapoStepPath::SmallINE, BlapoStepPath::SmallINELowLds}) {
            std::vector<float*> dw(defs.size()), dg(defs.size());
            std::vector<BlapoParamSpec> specs;
            for (size_t i = 0; i < defs.size(); ++i) {
                int n = defs[i].r * defs[i].c;
                hip_ok(hipMalloc(&dw[i], n * 4), "bmw"); hip_ok(hipMalloc(&dg[i], n * 4), "bmg");
                hip_ok(hipMemset(dw[i], 0x3c, n * 4), "mw"); hip_ok(hipMemset(dg[i], 0x2f, n * 4), "mg");
                int kov_i = (defs[i].gid == 4) ? 1024 : 0;
                specs.push_back({"w" + std::to_string(i), defs[i].gid, dw[i], dg[i], n, defs[i].r, defs[i].c, kov_i, true});
            }
            BlapoOptimizer opt; opt.load_dll(dll, workers);
            opt.build(groups, specs, path, 0);
            opt.set_lr(0.05f);
            for (int i = 0; i < 30; ++i) opt.step();
            opt.synchronize();
            hipEvent_t t0, t1; (void)hipEventCreate(&t0); (void)hipEventCreate(&t1);
            int iters = 300;
            (void)hipEventRecord(t0, 0);
            for (int i = 0; i < iters; ++i) opt.step();
            (void)hipEventRecord(t1, 0);
            hip_ok(hipEventSynchronize(t1), "evs");
            float ms = 0; (void)hipEventElapsedTime(&ms, t0, t1);
            double ms_per = ms / iters;
            double gb = (double)total_p * 32.0 / 1e9;
            const char* pname = path == BlapoStepPath::LargeINE ? "LargeINE" : (path == BlapoStepPath::SmallINE ? "SmallINE" : "SmallINELowLds");
            std::printf("  workers=%-5d path=%-15s blocks=%-6d W=%-5d : %.3f ms/step (%.0f steps/s), ~%.0f GB/s eff BW\n",
                        workers, pname, opt.total_blocks(), opt.grid_w(), ms_per, 1e3 / ms_per, gb / (ms_per / 1e3));
            (void)hipEventDestroy(t0); (void)hipEventDestroy(t1);
            for (size_t i = 0; i < defs.size(); ++i) { (void)hipFree(dw[i]); (void)hipFree(dg[i]); }
        }
    }
    std::printf("ALL_BLAPO_TESTS_DONE\n");
    return 0;
}

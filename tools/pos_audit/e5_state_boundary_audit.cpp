// E5-3: Exact state-boundary / selective exact BPTT audit (single configuration per process).
// SXPL_BANK_BPTT / SXPL_BANK_G2 are first-call cached, so each configuration runs in its own process.
// Usage: e5_state_boundary_audit.exe seg=<1|2|4> bank=<0|1> out=<prefix>
// Writes <prefix>.bin (raw concatenation of all FP32 parameter gradients in pool order)
// and <prefix>.json (per-group grad L2, key state-chain grad L2, peak arenas, timing).
#include "tools/common/sxpl_tool_common.hpp"
#include "propagation/sxpl4d_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

using namespace sxpl;

static int seg_arg = 1, bank_arg = 0, iters_arg = 1;
static std::string out_prefix = "K:/SXPL4D/scratch_lt/e5_state_boundary/run";

static int group_of(const ParamTensor* p) {
    const std::string& n = p->name, m = p->module;
    if (m == "embed" || n == "w_emb") return 0;
    if (n.rfind("rat_", 0) == 0) return 1;
    if (n.find("age") != std::string::npos) return 2;
    if (m == "age_ast") return 3;
    if (m == "manifold_base" || m == "fcpe" || m == "oasp" || m == "sxpl") return 4;
    if (m == "slp") return 5;
    return 6;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string s(argv[i]), k, v;
        auto eq = s.find('=');
        if (eq == std::string::npos) continue;
        k = s.substr(0, eq); v = s.substr(eq + 1);
        if (k == "seg") seg_arg = std::atoi(v.c_str());
        else if (k == "bank") bank_arg = std::atoi(v.c_str());
        else if (k == "iters") iters_arg = std::max(1, std::atoi(v.c_str()));
        else if (k == "out") out_prefix = v;
    }
    std::string env_bank = "SXPL_BANK_BPTT=" + std::to_string(bank_arg);
    _putenv_s("SXPL_BANK_BPTT", std::to_string(bank_arg).c_str());
    _putenv_s("SXPL_BANK_G2", "0"); // B4 configuration: G2 delta gate recomputed on bank tape

    int ndev = 0; hipGetDeviceCount(&ndev);
    int dev = 0; size_t best = 0;
    const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
    if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
    else {
        for (int d = 0; d < ndev; ++d) {
            hipDeviceProp_t p{}; hipGetDeviceProperties(&p, d);
            if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; }
        }
    }
    hipSetDevice(dev);
    size_t free0 = 0, tot0 = 0; hipMemGetInfo(&free0, &tot0);

    std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
    ModelConfig cfg;
    SXPLModel m;
    m.init(b.get(), cfg, 20261214, true);
    m.configure_arenas(1ULL << 30, 512ULL << 20, 4ULL << 30, 1ULL << 30);
    m.pool.zero_grads(b.get());
    load_sxw("K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw", b.get(), m.pool);
    m.pool.refresh_bf16_shadows(b.get());

    const int B = 8, n_chunks = 4, S = cfg.chunk_size, L = n_chunks * B * S;
    NativeDataLoader loader;
    loader.load_schedule("K:/SXPL4D/data/schedule_train.tsv", L, 1.0, 20261214);
    size_t ei = loader.pick_bucket();
    const auto& pb = *loader.entries[ei].pb;
    int64_t max_start = pb.n_tokens - (int64_t)L - 1;
    std::vector<int32_t> t(L), l(L), rec(L, -1), ast(L, -1);
    for (int br = 0; br < B; ++br) {
        int64_t st0 = (int64_t)(loader.rng() % (uint64_t)max_start);
        for (int cc = 0; cc < n_chunks; ++cc)
            for (int s = 0; s < S; ++s) {
                int64_t pos = (int64_t)cc * S + s;
                size_t dst = ((size_t)cc * B + br) * S + s;
                t[dst] = pb.tok[st0 + pos]; l[dst] = pb.tok[st0 + pos + 1];
            }
    }
    void* dt = b->malloc_raw((size_t)L * 4), *dl = b->malloc_raw((size_t)L * 4);
    void* dr = b->malloc_raw((size_t)L * 4), *da = b->malloc_raw((size_t)L * 4);
    b->copy_h2d(dt, t.data(), (size_t)L * 4); b->copy_h2d(dl, l.data(), (size_t)L * 4);
    b->copy_h2d(dr, rec.data(), (size_t)L * 4); b->copy_h2d(da, ast.data(), (size_t)L * 4);
    StepInputs in; in.B = B; in.n_chunks = n_chunks;
    in.tokens_i32 = Tensor(dt, DType::I32, {n_chunks, B, S}, false);
    in.targets_lm_i32 = Tensor(dl, DType::I32, {n_chunks, B, S}, false);
    in.targets_rec_i32 = Tensor(dr, DType::I32, {n_chunks, B, S}, false);
    in.targets_ast_i32 = Tensor(da, DType::I32, {n_chunks, B, S}, false);
    LossWeights lw; lw.lm = 1.0f; lw.stable = 0.1f; lw.route = 0.02f;

    std::vector<double> times, fwds, bwds;
    StepOutput so;
    for (int it = 0; it <= iters_arg; ++it) {
        m.pool.zero_grads(b.get());
        auto t0 = std::chrono::steady_clock::now();
        so = m.train_step(in, lw, seg_arg);
        b->synchronize();
        auto t1 = std::chrono::steady_clock::now();
        if (it > 0) {
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            fwds.push_back(so.forward_ms); bwds.push_back(so.backward_ms);
        }
    }
    size_t free1 = 0, tot1 = 0; hipMemGetInfo(&free1, &tot1);
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    double step_ms = med(times), fwd_ms = med(fwds), bwd_ms = med(bwds);
    double vram_gb = (double)(free0 - free1) / 1073741824.0;

    const char* keys[] = {"v_split", "a_decay_slow", "a_decay_fast", "w_delta", "b_delta",
                          "w_age1", "w_age2", "w_es", "w_xq", "w_ef1", "w_slp_q", "w_emb"};
    std::ofstream jf(out_prefix + ".json");
    jf << "{\n  \"seg\": " << seg_arg << ", \"bank\": " << bank_arg << ", \"iters\": " << iters_arg
       << ", \"step_ms\": " << step_ms << ", \"fwd_ms\": " << fwd_ms << ", \"bwd_ms\": " << bwd_ms
       << ", \"vram_gb\": " << vram_gb
       << ", \"peak_outer_act\": " << so.peak_outer_act << ", \"peak_outer_grad\": " << so.peak_outer_grad
       << ", \"peak_inner_act\": " << so.peak_inner_act << ", \"peak_inner_grad\": " << so.peak_inner_grad
       << ", \"n_params\": " << m.pool.params().size() << ",\n  \"groups\": {";
    double gsq[7] = {};
    std::ofstream bf(out_prefix + ".bin", std::ios::binary);
    for (auto* p : m.pool.params()) {
        std::vector<float> g((size_t)p->numel);
        b->copy_d2h(g.data(), p->dw_f32, (size_t)p->numel * 4);
        bf.write(reinterpret_cast<const char*>(g.data()), (std::streamsize)g.size() * 4);
        int gr = group_of(p);
        for (float v : g) gsq[gr] += (double)v * (double)v;
    }
    for (int g = 0; g < 7; ++g) { if (g) jf << ","; jf << "\"" << g << "\":" << std::sqrt(gsq[g]); }
    jf << "},\n  \"keys\": {";
    bool first = true;
    for (auto* p : m.pool.params()) {
        for (auto* k : keys) if (p->name == k) {
            std::vector<float> g((size_t)p->numel);
            b->copy_d2h(g.data(), p->dw_f32, (size_t)p->numel * 4);
            double s = 0; for (float v : g) s += (double)v * (double)v;
            if (!first) jf << ","; first = false;
            jf << "\"" << k << "\":" << std::sqrt(s);
        }
    }
    jf << "}\n}\n";
    jf.close(); bf.close();
    printf("[e5-3] seg=%d bank=%d iters=%d step=%.1fms (fwd=%.1f bwd=%.1f) vram=%.2fGB peak_outer=%zu/%zuMB peak_inner=%zu/%zuMB -> %s\n",
           seg_arg, bank_arg, iters_arg, step_ms, fwd_ms, bwd_ms, vram_gb,
           so.peak_outer_act >> 20, so.peak_outer_grad >> 20, so.peak_inner_act >> 20, so.peak_inner_grad >> 20,
           out_prefix.c_str());
    b->free_raw(dt); b->free_raw(dl); b->free_raw(dr); b->free_raw(da);
    m.release();
    return 0;
}

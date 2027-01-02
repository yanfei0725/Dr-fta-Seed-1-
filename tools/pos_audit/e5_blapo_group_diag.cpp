// E5-2: Real-model BLAPO parameter-group diagnostics.
// Loads ckpt_step17500.sxw (read-only), runs 2 short training steps on deterministic
// token sequences, and measures per-group gradient norm, actual parameter update norm,
// relative update ratio, BF16 shadow quantization swallowing, and BLAPO gid mapping.
#include "tools/common/sxpl_tool_common.hpp"
#include "propagation/sxpl4d_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace sxpl;

static int group_of(const ParamTensor* p) {
    const std::string& n = p->name, m = p->module;
    if (m == "embed" || n == "w_emb") return 0;                       // Embedding
    if (n.rfind("rat_", 0) == 0) return 1;                             // Rational SXPL (all rational trunks)
    if (n.find("age") != std::string::npos) return 2;                  // AGE
    if (m == "age_ast") return 3;                                      // AST
    if (m == "manifold_base" || m == "fcpe" || m == "oasp" || m == "sxpl") return 4; // State/Anchor
    if (m == "slp") return 5;                                          // SLP/Output
    return 6;                                                          // Other auxiliary (event_enc, etc.)
}
static const char* gname(int g) {
    static const char* names[] = {"Embedding", "Rational_SXPL", "AGE", "AST", "State_Anchor", "SLP_Output", "Other_Aux"};
    return names[g];
}
static uint16_t f2b(float f) {
    uint32_t u; std::memcpy(&u, &f, 4); uint32_t l = (u >> 16) & 1u; u += 0x7FFFu + l;
    return (uint16_t)(u >> 16);
}
static float bf16_half_ulp(float x) {
    uint16_t b = f2b(x);
    float lo = bf16_to_float_u16(b), hi = bf16_to_float_u16((uint16_t)(b + 1u));
    return 0.5f * std::fabs(hi - lo);
}

int main(int argc, char** argv) {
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
    std::string ckpt = argc > 1 ? argv[1] : "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw";
    std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
    ModelConfig cfg;
    SXPLModel m;
    m.init(b.get(), cfg, 20261214, true);
    m.configure_arenas(1ULL << 30, 512ULL << 20, 4ULL << 30, 1ULL << 30);
    m.pool.zero_grads(b.get());
    load_sxw(ckpt, b.get(), m.pool);
    m.pool.refresh_bf16_shadows(b.get());
    printf("[e5-2g] ckpt=%s params=%lld\n", ckpt.c_str(), (long long)m.pool.total_params());

    g_blapo_state_pool = &m.pool;
    BlapoOptimizer opt;
    build_blapo_for_pool(opt, m.pool, 0);
    std::vector<float> lrs(opt.group_count(), 0.003f);
    for (int g = 0; g < opt.group_count(); ++g) if (g == 5) lrs[g] = 0.01f;
    opt.set_lr(lrs);

    // Real training tokens from schedule_train.tsv (deterministic seed), avoiding synthetic OOD inputs.
    const int B = 8, n_chunks = 2, S = cfg.chunk_size, L = n_chunks * B * S;
    NativeDataLoader loader;
    loader.load_schedule("K:/SXPL4D/data/schedule_train.tsv", L, 1.0, 20261214);
    size_t ei = loader.pick_bucket();
    const auto& pb = *loader.entries[ei].pb;
    int64_t max_start = pb.n_tokens - (int64_t)L - 1;
    printf("[e5-2g] bucket=%zu n_tokens=%lld max_start=%lld\n", ei, (long long)pb.n_tokens, (long long)max_start);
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
    if (getenv("E5_LM0")) lw.lm = 0.0f;

    struct GStat { int64_t numel = 0; double gsq = 0, wsq = 0, dwsq = 0, half_ulp_sum = 0; int64_t gzero = 0, swallowed = 0; int nparam = 0; };
    GStat gs[7];
    { auto eo = m.eval_loss(in, lw); printf("[e5-2g] eval_loss lm=%.6f top1=%.4f\n", eo.loss_lm, eo.top1_acc); }
    for (int st = 0; st < 2; ++st) {
        m.pool.zero_grads(b.get());
        StepOutput so = m.train_step(in, lw, 1);
        printf("[e5-2g] step=%d lm=%.6f tot=%.6f stable=%.4f route=%.4f min_den=%.4f count_lm=%lld top1=%.4f\n",
               st, so.loss_lm, so.loss_total, so.loss_stable, so.loss_route, so.min_den_rational, (long long)so.count_lm, so.top1_acc);
        std::vector<std::vector<float>> w0(m.pool.params().size()), gr(m.pool.params().size());
        for (size_t i = 0; i < m.pool.params().size(); ++i) {
            auto* p = m.pool.params()[i];
            w0[i].resize((size_t)p->numel); gr[i].resize((size_t)p->numel);
            b->copy_d2h(w0[i].data(), p->w_f32, (size_t)p->numel * 4);
            b->copy_d2h(gr[i].data(), p->dw_f32, (size_t)p->numel * 4);
        }
        opt.step(); b->synchronize(); m.pool.refresh_bf16_shadows(b.get());
        for (size_t i = 0; i < m.pool.params().size(); ++i) {
            auto* p = m.pool.params()[i];
            std::vector<float> w1((size_t)p->numel);
            b->copy_d2h(w1.data(), p->w_f32, (size_t)p->numel * 4);
            int g = group_of(p); auto& s = gs[g];
            s.nparam++; s.numel += p->numel;
            for (int64_t j = 0; j < p->numel; ++j) {
                double gv = gr[i][(size_t)j], dw = (double)w1[(size_t)j] - w0[i][(size_t)j];
                double hu = bf16_half_ulp(w0[i][(size_t)j]);
                s.gsq += gv * gv; if (gv == 0.0) s.gzero++;
                s.wsq += (double)w0[i][(size_t)j] * w0[i][(size_t)j];
                s.dwsq += dw * dw; s.half_ulp_sum += hu;
                if (std::fabs(dw) < hu) s.swallowed++;
            }
        }
    }
    printf("\n%-16s %7s %7s %12s %10s %12s %12s %12s %10s %s\n",
           "group", "params", "numel", "grad_L2", "zero_g%", "dw_L2", "dw/|w|", "half_ulp", "swallow%", "BLAPO_gids");
    for (int g = 0; g < 7; ++g) {
        auto& s = gs[g]; if (!s.numel) continue;
        std::vector<int> gids;
        for (auto* p : m.pool.params()) if (group_of(p) == g) gids.push_back(p->gid);
        std::sort(gids.begin(), gids.end()); gids.erase(std::unique(gids.begin(), gids.end()), gids.end());
        char gbuf[64] = ""; for (size_t i = 0; i < gids.size() && i < 8; ++i) { if (i) strcat(gbuf, ","); sprintf(gbuf + strlen(gbuf), "%d", gids[i]); }
        if (gids.size() > 8) strcat(gbuf, "...");
        printf("%-16s %7d %7lld %12.4e %9.2f%% %12.4e %12.4e %12.4e %9.3f%% %s\n",
               gname(g), s.nparam, (long long)s.numel, std::sqrt(s.gsq / 2), 100.0 * s.gzero / (2.0 * s.numel),
               std::sqrt(s.dwsq / 2), std::sqrt(s.dwsq / std::max(1e-18, s.wsq)),
               s.half_ulp_sum / (2.0 * s.numel), 100.0 * s.swallowed / (2.0 * s.numel), gbuf);
    }
    b->free_raw(dt); b->free_raw(dl); b->free_raw(dr); b->free_raw(da);
    m.release();
    return 0;
}

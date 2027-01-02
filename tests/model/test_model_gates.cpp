#include "propagation/sxpl4d_model.hpp"
#include "optim/blapo.hpp"
#include "core/sxw.hpp"
#include "hip/hip_backend.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <map>

using namespace sxpl;

#include <functional>
static void prof_one(Backend* b, const char* name, const std::function<void()>& fn) {
    fn(); b->synchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) fn();
    b->synchronize();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    printf("  [OP-PROF] %-26s %8.3f ms\n", name, ms);
}
static void profile_primitives(Backend* b) {
    printf("=== Primitive Micro-Benchmarks (20 reps, synchronized) ===\n");
    int M = 512, B = 4, A = 128, N = 512, K = 36, S = 32;
    int Ds = 768, C_ev = 640;
    Arena scratch; scratch.init(3ULL << 30, b->type() == DeviceType::CPU, b->hip_device_id());
    Tensor x = scratch.alloc_shape({M, Ds}, DType::BF16); b->fill(x, 0.3f);
    Tensor w768 = scratch.alloc_shape({Ds, Ds}, DType::BF16); b->fill(w768, 0.02f);
    Tensor w2048 = scratch.alloc_shape({2048, Ds}, DType::BF16); b->fill(w2048, 0.02f);
    Tensor y768 = scratch.alloc_shape({M, Ds}, DType::BF16);
    Tensor y2048 = scratch.alloc_shape({M, 2048}, DType::BF16);
    Tensor dw768 = scratch.alloc_shape({Ds, Ds}, DType::F32);
    Tensor dw2048 = scratch.alloc_shape({2048, Ds}, DType::F32);
    Tensor ag24 = scratch.alloc_shape({24, 5}, DType::F32); b->fill(ag24, 0.1f);
    Tensor bg24 = scratch.alloc_shape({24, 5}, DType::F32); b->fill(bg24, 0.02f);
    Tensor g768 = scratch.alloc_shape({Ds}, DType::F32); b->fill(g768, 1.0f);
    Tensor y_rat = scratch.alloc_shape({M, Ds}, DType::BF16), dy_rat = scratch.alloc_shape({M, Ds}, DType::BF16);
    Tensor da24 = scratch.alloc_shape({24, 5}, DType::F32), db24 = scratch.alloc_shape({24, 5}, DType::F32);
    Tensor dgm = scratch.alloc_shape({Ds}, DType::F32), dsh = scratch.alloc_shape({Ds}, DType::F32);

    prof_one(b, "linear_fwd_768", [&]{ b->linear_fwd(x, w768, y768); });
    prof_one(b, "linear_dgrad_768", [&]{ b->linear_dgrad(y768, w768, x); });
    prof_one(b, "linear_wgrad_accum_768", [&]{ b->linear_wgrad_accum(y768, x, dw768); });
    prof_one(b, "linear_wgrad_fast_768", [&]{ b->linear_wgrad_accum_fast(y768, x, dw768); });
    prof_one(b, "linear_wgrad_fast_sx_up_2048", [&]{ b->linear_wgrad_accum_fast(y2048, x, dw2048); });
    prof_one(b, "linear_fwd_sx_up_2048", [&]{ b->linear_fwd(x, w2048, y2048); });
    prof_one(b, "linear_wgrad_sx_up_2048", [&]{ b->linear_wgrad_accum(y2048, x, dw2048); });
    {
        Tensor rA_in = scratch.alloc_shape({512, 2048}, DType::BF16); b->fill(rA_in, 0.2f);
        Tensor w_mid = scratch.alloc_shape({2048, 2048}, DType::BF16); b->fill(w_mid, 0.01f);
        Tensor dy_mid = scratch.alloc_shape({512, 2048}, DType::BF16); b->fill(dy_mid, 0.01f);
        Tensor dx_mid = scratch.alloc_shape({512, 2048}, DType::BF16);
        Tensor dw_mid_f32 = scratch.alloc_shape({2048, 2048}, DType::F32);
        Tensor dx_768 = scratch.alloc_shape({512, 768}, DType::BF16);
        Tensor dw_dn_f32 = scratch.alloc_shape({768, 2048}, DType::F32);
        Tensor w_dn = scratch.alloc_shape({768, 2048}, DType::BF16); b->fill(w_dn, 0.01f);
        Tensor dy_dn = scratch.alloc_shape({512, 768}, DType::BF16); b->fill(dy_dn, 0.01f);
        prof_one(b, "lin_dgrad_mid_2048x2048", [&]{ b->linear_dgrad(dy_mid, w_mid, dx_mid); });
        prof_one(b, "lin_wgrad_mid_2048x2048", [&]{ b->linear_wgrad_accum(dy_mid, rA_in, dw_mid_f32); });
        prof_one(b, "lin_dgrad_dn_512x768x2048", [&]{ b->linear_dgrad(dy_dn, w_dn, dx_768); });
        prof_one(b, "lin_wgrad_dn_768x2048", [&]{ b->linear_wgrad_accum(dy_dn, rA_in, dw_dn_f32); });
        b->synchronize();
    }
    prof_one(b, "rational_fwd_768_G24", [&]{ b->rational_fwd(x, ag24, bg24, g768, dsh, y_rat, 0.05f); });
    b->rational_fwd(x, ag24, bg24, g768, dsh, y_rat, 0.05f);
    prof_one(b, "rational_bwd_768_G24", [&]{ b->rational_bwd(y_rat, x, ag24, bg24, g768, dsh, dy_rat, da24, db24, dgm, dsh, 0.05f); });
    b->synchronize();

    Tensor nbr = scratch.alloc_shape({B, A, K}, DType::I32);
    std::vector<int32_t> nh(B*A*K); for (size_t i=0;i<nh.size();++i) nh[i] = (int32_t)(i % N);
    b->copy_h2d(nbr.ptr, nh.data(), nh.size()*4);
    Tensor act_i = scratch.alloc_shape({B, A}, DType::I32);
    std::vector<int32_t> ah(B*A); for (int bb=0;bb<B;++bb) for(int a=0;a<A;++a) ah[bb*A+a]=a;
    b->copy_h2d(act_i.ptr, ah.data(), ah.size()*4);
    Tensor rev_off = scratch.alloc_shape({B*(N+1)}, DType::I32);
    Tensor rev_e = scratch.alloc_shape({B*A*K}, DType::I32);
    b->ast_build_reverse_csr(nbr, N, rev_off, rev_e);
    Tensor pos = scratch.alloc_shape({B, N, 3}, DType::BF16); b->fill(pos, 0.5f);
    Tensor zt = scratch.alloc_shape({B, N, 4}, DType::BF16); b->fill(zt, 0.1f);
    Tensor es = scratch.alloc_shape({B, N, 32}, DType::BF16); b->fill(es, 0.1f);
    Tensor xq = scratch.alloc_shape({B, N, 64}, DType::BF16); b->fill(xq, 0.1f);
    Tensor cand_s = scratch.alloc_shape({N, 64}, DType::I32);
    Tensor cand_x = scratch.alloc_shape({N, 48}, DType::I32);
    std::vector<int32_t> cs_h(N*64), cx_h(N*48);
    for (int i=0;i<N;++i) { for(int j=0;j<64;++j) cs_h[i*64+j]=(i+1+j*7)%N; for(int j=0;j<48;++j) cx_h[i*48+j]=(i+3+j*13)%N; }
    b->copy_h2d(cand_s.ptr, cs_h.data(), cs_h.size()*4);
    b->copy_h2d(cand_x.ptr, cx_h.data(), cx_h.size()*4);

    Tensor sc_bn = scratch.alloc_shape({B, N}, DType::BF16); b->fill(sc_bn, 0.3f);
    prof_one(b, "age_select_active", [&]{ b->age_select_active(sc_bn, A, act_i); });
    prof_one(b, "ast_select_neighbors", [&]{ b->ast_select_neighbors(pos, es, xq, act_i, cand_s, cand_x, 8, 4, 24, nbr); });
    Tensor ef = scratch.alloc_shape({B*A*K, 16}, DType::BF16);
    prof_one(b, "ast_edge_feat", [&]{ b->ast_edge_feat(nbr, act_i, pos, zt, es, xq, 8, 4, ef); });
    Tensor dp32 = scratch.alloc_shape({B*N, 3}, DType::F32), dz32 = scratch.alloc_shape({B*N, 4}, DType::F32);
    Tensor des32 = scratch.alloc_shape({B*N, 32}, DType::F32), dxq32 = scratch.alloc_shape({B*N, 64}, DType::F32);
    prof_one(b, "ast_edge_feat_bwd", [&]{ b->ast_edge_feat_bwd(ef, nbr, act_i, pos, zt, es, xq, rev_off, rev_e, N, 8, 4, dp32, dz32, des32, dxq32); });

    Tensor we = scratch.alloc_shape({B*A, K}, DType::BF16); b->fill(we, 0.02f);
    Tensor wr = scratch.alloc_shape({B*A*K, 7}, DType::BF16); b->fill(wr, 0.1f);
    Tensor dr = scratch.alloc_shape({7, Ds}, DType::BF16); b->fill(dr, 0.02f);
    Tensor agg = scratch.alloc_shape({B*A, 3*Ds}, DType::BF16);
    Tensor h_all_3d = scratch.alloc_shape({B, N, Ds}, DType::BF16); b->fill(h_all_3d, 0.2f);
    prof_one(b, "ast_agg_fwd", [&]{ b->ast_agg_fwd(h_all_3d, nbr, we, wr, dr, agg, 8, 4); });
    Tensor dh32 = scratch.alloc_shape({B*N, Ds}, DType::F32);
    Tensor dwe = scratch.alloc_shape({B*A, K}, DType::BF16), dwr = scratch.alloc_shape({B*A*K, 7}, DType::BF16);
    Tensor ddr32 = scratch.alloc_shape({7, Ds}, DType::F32);
    prof_one(b, "ast_agg_bwd", [&]{ b->ast_agg_bwd(agg, h_all_3d, nbr, we, wr, dr, rev_off, rev_e, N, 8, 4, dh32, dwe, dwr, ddr32); });

    int Vm = 24000, Mv = B * S * 4;
    Tensor lg = scratch.alloc_shape({Mv, Vm}, DType::BF16); b->fill(lg, 0.01f);
    Tensor tg = scratch.alloc_shape({Mv}, DType::I32);
    std::vector<int32_t> tgh(Mv, 100); b->copy_h2d(tg.ptr, tgh.data(), tgh.size()*4);
    Tensor pr = scratch.alloc_shape({Mv}, DType::I32);
    Tensor ls = scratch.alloc_shape({1}, DType::F32);
    Tensor dl = scratch.alloc_shape({Mv, Vm}, DType::BF16);
    prof_one(b, "ce_fwd_dlogits_24000", [&]{ b->ce_loss_and_dlogits(lg, tg, pr, ls, dl, 1.0f/128); });
    Tensor wemb = scratch.alloc_shape({Vm, Ds + 256}, DType::BF16); b->fill(wemb, 0.01f);
    Tensor qlm = scratch.alloc_shape({Mv, Ds + 256}, DType::BF16); b->fill(qlm, 0.1f);
    Tensor wemb_dw = scratch.alloc_shape({Vm, Ds + 256}, DType::F32);
    prof_one(b, "lm_linear_fwd_24000", [&]{ b->linear_fwd(qlm, wemb, lg.view({Mv, Vm})); });
    prof_one(b, "lm_linear_wgrad_24000", [&]{ b->linear_wgrad_accum(dl, qlm, wemb_dw); });

    Tensor dw_x = scratch.alloc_shape({B, S, C_ev}, DType::BF16); b->fill(dw_x, 0.2f);
    Tensor kw = scratch.alloc_shape({C_ev, 4}, DType::BF16); b->fill(kw, 0.2f);
    Tensor kb = scratch.alloc_shape({C_ev}, DType::F32); b->fill(kb, 0.0f);
    Tensor dw_out = scratch.alloc_shape({B, S, C_ev}, DType::BF16);
    Tensor dx_dw = scratch.alloc_shape({B, S, C_ev}, DType::BF16);
    Tensor dkw = scratch.alloc_shape({C_ev, 4}, DType::F32), dbk = scratch.alloc_shape({C_ev}, DType::F32);
    prof_one(b, "dwconv_causal_fwd", [&]{ b->dwconv_causal_fwd(dw_x, kw, kb, dw_out, 1); });
    prof_one(b, "dwconv_causal_bwd", [&]{ b->dwconv_causal_bwd(dw_out, dw_x, kw, dx_dw, dkw, dbk, 1); });
    Tensor lam = scratch.alloc_shape({B, S, 256}, DType::BF16); b->fill(lam, 0.3f);
    Tensor u_scan = scratch.alloc_shape({B, S, 256}, DType::BF16); b->fill(u_scan, 0.2f);
    Tensor m_scan = scratch.alloc_shape({B, S, 256}, DType::BF16);
    prof_one(b, "causal_scan_fwd", [&]{ b->causal_scan_fwd(lam, u_scan, m_scan); });
    Tensor dl_scan = scratch.alloc_shape({B, S, 256}, DType::BF16);
    Tensor dlam = scratch.alloc_shape({B, S, 256}, DType::BF16), du_scan = scratch.alloc_shape({B, S, 256}, DType::BF16);
    prof_one(b, "causal_scan_bwd", [&]{ b->causal_scan_bwd(dl_scan, lam, u_scan, m_scan, dlam, du_scan); });
    scratch.release();
}

struct SyntheticBatch {
    StepInputs in;
    std::vector<std::vector<int32_t>> host_tok; // [n_chunks][B*S]
};

static SyntheticBatch make_synth_batch(Backend* b, int B, int n_chunks, int S, int V, uint64_t seed, bool with_cons = true) {
    SyntheticBatch sb{};
    StepInputs& in = sb.in;
    in.B = B; in.n_chunks = n_chunks; in.has_cons_pairs = with_cons && (B % 2 == 0);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int32_t> u_tok(16, V - 1);
    std::uniform_int_distribution<int32_t> u_rel(-2, 6); // sparse valid relation labels (0..6), rest ignored (-1)
    std::uniform_int_distribution<int> u_mask(0, 99);
    size_t tot = (size_t)n_chunks * B * S;
    std::vector<int32_t> tok(tot), tlm(tot), tast(tot, -1), trec(tot, -1);
    for (size_t i = 0; i < tot; ++i) {
        tok[i] = u_tok(rng);
        // LM target = next token with clean local structure (predictable chain signal)
        tlm[i] = (int32_t)((tok[i] * 7 + 13) % (V - 16)) + 16;
        tast[i] = (u_rel(rng) >= 0) ? (int32_t)(u_rel(rng) % 7) : -1;
        tast[i] = (rng() % 4 == 0) ? (int32_t)(tok[i] % 7) : -1;
        if (u_mask(rng) < 12) {
            tok[i] = 4; // <mask>
            trec[i] = tlm[i];
        }
    }
    // Allocate input/target tensors on device (freed by free_synth)
    void *p_tok = b->malloc_raw(tot * 4), *p_tlm = b->malloc_raw(tot * 4), *p_tast = b->malloc_raw(tot * 4), *p_trec = b->malloc_raw(tot * 4);
    b->copy_h2d(p_tok, tok.data(), tot * 4);
    b->copy_h2d(p_tlm, tlm.data(), tot * 4);
    b->copy_h2d(p_tast, tast.data(), tot * 4);
    b->copy_h2d(p_trec, trec.data(), tot * 4);
    in.tokens_i32 = Tensor(p_tok, DType::I32, {(int64_t)n_chunks, B, S}, false);
    in.targets_lm_i32 = Tensor(p_tlm, DType::I32, {(int64_t)n_chunks, B, S}, false);
    in.targets_ast_i32 = Tensor(p_tast, DType::I32, {(int64_t)n_chunks, B, S}, false);
    in.targets_rec_i32 = Tensor(p_trec, DType::I32, {(int64_t)n_chunks, B, S}, false);
    sb.host_tok.resize(n_chunks);
    for (int c = 0; c < n_chunks; ++c) sb.host_tok[c].assign(tok.begin() + (size_t)c * B * S, tok.begin() + (size_t)(c + 1) * B * S);
    return sb;
}

static void free_synth(Backend* b, SyntheticBatch& sb) {
    for (Tensor* t : {&sb.in.tokens_i32, &sb.in.targets_lm_i32, &sb.in.targets_ast_i32, &sb.in.targets_rec_i32}) {
        if (t->ptr) { b->free_raw(t->ptr); t->ptr = nullptr; }
    }
}

static void build_blapo_for_pool(BlapoOptimizer& opt, TensorPool& pool) {
    using namespace sxpl;
    std::vector<BlapoGroupConfig> groups = {
        BlapoGroupConfig::embedding(), BlapoGroupConfig::propagation(),
        BlapoGroupConfig::matrix(), BlapoGroupConfig::readout(), BlapoGroupConfig::norm_packed(),
        BlapoGroupConfig::ast_head()
    };
    std::vector<BlapoParamSpec> specs;
    for (auto* p : pool.params()) {
        bool is2d = (p->is_2d && p->shape.size() == 2 && p->shape[0] >= 32 && p->shape[1] >= 32);
        BlapoParamSpec s{};
        s.name = p->name.c_str();
        s.gid = p->gid;
        s.d_weight = p->w_f32;
        s.d_grad = p->dw_f32;
        s.numel = (int)p->numel;
        s.rows = is2d ? (int)p->shape[0] : 0;
        s.cols = is2d ? (int)p->shape[1] : 0;
        s.k_override = is2d ? 0 : 1024;
        s.requires_grad = 1;
        specs.push_back(s);
    }
    opt.load_dll(L"K:\\SXPL4D\\third_party\\snor_local\\blapo_ffi.dll", 8192);
    opt.build(groups, specs, BlapoStepPath::Auto, 0);
}

int main_impl(int argc, char** argv) {
    (void)argc; (void)argv;
    printf("=== SXPL-4D Model Smoke & Forward/Backward Gate Test ===\n");
    HipBackend hb;
    hipSetDevice(hb.hip_device_id());
    size_t free_b = 0, total_b = 0;
    hipMemGetInfo(&free_b, &total_b);
    printf("HIP device=%d freeVRAM=%.2f GB totalVRAM=%.2f GB\n", hb.hip_device_id(), free_b / 1e9, total_b / 1e9);

    profile_primitives(&hb);

    ModelConfig cfg;
    cfg.validate_hard_spec();
    SXPLModel model;
    model.init(&hb, cfg, 20270101, true);
    printf("Total params = %lld (%.4f M), BF16 weights = %.2f MB\n",
           (long long)model.pool.total_params(), model.pool.total_params() / 1e6,
           model.pool.total_params() * 2.0 / 1e6);
    // Per module breakdown
    std::map<std::string, int64_t> mod_counts;
    for (auto* p : model.pool.params()) mod_counts[p->module] += p->numel;
    for (auto& kv : mod_counts) printf("  module %-16s %12lld\n", kv.first.c_str(), (long long)kv.second);

    model.configure_arenas(768ULL << 20, 1024ULL << 20, 3ULL << 30, 768ULL << 20);

    auto sb = make_synth_batch(&hb, 4, 4, cfg.chunk_size, cfg.vocab, 1234, true);
    BlapoOptimizer opt;
    build_blapo_for_pool(opt, model.pool);
    std::vector<float> lrs(6, 0.02f);
    opt.set_lr(lrs);
    model.pool.zero_grads(&hb);

    printf("Running step 1 (all 5 losses ON)...\n"); fflush(stdout);
    LossWeights lw = stage_joint();
    StepOutput out1 = model.train_step(sb.in, lw, 4, true, true);
    printf("Step 1: L_tot=%.5f LM=%.5f AST=%.5f cons=%.5f rec=%.5f stab=%.5f top1=%.4f min_den=%.4f unit_err=%.5f cross_std=%.5f grp_mean=%.2f grp_max=%d\n",
           out1.loss_total, out1.loss_lm, out1.loss_ast, out1.loss_cons, out1.loss_recover, out1.loss_stable,
           out1.top1_acc, out1.min_den_rational, out1.mean_unit_norm_err, out1.cross_node_std,
           out1.hard_group_mean_size, out1.hard_group_max_size);
    printf("  ms: fwd=%.1f bwd=%.1f; peaks (GB): o_act=%.3f o_grad=%.3f i_act=%.3f i_grad=%.3f; bmm count=%zu\n",
           out1.forward_ms, out1.backward_ms, out1.peak_outer_act / 1e9, out1.peak_outer_grad / 1e9,
           out1.peak_inner_act / 1e9, out1.peak_inner_grad / 1e9, model.last_bmm_log.size());

    // Check parameter gradients non-zero & finite for key modules
    const char* check_p[] = {"w_emb", "w_ev_in", "w_fc1", "w_sx_up", "w_slp_out", "d_rel", "rat_fc1_a", "pos_delta_unused", "w_pos_delta",
                             "w_age1", "b_age1", "w_age2", "b_age2", "w_es", "b_es", "w_xq", "b_xq"};
    for (const char* cn : check_p) {
        ParamTensor* pt = model.pool.find(cn);
        if (!pt) continue;
        auto g = hb.to_host_vec<float>(Tensor(pt->dw_f32, DType::F32, {pt->numel}));
        double l2 = 0, mx = 0; int nan_c = 0;
        for (float v : g) { if (!std::isfinite(v)) ++nan_c; double av = std::abs((double)v); l2 += v * v; if (av > mx) mx = av; }
        printf("  grad %-12s norm=%.4e max=%.4e nonfinite=%d\n", cn, std::sqrt(l2), mx, nan_c);
    }
    // AGE router credit-assignment coverage: hard Top-A path has no end-to-end gradient in Seed1-ORIG.
    // After E1 DAR, this must become non-zero and finite; keep the diagnostic explicit.
    {
        double age_l2 = 0; int age_nf = 0;
        for (const char* cn : {"w_age1", "b_age1", "w_age2", "b_age2"}) {
            ParamTensor* pt = model.pool.find(cn);
            if (!pt) continue;
            auto g = hb.to_host_vec<float>(Tensor(pt->dw_f32, DType::F32, {pt->numel}));
            for (float v : g) { if (!std::isfinite(v)) ++age_nf; age_l2 += (double)v * v; }
        }
        printf("  [GATE-AGE] AGE_ROUTE_GRAD=%s norm=%.4e nonfinite=%d\n",
               (age_l2 > 0 && age_nf == 0) ? "OK" : "MISSING", std::sqrt(age_l2), age_nf);
    }
    // E2 D-AST: AST topology scorer must receive task credit beyond continuous edge features.
    {
        double ast_l2 = 0; int ast_nf = 0;
        for (const char* cn : {"w_es", "b_es", "w_xq", "b_xq"}) {
            ParamTensor* pt = model.pool.find(cn);
            if (!pt) continue;
            auto g = hb.to_host_vec<float>(Tensor(pt->dw_f32, DType::F32, {pt->numel}));
            for (float v : g) { if (!std::isfinite(v)) ++ast_nf; ast_l2 += (double)v * v; }
        }
        printf("  [GATE-AST] AST_TOPO_GRAD=%s norm=%.4e nonfinite=%d\n",
               (ast_l2 > 0 && ast_nf == 0) ? "OK" : "MISSING", std::sqrt(ast_l2), ast_nf);
    }

    for (int step = 2; step <= 10; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        model.pool.zero_grads(&hb);
        StepOutput os = model.train_step(sb.in, lw, 4, false, false);
        hb.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        opt.step();
        hb.synchronize();
        auto t2 = std::chrono::steady_clock::now();
        model.pool.refresh_bf16_shadows(&hb);
        hb.synchronize();
        auto t3 = std::chrono::steady_clock::now();
        double fwd_bwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double blapo_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double shadow_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        printf("Step %d warm: fwd+bwd(no sync in loop)=%.2f ms (inner fwd=%.2f bwd=%.2f) | BLAPO=%.3f ms | shadow=%.2f ms | total=%.2f ms\n",
               step, fwd_bwd_ms, os.forward_ms, os.backward_ms, blapo_ms, shadow_ms, fwd_bwd_ms + blapo_ms + shadow_ms);
    }
    // Loss check after 8 updates on logging pass
    {
        model.pool.zero_grads(&hb);
        StepOutput ol = model.train_step(sb.in, lw, 4, true, false);
        printf("Post-update logging loss: L_tot=%.5f LM=%.5f AST=%.5f rec=%.5f top1=%.4f\n",
               ol.loss_total, ol.loss_lm, ol.loss_ast, ol.loss_recover, ol.top1_acc);
    }

    if (getenv("SXPL_TIMING")) {
        printf("=== Detailed bridge timing (4 steps) ===\n");
        for (int s = 0; s < 4; ++s) {
            model.pool.zero_grads(&hb);
            StepOutput tos = model.train_step(sb.in, stage_joint(), 4, false, false);
            hb.synchronize();
            printf("  [STEP total] fwd=%.2f bwd=%.2f\n", tos.forward_ms, tos.backward_ms);
        }
        return 0;
    }

    // Ablation timing matrix to isolate backward bottleneck
    {
        struct CfgT { const char* name; LossWeights lw; int seg; };
        CfgT cases[] = {
            {"LM_only_seg4", {1,0,0,0,0}, 4},
            {"LM+AST_seg4", {1,0.2f,0,0,0}, 4},
            {"LM+cons+stab_seg4", {1,0,0.1f,0,0.1f}, 4},
            {"LM+rec_seg4", {1,0,0,0.1f,0}, 4},
            {"LM_only_seg1", {1,0,0,0,0}, 1},
            {"Joint_seg1", {1,0.2f,0.1f,0.1f,0.1f}, 1},
            {"Joint_seg4", {1,0.2f,0.1f,0.1f,0.1f}, 4},
        };
        for (auto& cs : cases) {
            // warmup 1
            model.pool.zero_grads(&hb);
            model.train_step(sb.in, cs.lw, cs.seg, false, false);
            hb.synchronize();
            auto a0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) {
                model.pool.zero_grads(&hb);
                model.train_step(sb.in, cs.lw, cs.seg, false, false);
                hb.synchronize();
            }
            auto a1 = std::chrono::steady_clock::now();
            double tot = std::chrono::duration<double, std::milli>(a1 - a0).count() / 3.0;
            printf("BWD-PROF %-20s: %.2f ms/step (fwd+bwd)\n", cs.name, tot);
        }
        const char* check_p2[] = {"w_fc1", "d_rel", "w_pos_delta"};
        for (const char* cn : check_p2) {
            ParamTensor* pt = model.pool.find(cn);
            auto g = hb.to_host_vec<float>(Tensor(pt->dw_f32, DType::F32, {pt->numel}));
            double l2 = 0; for (float v : g) l2 += (double)v * v;
            printf("  post-near-id grad %-12s norm=%.4e\n", cn, std::sqrt(l2));
        }
    }

    // Save snapshot JSON
    model.save_manifold_snapshot_json(sb.in, "K:/SXPL4D/runs/manifold_snapshot_smoke.json");
    printf("Saved manifold snapshot JSON.\n");

    // .sxw save & reload into fresh CPU model? First test HIP->HIP exact param match
    save_sxw("K:/SXPL4D/runs/smoke_model.sxw", &hb, model.pool, model.cfg, 4);
    SXPLModel m2;
    m2.init(&hb, cfg, 999, false);
    m2.configure_arenas(64ULL << 20, 64ULL << 20, 64ULL << 20, 64ULL << 20);
    load_sxw("K:/SXPL4D/runs/smoke_model.sxw", &hb, m2.pool);
    double max_diff = 0;
    for (auto* p1 : model.pool.params()) {
        ParamTensor* q = m2.pool.find(p1->name);
        auto a = hb.to_host_vec<float>(Tensor(p1->w_f32, DType::F32, {p1->numel}));
        auto bb = hb.to_host_vec<float>(Tensor(q->w_f32, DType::F32, {q->numel}));
        for (size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, (double)std::abs(a[i] - bb[i]));
    }
    printf(".sxw roundtrip max param diff = %.3e\n", max_diff);

    free_synth(&hb, sb);
    model.release(); m2.release();
    printf("=== Smoke Done ===\n");
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return main_impl(argc, argv);
    } catch (const std::exception& e) {
        printf("FATAL C++ EXCEPTION: %s\n", e.what());
        return 2;
    }
}

#include "training/baselines.hpp"
#include <chrono>
#include <random>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace sxpl {

static uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static void init_param(Backend* b, ParamTensor* p, uint64_t& rng_state, float std_dev, float mean_val) {
    std::vector<float> vals((size_t)p->numel, mean_val);
    if (std_dev > 0.0f) {
        auto next_u = [&]() -> uint64_t {
            rng_state ^= (rng_state >> 12);
            rng_state ^= (rng_state << 25);
            rng_state ^= (rng_state >> 27);
            return rng_state * 2685821657736338717ULL;
        };
        auto u01 = [&]() -> double {
            return ((next_u() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        };
        const double two_pi = 6.28318530717958647692;
        for (int64_t i = 0; i < p->numel; i += 2) {
            double u1 = std::max(1e-12, u01()), u2 = u01();
            double r = std::sqrt(-2.0 * std::log(u1));
            double g1 = r * std::cos(two_pi * u2), g2 = r * std::sin(two_pi * u2);
            vals[(size_t)i] = mean_val + std_dev * (float)g1;
            if (i + 1 < p->numel) vals[(size_t)(i + 1)] = mean_val + std_dev * (float)g2;
        }
    }
    b->upload_f32(Tensor(p->w_f32, DType::F32, p->shape), vals.data());
}

void BaselineTransformer::init(Backend* backend, const BaselineConfig& c, uint64_t seed,
                               bool init_w, size_t arena_mb) {
    b = backend;
    cfg = c;
    if (cfg.d_model % cfg.n_heads != 0) throw std::runtime_error("Baseline d_model % n_heads != 0");
    bool is_cpu = (b->type() == DeviceType::CPU);
    pool.init(is_cpu, b->hip_device_id());
    pool.add_param("w_emb", {cfg.vocab, cfg.d_model}, 0, "embed", 1, cfg.vocab, cfg.d_model);
    pool.add_param("w_pos", {cfg.max_seq, cfg.d_model}, 0, "embed", 1, cfg.max_seq, cfg.d_model);
    pool.add_param("ln_f", {cfg.d_model}, 4, "norm", 0, 1, 1024);
    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string pre = "blk" + std::to_string(l) + "_";
        auto mat = [&](const std::string& nm, int R, int C) {
            pool.add_param(pre + nm, {R, C}, 2, "baseline_attn_mlp", 1, R, C);
        };
        auto vec = [&](const std::string& nm, int N) {
            pool.add_param(pre + nm, {N}, 4, "baseline_bias_norm", 0, 1, 1024);
        };
        mat("wq", cfg.d_model, cfg.d_model);
        mat("wk", cfg.d_model, cfg.d_model);
        mat("wv", cfg.d_model, cfg.d_model);
        mat("wo", cfg.d_model, cfg.d_model);
        vec("bq", cfg.d_model); vec("bk", cfg.d_model); vec("bv", cfg.d_model); vec("bo", cfg.d_model);
        vec("ln1", cfg.d_model); vec("ln2", cfg.d_model);
        mat("w1", cfg.ffn, cfg.d_model);
        mat("w2", cfg.d_model, cfg.ffn);
        vec("b1", cfg.ffn); vec("b2", cfg.d_model);
    }

    act_arena = std::make_unique<Arena>();
    grad_arena = std::make_unique<Arena>();
    size_t cap = arena_mb << 20;
    act_arena->init(cap, is_cpu, b->hip_device_id());
    grad_arena->init(cap / 2, is_cpu, b->hip_device_id());

    if (init_w) {
        uint64_t rs = seed;
        init_param(b, P("w_emb"), rs, 0.02f, 0.0f);
        init_param(b, P("w_pos"), rs, 0.02f, 0.0f);
        init_param(b, P("ln_f"), rs, 0.0f, 1.0f);
        float wo_std = 0.02f / std::sqrt(2.0f * (float)cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "blk" + std::to_string(l) + "_";
            init_param(b, P(pre + "wq"), rs, 0.02f, 0.0f);
            init_param(b, P(pre + "wk"), rs, 0.02f, 0.0f);
            init_param(b, P(pre + "wv"), rs, 0.02f, 0.0f);
            init_param(b, P(pre + "wo"), rs, wo_std, 0.0f);
            init_param(b, P(pre + "w1"), rs, 0.02f, 0.0f);
            init_param(b, P(pre + "w2"), rs, wo_std, 0.0f);
            for (const char* vn : {"bq", "bk", "bv", "bo", "b1", "b2"}) {
                init_param(b, P(pre + vn), rs, 0.0f, 0.0f);
            }
            init_param(b, P(pre + "ln1"), rs, 0.0f, 1.0f);
            init_param(b, P(pre + "ln2"), rs, 0.0f, 1.0f);
        }
        pool.refresh_bf16_shadows(b);
    }
}

void BaselineTransformer::ensure_mask_pos(int B, int L) {
    if (B == cached_B && L == cached_L && d_mask_bf16 && d_pos_ids) return;
    if (d_mask_bf16) { b->free_raw(d_mask_bf16); d_mask_bf16 = nullptr; }
    if (d_pos_ids) { b->free_raw(d_pos_ids); d_pos_ids = nullptr; }
    std::vector<int32_t> pos((size_t)B * L);
    for (int bi = 0; bi < B; ++bi)
        for (int t = 0; t < L; ++t) pos[(size_t)bi * L + t] = t;
    d_pos_ids = b->malloc_raw(pos.size() * 4);
    b->copy_h2d(d_pos_ids, pos.data(), pos.size() * 4);

    std::vector<uint16_t> m((size_t)B * L * L, 0);
    uint16_t neg = host_f32_to_bf16(-1.0e4f);
    for (int bi = 0; bi < B; ++bi)
        for (int i = 0; i < L; ++i)
            for (int j = i + 1; j < L; ++j)
                m[(size_t)bi * L * L + (size_t)i * L + j] = neg;
    d_mask_bf16 = b->malloc_raw(m.size() * 2);
    b->copy_h2d(d_mask_bf16, m.data(), m.size() * 2);
    cached_B = B; cached_L = L;
}

Autograd::Var build_baseline_forward(BaselineTransformer& m, ModelAutograd& ag, Tensor ids_bs) {
    int B = (int)ids_bs.shape[0], L = (int)ids_bs.shape[1];
    int D = m.cfg.d_model, H = m.cfg.n_heads, Dh = D / H, F = m.cfg.ffn;
    ids_bs = ids_bs.view({B, L});
    m.ensure_mask_pos(B, L);
    Tensor pos_t(m.d_pos_ids, DType::I32, {B * L});
    Tensor mask3d(m.d_mask_bf16, DType::BF16, {B, L, L});

    Autograd::Var tok = ag.embedding(ids_bs.view({B * L}), m.Pm("w_emb"));
    Autograd::Var pos = ag.embedding(pos_t, m.Pm("w_pos"));
    Autograd::Var tok3(tok.t.view({B, L, D}), tok.idx);
    Autograd::Var pos3(pos.t.view({B, L, D}), pos.idx);
    Autograd::Var x = ag.add(tok3, pos3);
    Autograd::Var mask_c = ag.constant(mask3d);

    for (int l = 0; l < m.cfg.n_layers; ++l) {
        std::string pre = "blk" + std::to_string(l) + "_";
        Autograd::Var h1 = ag.rmsnorm(x, m.Pm(pre + "ln1"));
        Autograd::Var q = ag.linear(h1, m.Pm(pre + "wq"), m.Pm(pre + "bq"));
        Autograd::Var k = ag.linear(h1, m.Pm(pre + "wk"), m.Pm(pre + "bk"));
        Autograd::Var v = ag.linear(h1, m.Pm(pre + "wv"), m.Pm(pre + "bv"));
        std::vector<Autograd::Var> heads;
        heads.reserve((size_t)H);
        float inv_sqrt_dh = 1.0f / std::sqrt((float)Dh);
        for (int hd = 0; hd < H; ++hd) {
            Autograd::Var qh = ag.slice_last(q, (int64_t)hd * Dh, Dh);
            Autograd::Var kh = ag.slice_last(k, (int64_t)hd * Dh, Dh);
            Autograd::Var vh = ag.slice_last(v, (int64_t)hd * Dh, Dh);
            Autograd::Var sc = ag.bmm_nt(qh, kh);
            sc = ag.scale(sc, inv_sqrt_dh);
            sc = ag.add(sc, mask_c);
            Autograd::Var p = ag.softmax_rows(sc);
            Autograd::Var out_h = ag.bmm_nn(p, vh);
            heads.push_back(out_h);
        }
        Autograd::Var ctx = ag.concat(heads);
        Autograd::Var proj = ag.linear(ctx, m.Pm(pre + "wo"), m.Pm(pre + "bo"));
        x = ag.add(x, proj);
        Autograd::Var h2 = ag.rmsnorm(x, m.Pm(pre + "ln2"));
        Autograd::Var f1 = ag.silu(ag.linear(h2, m.Pm(pre + "w1"), m.Pm(pre + "b1")));
        (void)F;
        Autograd::Var f2 = ag.linear(f1, m.Pm(pre + "w2"), m.Pm(pre + "b2"));
        x = ag.add(x, f2);
    }
    Autograd::Var hf = ag.rmsnorm(x, m.Pm("ln_f"));
    return ag.linear(hf, m.Pm("w_emb"), nullptr);
}

void BaselineTransformer::forward_logits(const BaselineBatch& in, Tensor logits_out) {
    ensure_mask_pos(in.B, in.L);
    act_arena->reset(); grad_arena->reset();
    ModelAutograd ag;
    ag.init(b, act_arena.get(), grad_arena.get());
    ag.enabled = false;
    Autograd::Var lg = build_baseline_forward(*this, ag, in.tokens_i32.view({in.B, in.L}));
    b->copy_d2d(logits_out.ptr, lg.t.ptr, (size_t)logits_out.nbytes());
    b->synchronize();
    act_arena->reset(); grad_arena->reset();
}

BaselineTrainOut BaselineTransformer::train_step(const BaselineBatch& in, bool read_losses) {
    BaselineTrainOut out;
    using Clock = std::chrono::steady_clock;
    ensure_mask_pos(in.B, in.L);
    act_arena->reset(); grad_arena->reset();
    ModelAutograd ag;
    ag.init(b, act_arena.get(), grad_arena.get());
    ag.enabled = true;
    auto t0 = Clock::now();
    Autograd::Var lg = build_baseline_forward(*this, ag, in.tokens_i32.view({in.B, in.L}));
    Tensor loss_s = act_arena->alloc_shape({1}, DType::F32);
    Tensor pred_t = act_arena->alloc_shape({(int64_t)in.B * in.L}, DType::I32);
    int64_t n_tok = (int64_t)in.B * in.L;
    std::vector<int32_t> thost((size_t)n_tok);
    b->copy_d2h(thost.data(), in.targets_lm_i32.ptr, (size_t)n_tok * 4);
    int64_t valid = 0;
    for (int32_t v : thost) if (v >= 0 && v < cfg.vocab) ++valid;
    valid = std::max<int64_t>(1, valid);
    Autograd::Var root = ag.ce_push_node(lg, in.targets_lm_i32.view({n_tok}), pred_t, loss_s, 1.0f / (float)valid);
    b->synchronize();
    auto t1 = Clock::now();
    Tensor seed_t = act_arena->alloc_shape({1}, DType::BF16);
    b->fill(seed_t, 1.0f);
    ag.backward_from(root, seed_t);
    b->synchronize();
    auto t2 = Clock::now();

    out.fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.bwd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    last_bmm_log = ag.bmm_log;
    out.tokens_used = valid;
    if (read_losses) {
        out.loss_lm = (double)b->to_host_vec<float>(loss_s)[0] / (double)valid;
        auto ph = b->to_host_vec<int32_t>(pred_t);
        int64_t ok = 0;
        for (size_t i = 0; i < (size_t)n_tok; ++i) {
            if (thost[i] >= 0 && thost[i] < cfg.vocab && ph[i] == thost[i]) ++ok;
        }
        out.acc_lm_top1 = (double)ok / (double)valid;
    }
    act_arena->reset(); grad_arena->reset();
    return out;
}

BaselineEvalOut BaselineTransformer::eval_loss(const BaselineBatch& in) {
    BaselineEvalOut out;
    using Clock = std::chrono::steady_clock;
    ensure_mask_pos(in.B, in.L);
    act_arena->reset(); grad_arena->reset();
    ModelAutograd ag;
    ag.init(b, act_arena.get(), grad_arena.get());
    ag.enabled = false;
    auto t0 = Clock::now();
    Autograd::Var lg = build_baseline_forward(*this, ag, in.tokens_i32.view({in.B, in.L}));
    Tensor loss_s = act_arena->alloc_shape({1}, DType::F32);
    Tensor pred_t = act_arena->alloc_shape({(int64_t)in.B * in.L}, DType::I32);
    int64_t n_tok = (int64_t)in.B * in.L;
    std::vector<int32_t> thost((size_t)n_tok);
    b->copy_d2h(thost.data(), in.targets_lm_i32.ptr, (size_t)n_tok * 4);
    int64_t valid = 0;
    for (int32_t v : thost) if (v >= 0 && v < cfg.vocab) ++valid;
    valid = std::max<int64_t>(1, valid);
    // dlogits scratch unused for backward in NoGrad path; compute CE + pred via temporary dlogits
    Tensor dlog_tmp = act_arena->alloc_shape({n_tok, cfg.vocab}, DType::BF16);
    b->ce_loss_and_dlogits(lg.t.view({n_tok, cfg.vocab}), in.targets_lm_i32.view({n_tok}), pred_t, loss_s, dlog_tmp, 1.0f / (float)valid);
    out.loss_lm = (double)b->to_host_vec<float>(loss_s)[0] / (double)valid;
    auto ph = b->to_host_vec<int32_t>(pred_t);
    int64_t ok = 0;
    for (size_t i = 0; i < (size_t)n_tok; ++i) {
        if (thost[i] >= 0 && thost[i] < cfg.vocab && ph[i] == thost[i]) ++ok;
    }
    out.acc_lm_top1 = (double)ok / (double)valid;
    last_bmm_log = ag.bmm_log;
    auto t1 = Clock::now();
    out.fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    act_arena->reset(); grad_arena->reset();
    return out;
}

std::vector<int32_t> BaselineTransformer::generate_step_tokens(const std::vector<int32_t>& prompt_ids, int max_new,
                                                               double temperature, int top_k, uint64_t seed,
                                                               double* out_ms_per_tok) {
    std::mt19937_64 rng(seed);
    std::vector<int32_t> seq = prompt_ids;
    if (seq.empty()) seq.push_back(2);
    int max_seq = cfg.max_seq;
    std::vector<int32_t> out;
    out.reserve((size_t)max_new);
    size_t logit_elems = (size_t)max_seq * cfg.vocab;
    void* d_lg = b->malloc_raw(logit_elems * 2);
    void* d_ids = b->malloc_raw((size_t)max_seq * 4);
    auto t_start = std::chrono::steady_clock::now();
    for (int s = 0; s < max_new; ++s) {
        int L = (int)seq.size();
        if (L > max_seq) { seq.erase(seq.begin(), seq.begin() + (L - max_seq)); L = max_seq; }
        BaselineBatch bin;
        bin.B = 1; bin.L = L;
        bin.tokens_i32 = Tensor(d_ids, DType::I32, {1, L}, false);
        b->copy_h2d(d_ids, seq.data(), (size_t)L * 4);
        act_arena->reset(); grad_arena->reset();
        ModelAutograd ag;
        ag.init(b, act_arena.get(), grad_arena.get());
        ag.enabled = false;
        Autograd::Var lg = build_baseline_forward(*this, ag, bin.tokens_i32);
        b->copy_d2d(d_lg, lg.t.ptr, (size_t)lg.t.nbytes());
        act_arena->reset(); grad_arena->reset();

        int V = cfg.vocab;
        std::vector<uint16_t> raw((size_t)V);
        b->copy_d2h(raw.data(), (const uint8_t*)d_lg + (size_t)(L - 1) * V * 2, (size_t)V * 2);
        std::vector<float> lf((size_t)V);
        for (int v = 0; v < V; ++v) {
            uint32_t u = ((uint32_t)raw[v]) << 16; float f; std::memcpy(&f, &u, 4); lf[v] = f;
        }
        int best = 0;
        if (temperature <= 1e-6 || top_k <= 1) {
            float bv = lf[0];
            for (int v = 1; v < V; ++v) if (lf[v] > bv) { bv = lf[v]; best = v; }
        } else {
            top_k = std::min(top_k, V);
            std::vector<int> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int c) { return lf[a] > lf[c]; });
            std::vector<double> p(top_k);
            double mx = lf[idx[0]] / temperature, sum = 0.0;
            for (int i = 0; i < top_k; ++i) { p[i] = std::exp(lf[idx[i]] / temperature - mx); sum += p[i]; }
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum, acc = 0.0;
            best = idx[top_k - 1];
            for (int i = 0; i < top_k; ++i) { acc += p[i]; if (u <= acc) { best = idx[i]; break; } }
        }
        seq.push_back(best);
        out.push_back(best);
    }
    b->synchronize();
    auto t_end = std::chrono::steady_clock::now();
    if (out_ms_per_tok) *out_ms_per_tok = std::chrono::duration<double, std::milli>(t_end - t_start).count() / std::max(1, max_new);
    b->free_raw(d_lg);
    b->free_raw(d_ids);
    return out;
}

} // namespace sxpl

// Open-generation SFT + MCQ <end> format compliance + DRAFTA Identity Pack.
// Runs on the SXPL-4D native HIP stack with SNOR v1.1.1 BLAPO optimizer.
// Default B=64 (empirically optimal batch size for this model).
#include "../../tools/common/sxpl_tool_common.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace sxpl;

struct SftRow {
    std::vector<int32_t> ids;
    std::vector<int32_t> tg;
    std::string cat;
};

static std::vector<int32_t> get_arr(const std::string& s, size_t l, size_t r) {
    std::vector<int32_t> out; int cur = 0; bool neg = false, in_num = false;
    for (size_t i = l; i < r && i < s.size(); ++i) {
        char c = s[i];
        if (c == '-') { neg = true; in_num = true; cur = 0; }
        else if (std::isdigit((unsigned char)c)) { in_num = true; cur = cur * 10 + (c - '0'); }
        else if (in_num) { out.push_back(neg ? -cur : cur); cur = 0; neg = false; in_num = false; }
    }
    if (in_num) out.push_back(neg ? -cur : cur);
    return out;
}

static std::vector<SftRow> load_sft(const std::string& path) {
    std::vector<SftRow> out;
    std::ifstream f(path); std::string line;
    auto after = [](const std::string& s, const char* key, size_t from) {
        size_t p = s.find(key, from);
        if (p == std::string::npos) return std::string::npos;
        p += std::strlen(key);
        while (p < s.size() && (s[p] == ':' || s[p] == ' ')) ++p;
        return p;
    };
    while (std::getline(f, line)) {
        if (line.find('{') == std::string::npos) continue;
        SftRow r;
        size_t p = after(line, "\"ids\"", 0);
        if (p != std::string::npos) { size_t e = line.find(']', p); r.ids = get_arr(line, p + 1, e); }
        p = after(line, "\"targets\"", 0);
        if (p != std::string::npos) { size_t e = line.find(']', p); r.tg = get_arr(line, p + 1, e); }
        p = line.find("\"cat\": \"");
        if (p != std::string::npos) {
            size_t s = p + 8, e = line.find('"', s);
            if (e != std::string::npos) r.cat = line.substr(s, e - s);
        }
        if (r.ids.size() == r.tg.size() && !r.ids.empty()) out.push_back(std::move(r));
    }
    return out;
}

// Quick open-generation probe: run a few fixed prompts through the already-loaded generator.
static Tokenizer g_probe_tok;
static bool g_probe_tok_ok = false;
static void probe(NativeGenerator& gen, Backend* b, SXPLModel& sx) {
    static const char* qs[] = {
        "水的沸点是多少度？",
        "你是什么模型？",
        "请只输出选项字母A/B/C/D。\n地图通常用什么表示山脉？\nA. 蓝色线条\nB. 棕色等高线或地形阴影\nC. 绿色方框\nD. 红色星号"
    };
    for (auto q : qs) {
        std::vector<int32_t> ids = {5};
        auto enc = g_probe_tok_ok ? g_probe_tok.encode(q) : std::vector<int32_t>();
        ids.insert(ids.end(), enc.begin(), enc.end());
        ids.push_back(6); ids.push_back(11);
        if (ids.size() > 120) ids.resize(120);
        auto out = gen.generate(b, sx, ids, 20, 0.0f, 1, nullptr, nullptr, nullptr, 14);
        std::string ids_str;
        for (size_t i = 0; i < out.size() && i < 20; ++i) {
            ids_str += std::to_string(out[i]);
            if (i + 1 < out.size() && i + 1 < 20) ids_str += ",";
        }
        printf("[probe] Qbytes=%zu first20_ids=[%s] n=%zu\n", std::strlen(q), ids_str.c_str(), out.size());
    }
    fflush(stdout);
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i], k = s.substr(0, s.find('=')), v = s.substr(k.size() + 1);
        kv[k] = v;
    }
    auto gs = [&](const std::string& k, const std::string& d = "") {
        auto it = kv.find(k); return it == kv.end() ? d : it->second;
    };
    auto gi = [&](const std::string& k, int d) {
        auto it = kv.find(k); return it == kv.end() ? d : std::atoi(it->second.c_str());
    };
    std::string ckpt = gs("ckpt"), data_p = gs("data", "data/open_sft.jsonl");
    std::string save_p = gs("save");
    int steps = gi("steps", 400), log_every = gi("log_every", 50), B = gi("B", 32);
    double lr = std::atof(gs("lr", "0.001").c_str());
    std::string only = gs("only", "");
    if (!only.empty()) _putenv_s("SXPL_TRAIN_ONLY", only.c_str());

    try {
    auto rows = load_sft(data_p);
    printf("[sft] loaded=%zu B=%d steps=%d lr=%.5g ckpt=%s only=%s\n",
           rows.size(), B, steps, lr, ckpt.c_str(), only.c_str()); fflush(stdout);
    ModelConfig cfg; SXPLModel sx;
    Backend* b = BackendFactory::create(DeviceType::HIP);
    sx.init(b, cfg, 20261214, true);
    load_sxw(ckpt, b, sx.pool);
    sx.pool.refresh_bf16_shadows(b);
    g_blapo_state_pool = &sx.pool;
    BlapoOptimizer opt; build_blapo_for_pool(opt, sx.pool, 0);
    std::vector<float> lrs(opt.group_count(), lr); opt.set_lr(lrs);
    NativeGenerator gen; gen.init(b, sx);
    try { g_probe_tok.load("tokenizer/sxpl_bpe.txt"); g_probe_tok_ok = true; }
    catch (...) { g_probe_tok_ok = false; }
    // Free 2.5GB: inference scratch is only used by the short probe, not training.
    gen.scratch_arena->init(512ULL << 20, b->type() == DeviceType::CPU, b->hip_device_id(), b);
    // Configure arenas AFTER gen.init()/probe so they are clean and sized for B=64.
    sx.configure_arenas(3200ULL << 20, 3200ULL << 20, 3200ULL << 20, 3200ULL << 20);
    printf("[sft] arenas configured (4x3200MB, scratch=512MB)\n"); fflush(stdout);

    const int S = cfg.chunk_size, V = cfg.vocab;
    int max_len = 0;
    for (auto& r : rows) max_len = std::max(max_len, (int)r.ids.size());
    int max_c = (max_len + S - 1) / S;
    printf("[sft] max_len=%d max_chunks=%d\n", max_len, max_c); fflush(stdout);
    probe(gen, b, sx);

    std::mt19937_64 rng(20270105);
    size_t n_elems = (size_t)max_c * B * S;
    for (int st = 1; st <= steps; ++st) {
        sx.pool.zero_grads(b);
        Tensor d_tok = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_lm  = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_ast = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_rec = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        std::vector<int32_t> tok(n_elems, 4), lm(n_elems, -1), ast(n_elems, -1), rec(n_elems, -1);
        for (int r = 0; r < B; ++r) {
            const auto& row = rows[rng() % rows.size()];
            for (size_t i = 0; i < row.ids.size() && i < (size_t)max_c * S; ++i) {
                int c = (int)(i / S), t = (int)(i % S);
                size_t off = ((size_t)c * B + r) * S + t;
                tok[off] = row.ids[i];
                lm[off] = row.tg[i];
            }
        }
        b->copy_h2d(d_tok.ptr, tok.data(), n_elems * 4);
        b->copy_h2d(d_lm.ptr, lm.data(), n_elems * 4);
        b->copy_h2d(d_ast.ptr, ast.data(), n_elems * 4);
        b->copy_h2d(d_rec.ptr, rec.data(), n_elems * 4);
        StepInputs in;
        in.B = B; in.n_chunks = max_c;
        in.tokens_i32 = d_tok; in.targets_lm_i32 = d_lm;
        in.targets_ast_i32 = d_ast; in.targets_rec_i32 = d_rec;
        LossWeights lw; lw.lm = 1.0f; lw.stable = 0; lw.route = 0;
        StepOutput out = sx.train_step(in, lw, 2, true, false);
        if (!std::isfinite(out.loss_lm)) {
            printf("[sft] non-finite at step %d\n", st); break;
        }
        opt.step();
        sx.pool.refresh_bf16_shadows(b);
        if (st % log_every == 0 || st == 1) {
            printf("[sft step %d/%d] loss=%.4f fwd=%.1fms bwd=%.1fms\n",
                   st, steps, out.loss_lm, out.forward_ms, out.backward_ms); fflush(stdout);
        }
        // Checkpoint every 200 steps (per user request) for rollback and staged eval.
        if (!save_p.empty() && st % 200 == 0) {
            std::string ck = save_p + ".step" + std::to_string(st);
            save_sxw(ck, b, sx.pool, sx.cfg, (uint64_t)st);
            printf("[sft] saved=%s\n", ck.c_str()); fflush(stdout);
        }
    }
    if (!save_p.empty()) {
        save_sxw(save_p, b, sx.pool, sx.cfg, (uint64_t)steps);
        printf("[sft] saved=%s\n", save_p.c_str()); fflush(stdout);
    }
    } catch (const std::exception& e) {
        printf("[sft] EXCEPTION: %s\n", e.what()); fflush(stdout);
        return 2;
    }
    return 0;
}

// R8 Step1: multi-chunk counterfactual evaluation with full chunk-commit chain.
// Unlike r2_cf_train (single chunk only), this commits every preceding chunk so
// facts in chunk 0/1 must cross chunk boundaries via Event Carry + T-BPTT state.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace sxpl;

struct Args {
    std::map<std::string, std::string> kv;
    std::string gs(const std::string& k, const std::string& d = "") const {
        auto it = kv.find(k); return it == kv.end() ? d : it->second;
    }
    int gi(const std::string& k, int d) const {
        auto it = kv.find(k); return it == kv.end() ? d : std::atoi(it->second.c_str());
    }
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

struct Pair {
    std::string group;
    std::string cat;   // FCR category: fact_change_cf / paraphrase_inv / distractor / ...
    int ans_pos = 0;
    std::vector<int32_t> a, b, ans_a, ans_b;
};

static std::string get_str(const std::string& s, const char* key) {
    size_t p = s.find(key);
    if (p == std::string::npos) return "";
    p += std::strlen(key);
    while (p < s.size() && (s[p] == ':' || s[p] == ' ')) ++p;
    if (p >= s.size() || s[p] != '"') return "";
    size_t q = s.find('"', p + 1);
    return q == std::string::npos ? "" : s.substr(p + 1, q - p - 1);
}

static std::vector<Pair> load_pairs(const std::string& path) {
    std::vector<Pair> out;
    std::ifstream f(path); std::string line;
    auto after_key = [](const std::string& s, const char* key, size_t from) -> size_t {
        size_t p = s.find(key, from); if (p == std::string::npos) return std::string::npos;
        p += std::strlen(key); while (p < s.size() && (s[p] == ':' || s[p] == ' ')) ++p; while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
        return p;
    };
    while (std::getline(f, line)) {
        if (line.find('{') == std::string::npos) continue;
        Pair p;
        p.cat = get_str(line, "\"cat\"");
        size_t q = after_key(line, "\"group\"", 0);
        if (q != std::string::npos && q < line.size() && line[q] == '"') {
            size_t gs = q + 1, e = line.find('"', gs);
            if (e != std::string::npos) p.group = line.substr(gs, e - gs);
        }
        q = after_key(line, "\"ans_pos\"", 0);
        if (q != std::string::npos) p.ans_pos = std::atoi(line.c_str() + q);
        q = after_key(line, "\"a_ids\"", 0);
        if (q != std::string::npos) { size_t e = line.find(']', q); p.a = get_arr(line, q + 1, e == std::string::npos ? line.size() : e); }
        q = after_key(line, "\"b_ids\"", 0);
        if (q != std::string::npos) { size_t e = line.find(']', q); p.b = get_arr(line, q + 1, e == std::string::npos ? line.size() : e); }
        q = after_key(line, "\"ans_a\"", 0);
        if (q != std::string::npos) { size_t e = line.find(']', q); p.ans_a = get_arr(line, q + 1, e == std::string::npos ? line.size() : e); }
        q = after_key(line, "\"ans_b\"", 0);
        if (q != std::string::npos) { size_t e = line.find(']', q); p.ans_b = get_arr(line, q + 1, e == std::string::npos ? line.size() : e); }
        if (!p.a.empty() && !p.b.empty()) out.push_back(p);
    }
    return out;
}

static std::vector<float> logits_after_prefix(NativeGenerator& gen, Backend* b, SXPLModel& sx,
                                              const std::vector<int32_t>& ids, int ans_pos) {
    const int S = sx.cfg.chunk_size;
    gen.reset_state(b, sx);
    int n_chunks = ans_pos / S + 1;
    for (int c = 0; c < n_chunks - 1; ++c) {
        std::vector<int32_t> cb(S, 1);
        for (int t = 0; t < S; ++t) cb[t] = ids[(size_t)c * S + t];
        gen.commit_chunk(b, sx, cb);
    }
    int off = (n_chunks - 1) * S;
    std::vector<int32_t> cb(S, 1);
    int fill = ans_pos - off + 1;
    for (int t = 0; t < fill && off + t < (int)ids.size(); ++t) cb[t] = ids[(size_t)off + t];
    return gen.partial_chunk_logits(b, sx, cb, fill);
}

static void evaluate(NativeGenerator& gen, Backend* b, SXPLModel& sx, const std::vector<Pair>& ps,
                     const std::string& label) {
    int flip = 0, both_prior = 0, ok_a = 0, ok_b = 0;
    // Bidirectional CF: positive categories require fact-change -> answer-change;
    // negative categories require irrelevant change / paraphrase -> answer unchanged.
    int inv_ok = 0, inv_n = 0, sens_ok = 0, sens_n = 0;
    std::map<std::string, std::pair<int,int>> by_grp;
    static const bool dfr_oracle = []() {
        const char* e = std::getenv("SXPL_DFR_ORACLE"); return e && std::atoi(e) != 0;
    }();
    for (auto& p : ps) {
        gen.dfr_cand_host = (!p.ans_a.empty() && !p.ans_b.empty())
            ? std::vector<int32_t>{p.ans_a[0], p.ans_b[0]} : std::vector<int32_t>{};
        gen.dfr_oracle_fact_id = (dfr_oracle && !p.ans_a.empty()) ? p.ans_a[0] : -1;
        auto la = logits_after_prefix(gen, b, sx, p.a, p.ans_pos);
        gen.dfr_oracle_fact_id = (dfr_oracle && !p.ans_b.empty()) ? p.ans_b[0] : -1;
        auto lb = logits_after_prefix(gen, b, sx, p.b, p.ans_pos);
        gen.dfr_oracle_fact_id = -1;
        gen.dfr_cand_host.clear();
        auto prob = [](const std::vector<float>& lg, const std::vector<int32_t>& ans) {
            double mx = -1e30; for (float v : lg) mx = std::max(mx, (double)v);
            double z = 0, s = 0;
            for (float v : lg) z += std::exp((double)v - mx);
            for (int32_t id : ans) s += std::exp((double)lg[id] - mx);
            return s / z;
        };
        auto top1 = [](const std::vector<float>& lg) {
            int best = 0; for (int i = 1; i < (int)lg.size(); ++i) if (lg[i] > lg[best]) best = i; return best;
        };
        bool ca = prob(la, p.ans_a) > prob(la, p.ans_b);
        bool cb = prob(lb, p.ans_b) > prob(lb, p.ans_a);
        ok_a += ca; ok_b += cb; both_prior += (!ca && !cb);
        bool is_inv = (p.cat == "paraphrase_inv" || p.cat == "distractor" || p.cat == "abstain");
        bool good;
        if (p.ans_a.size() == 1 && p.ans_b.size() == 1 && p.ans_a[0] == p.ans_b[0]) {
            // Same-fact invariance: A/B share the same gold answer, so cross-comparison
            // against an identical set is always false. Judge by top-1 on both sequences.
            good = (top1(la) == p.ans_a[0] && top1(lb) == p.ans_b[0]);
        } else {
            good = (ca && cb);
        }
        if (is_inv) { inv_n++; inv_ok += good; }
        else { sens_n++; sens_ok += good; flip += good; }
        std::string g = p.group; auto d = g.find("_L"); if (d != std::string::npos) g = g.substr(0, d); auto d2 = g.find("_d"); if (d2 != std::string::npos) g = g.substr(0, d2);
        by_grp[g].first++; by_grp[g].second += good;
    }
    printf("[r8] dbg group0=%s ans_pos=%d lenA=%zu\n", ps.empty()?"":ps[0].group.c_str(), ps.empty()?0:ps[0].ans_pos, ps.empty()?0:ps[0].a.size());
    printf("[r8] %s n=%zu flip=%d/%d (%.3f) okA=%d okB=%d sens=%d/%d inv=%d/%d |",
           label.c_str(), ps.size(), flip, sens_n, sens_n ? (double)flip / sens_n : 0.0, ok_a, ok_b,
           sens_ok, sens_n, inv_ok, inv_n);
    if (by_grp.size() <= 24) for (auto& kv : by_grp) printf(" %s=%d/%d", kv.first.c_str(), kv.second.second, kv.second.first);
    printf("\n"); fflush(stdout);
}

// SXPL-DFR L_cons evaluation: conditional invariance (equivalent wording => same answer)
// and equivariance (changed fact => changed answer) on carm_cons.jsonl.
struct ConsRow {
    std::vector<int32_t> a0, a1, b0, b1;
    int ans_pos = 0, a1_pos = 0, b_pos = 0, b1_pos = 0;
    std::vector<int32_t> ans_a, ans_b;
};
static std::vector<ConsRow> load_cons(const std::string& path) {
    std::vector<ConsRow> out;
    std::ifstream f(path); std::string line;
    auto arr_of = [](const std::string& s, const char* key) {
        size_t q = s.find(key);
        if (q == std::string::npos) return std::vector<int32_t>{};
        q += std::strlen(key);
        while (q < s.size() && (s[q] == ':' || s[q] == ' ')) ++q;
        size_t e = s.find(']', q);
        return ::get_arr(s, q, e == std::string::npos ? s.size() : e);
    };
    auto get_int = [](const std::string& s, const char* key) {
        size_t q = s.find(key);
        if (q == std::string::npos) return 0;
        q += std::strlen(key);
        while (q < s.size() && (s[q] == ':' || s[q] == '"' || s[q] == ' ')) ++q;
        return std::atoi(s.c_str() + q);
    };
    while (std::getline(f, line)) {
        if (line.find('{') == std::string::npos) continue;
        ConsRow r;
        r.ans_pos = get_int(line, "\"ans_pos\"");
        r.a1_pos = get_int(line, "\"a1_pos\"");
        r.b_pos = get_int(line, "\"b_pos\"");
        r.b1_pos = get_int(line, "\"b1_pos\"");
        r.a0 = arr_of(line, "\"a_ids\"");
        r.a1 = arr_of(line, "\"a1_ids\"");
        r.b0 = arr_of(line, "\"b_ids\"");
        r.b1 = arr_of(line, "\"b1_ids\"");
        r.ans_a = arr_of(line, "\"ans_a\"");
        r.ans_b = arr_of(line, "\"ans_b\"");
        // carm_cons stores null in ans_a/ans_b and left-pads sequences with <mask>,
        // so the gold answer is at ans_pos (NOT the last element). Recover it.
        if (r.ans_a.empty() && r.ans_pos >= 0 && r.ans_pos < (int)r.a0.size())
            r.ans_a = {r.a0[(size_t)r.ans_pos]};
        if (r.ans_b.empty() && r.b_pos >= 0 && r.b_pos < (int)r.b0.size())
            r.ans_b = {r.b0[(size_t)r.b_pos]};
        if (!r.a0.empty() && !r.a1.empty() && !r.b0.empty() && !r.b1.empty()) out.push_back(std::move(r));
    }
    return out;
}
static void evaluate_cons(NativeGenerator& gen, Backend* b, SXPLModel& sx, const std::vector<ConsRow>& rows) {
    // carm_cons semantics: a/a1 = same fact (Beijing) with two question phrasings;
    // b/b1 = counterfactual fact (Shanghai) with the same two phrasings.
    //   invariance A: top1(a)==ans(a) && top1(a1)==ans(a1)   [same fact -> same answer]
    //   invariance B: top1(b)==ans(b) && top1(b1)==ans(b1)
    //   equivariance: top1(a)==ans(a) && top1(b)==ans(b)      [fact changed -> answer changed]
    int inv_a = 0, inv_b = 0, eq = 0, n = (int)rows.size();
    auto top1 = [](const std::vector<float>& lg) {
        int best = 0; for (int i = 1; i < (int)lg.size(); ++i) if (lg[i] > lg[best]) best = i; return best;
    };
    for (const auto& r : rows) {
        int ta = top1(logits_after_prefix(gen, b, sx, r.a0, r.ans_pos));
        int ta1 = top1(logits_after_prefix(gen, b, sx, r.a1, r.a1_pos));
        int tb = top1(logits_after_prefix(gen, b, sx, r.b0, r.b_pos));
        int tb1 = top1(logits_after_prefix(gen, b, sx, r.b1, r.b1_pos));
        int ga = r.ans_a.empty() ? -1 : r.ans_a[0];
        int gb = r.ans_b.empty() ? -1 : r.ans_b[0];
        if (&r == &rows[0]) printf("[cons-dbg] top1 a=%d a1=%d b=%d b1=%d | gold a=%d b=%d\n", ta, ta1, tb, tb1, ga, gb);
        inv_a += (ta == ga && ta1 == ga);
        inv_b += (tb == gb && tb1 == gb);
        eq += (ta == ga && tb == gb && ga != gb);
    }
    printf("[cons] n=%d invariance A=%d/%d B=%d/%d | equivariance=%d/%d\n",
           n, inv_a, n, inv_b, n, eq, n);
    fflush(stdout);
}

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i], k = s.substr(0, s.find('=')), v = s.substr(k.size() + 1);
        args.kv[k] = v;
    }
    std::string ckpt = args.gs("ckpt"), train_p = args.gs("train"), hold_p = args.gs("holdout");
    int steps = args.gi("steps", 0), log_every = args.gi("log_every", 25);
    double lr = args.gs("lr", "0.001").empty() ? 0.001 : std::atof(args.gs("lr", "0.001").c_str());
    std::string only = args.gs("only", "");
    if (!only.empty()) _putenv_s("SXPL_TRAIN_ONLY", only.c_str());

    auto train = load_pairs(train_p), hold = load_pairs(hold_p);
    // Single-variable experiment switches (FCR training optimization plan).
    auto env_i = [](const char* k, int d = 0) { const char* e = std::getenv(k); return e ? std::atoi(e) : d; };
    auto env_s = [](const char* k) { const char* e = std::getenv(k); return e ? std::string(e) : std::string(); };
    const bool fcr_mixed = env_i("SXPL_FCR_MIXED") != 0;
    const bool fcr_fslr  = env_i("SXPL_FCR_FSLR") != 0;
    const bool fcr_bicf  = env_i("SXPL_FCR_BICF") != 0;
    const std::string fcr_cat = env_s("SXPL_FCR_CAT");
    const std::string fcr_exp = env_s("SXPL_FCR_EXP");
    if (!fcr_cat.empty()) {
        std::vector<Pair> filtered;
        std::istringstream iss(fcr_cat); std::string c;
        while (std::getline(iss, c, ',')) for (auto& p : train) if (p.cat == c) filtered.push_back(p);
        if (!filtered.empty()) train.swap(filtered);
    }
    printf("[r8] loaded train=%zu holdout=%zu lr=%.5g steps=%d only=%s | exp=%s CAT=%s MIXED=%d FSLR=%d BICF=%d\n",
           train.size(), hold.size(), lr, steps, only.c_str(), fcr_exp.c_str(), fcr_cat.c_str(),
           (int)fcr_mixed, (int)fcr_fslr, (int)fcr_bicf);
    ModelConfig cfg; SXPLModel sx;
    Backend* b = BackendFactory::create(DeviceType::HIP);
    sx.init(b, cfg, 20261214, true);
    sx.configure_arenas(1024ULL << 20, 1024ULL << 20, 3ULL << 30, 768ULL << 20);
    load_sxw(ckpt, b, sx.pool);
    sx.pool.refresh_bf16_shadows(b);
    g_blapo_state_pool = &sx.pool;
    BlapoOptimizer opt; build_blapo_for_pool(opt, sx.pool, 0);
    NativeGenerator gen; gen.init(b, sx);
    evaluate(gen, b, sx, hold, "step0");
    std::string cons_p = args.gs("cons");
    if (!cons_p.empty()) evaluate_cons(gen, b, sx, load_cons(cons_p));

    if (steps <= 0) return 0;
    const int S = cfg.chunk_size, V = cfg.vocab, B = 8, P = 4;
    std::vector<float> lrs(opt.group_count(), lr); opt.set_lr(lrs);
    NativeDataLoader loader;
    loader.load_schedule("K:/SXPL4D/data/schedule_train_dlg25.tsv", 512, 1.0, 20261214);
    std::mt19937_64 rng(20261214);
    int max_len = 0; for (auto& p : train) max_len = std::max(max_len, (int)std::max(p.a.size(), p.b.size()));
    int max_c = max_len / S + 1;
    printf("[r8] max_len=%d max_chunks=%d\n", max_len, max_c);
    // Fact-Option direct alignment: sample A/B pairs whose answer slot falls in the same
    // chunk so pair_cf_sens_loss can apply per-pair contrastive margin on the answer position.
    // Group training pairs by answer chunk so CF supervision covers all fact-to-answer
    // distances (L0/L1/L3/L7) instead of only chunk 1.
    std::map<int, std::vector<const Pair*>> align_by_chunk;
    for (const auto& p : train) align_by_chunk[p.ans_pos / S].push_back(&p);
    const bool align_on = std::getenv("SXPL_FACT_ALIGN_TRAIN") != nullptr && !align_by_chunk.empty();
    printf("[r8] align_train=%d align_chunks=%zu\n", (int)align_on, align_by_chunk.size());

    for (int st = 1; st <= steps; ++st) {
        sx.pool.zero_grads(b);
        // Build B rows: P A-rows at [0..P-1], P B-rows at [B/2..B/2+P-1].
        std::vector<std::vector<int32_t>> rows(B, std::vector<int32_t>(max_c * S, 1));
        std::vector<int32_t> ans_slot(B, 0), gold(B, 0);
        std::vector<int32_t> pair_slots(P, -1);
        int align_chunk = 1;
        if (align_on) {
            auto it = align_by_chunk.begin();
            std::advance(it, (int)(rng() % align_by_chunk.size()));
            align_chunk = it->first;
        }
        // Bidirectional CF: select one homogeneous regime per step (positive=answer must change,
        // negative=answer must stay invariant) so cfd margin and cons MSE never conflict.
        bool neg_step = false;
        int neg_slot = -1;
        if (fcr_bicf) {
            const auto& pr0 = train[rng() % train.size()];
            neg_step = (pr0.cat == "paraphrase_inv" || pr0.cat == "distractor" || pr0.cat == "abstain");
            // Symmetric-KL consistency kernel uses one shared slot per step.
            neg_slot = pr0.ans_pos % S;
        }
        for (int p = 0; p < P; ++p) {
            const Pair* chosen = nullptr;
            if (align_on) {
                auto& pool = align_by_chunk[align_chunk];
                for (int tries = 0; tries < 24 && !chosen; ++tries) {
                    auto* q = pool[rng() % pool.size()];
                    bool q_neg = (q->cat == "paraphrase_inv" || q->cat == "distractor" || q->cat == "abstain");
                    if ((!fcr_bicf || q_neg == neg_step) && (!neg_step || q->ans_pos % S == neg_slot)) chosen = q;
                }
                if (!chosen) chosen = pool[rng() % pool.size()];
            } else {
                for (int tries = 0; tries < 24 && !chosen; ++tries) {
                    auto* q = &train[rng() % train.size()];
                    bool q_neg = (q->cat == "paraphrase_inv" || q->cat == "distractor" || q->cat == "abstain");
                    if ((!fcr_bicf || q_neg == neg_step) && (!neg_step || q->ans_pos % S == neg_slot)) chosen = q;
                }
                if (!chosen) chosen = &train[rng() % train.size()];
            }
            const auto& pr = *chosen;
            if (p < P && align_on) pair_slots[p] = pr.ans_pos % S;
            // pair_cf_sens_loss expects row p and row p+P to be the same counterfactual
            // pair in fixed A/B order; do NOT alternate orientation by p parity.
            const auto& seq_a = pr.a;
            const auto& seq_b = pr.b;
            const auto& ga = pr.ans_a;
            const auto& gb = pr.ans_b;
            auto fill = [&](int row, const std::vector<int32_t>& seq, const std::vector<int32_t>& gold_tok) {
                for (size_t i = 0; i < seq.size(); ++i) rows[row][i] = seq[i];
                ans_slot[row] = pr.ans_pos;
                gold[row] = gold_tok[0];
            };
            fill(p, seq_a, ga); fill(B / 2 + p, seq_b, gb);
        }
        // Single forward through train_step on packed chunks, then CE on the answer slots only.
        StepInputs in;
        in.B = B; in.n_chunks = max_c;
        size_t n_elems = (size_t)B * max_c * S;
        Tensor d_tok = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_lm  = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_ast = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        Tensor d_rec = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
        std::vector<int32_t> tok(n_elems, 1), lm(n_elems, -1), ast(n_elems, -1), rec(n_elems, -1);
        for (int c = 0; c < max_c; ++c)
            for (int r = 0; r < B; ++r)
                for (int t = 0; t < S; ++t)
                    tok[((size_t)c * B + r) * S + t] = rows[r][(size_t)c * S + t];
        // Mixed Training: half the batch sees plain fact-statement LM (no answer suffix),
        // forcing fact encoding without answer shortcut; the other half sees QA answer CE.
        int mixed_start = fcr_mixed ? (B / 2) : B;
        for (int r = 0; r < B; ++r) {
            int c = ans_slot[r] / S, t = ans_slot[r] % S;
            if (r < mixed_start) {
                // Fact-statement LM target: predict every non-special token in the fact prefix.
                for (int tt = 0; tt < S; ++tt) {
                    int32_t id = rows[r][(size_t)c * S + tt];
                    if (id > 4 && id < cfg.vocab) lm[((size_t)c * B + r) * S + tt] = id;
                }
            } else {
                lm[((size_t)c * B + r) * S + t] = gold[r];
            }
            // FSLR (First-Step Logical Reasoning): explicit relation-class label on the
            // token immediately preceding the answer, reusing the existing 7-class AST head.
            if (fcr_fslr && t > 0) ast[((size_t)c * B + r) * S + (t - 1)] = 1 + (r % 7);
        }
        b->copy_h2d(d_tok.ptr, tok.data(), n_elems * 4);
        b->copy_h2d(d_lm.ptr, lm.data(), n_elems * 4);
        b->copy_h2d(d_ast.ptr, ast.data(), n_elems * 4);
        b->copy_h2d(d_rec.ptr, rec.data(), n_elems * 4);
        in.tokens_i32 = d_tok; in.targets_lm_i32 = d_lm;
        in.targets_ast_i32 = d_ast; in.targets_rec_i32 = d_rec;
        static const bool dfr_oracle = []() {
            const char* e = std::getenv("SXPL_DFR_ORACLE"); return e && std::atoi(e) != 0;
        }();
        if (dfr_oracle) {
            Tensor d_or = Tensor(b->malloc_raw(n_elems * 4), DType::I32, {(int64_t)n_elems}, false);
            std::vector<int32_t> ori(n_elems, -1);
            for (int r = mixed_start; r < B; ++r) {
                int c = ans_slot[r] / S, t = ans_slot[r] % S;
                ori[((size_t)c * B + r) * S + t] = gold[r];
            }
            b->copy_h2d(d_or.ptr, ori.data(), n_elems * 4);
            in.dfr_oracle_ids = d_or;
        }
        LossWeights lw; lw.lm = 1.0f; lw.stable = 0; lw.route = 0;
        if (fcr_fslr) lw.ast = 0.2f;
        if (align_on && !fcr_mixed) {
            if (fcr_bicf && neg_step) {
                // Invariance regime: symmetric KL on answer-position distributions
                // (margin<0 mode of pair_cfd_loss), no positive margin.
                in.cfd_pairs = P;
                in.cfd_chunk = align_chunk;
                in.cfd_slot = neg_slot;
                lw.cfd = 10.0f;
                lw.sens = -1.0f;
                // Skip L_fact / candidate CE on pure invariance steps (abstain has no fact).
            } else {
                Tensor d_ps = Tensor(b->malloc_raw((size_t)P * 4), DType::I32, {P}, false);
                b->copy_h2d(d_ps.ptr, pair_slots.data(), (size_t)P * 4);
                in.cfd_slots = d_ps; in.cfd_pairs = P; in.cfd_chunk = align_chunk;
                lw.cfd = 2.0f; lw.sens = 0.5f;
            }
            if (!(fcr_bicf && neg_step)) {
                // FCR P0 fix: answer candidates [n_chunks,B,2] = [gold, wrong];
                // dfr_fact_slots[r] = 0 => gold candidate index within answer candidates.
                std::vector<int32_t> cand((size_t)max_c * B * 2, 0);
                std::vector<int32_t> fact_slots(B, 0);
                for (int r = 0; r < B; ++r) {
                    int other = (r < B / 2) ? (r + B / 2) : (r - B / 2);
                    cand[((size_t)align_chunk * B + r) * 2 + 0] = gold[r];
                    cand[((size_t)align_chunk * B + r) * 2 + 1] = gold[other];
                }
                Tensor d_cand = Tensor(b->malloc_raw(cand.size() * 4), DType::I32,
                                       {(int64_t)max_c * B * 2}, false);
                b->copy_h2d(d_cand.ptr, cand.data(), cand.size() * 4);
                in.dfr_cand_ids = d_cand;
                Tensor d_fs = Tensor(b->malloc_raw((size_t)B * 4), DType::I32, {B}, false);
                b->copy_h2d(d_fs.ptr, fact_slots.data(), (size_t)B * 4);
                in.dfr_fact_slots = d_fs;
                lw.dfr_fact = 2.0f;
            }
        }
        StepOutput out = sx.train_step(in, lw, 2, true, false);
        if (!std::isfinite(out.loss_lm)) {
            printf("[r8] non-finite at step %d loss_lm=%.6f\n", st, out.loss_lm);
            for (auto* p : sx.pool.params()) {
                auto g = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {(int64_t)p->numel}, false));
                bool bad = false; for (float v : g) if (!std::isfinite(v)) { bad = true; break; }
                if (bad) printf("[r8-nan] grad %s numel=%lld\n", p->name.c_str(), (long long)p->numel);
            }
            break;
        }
        if (st == 3 && std::getenv("SXPL_GRAD_AUDIT")) {
            static const char* watch[] = {"ugd_tau", "w_ugd_metric", "w_ugd_lowrank",
                "w_carm_gate", "w_carm_fuse_gate", "w_ugd_phi", "w_ugd_phi_geom",
                "w_ugd_phi_bind", "w_ugd_phi_rel", "w_ugd_phi_compat",
                "w_carm_slot_bias", "w_carm_surp", "b_carm_surp", "w_carm_head",
                "w_align_r", "w_align_q", "w_align_gate",
                "w_dfr_q", "w_dfr_r", "w_dfr_o", "w_dfr_lambda",
                "rat_dfr_a", "rat_dfr_b", "rat_dfr_gamma", "rat_dfr_shift"};
            for (auto* p : sx.pool.params()) {
                bool hit = false;
                for (auto w : watch) if (p->name == w) { hit = true; break; }
                if (!hit) continue;
                auto g = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {(int64_t)p->numel}, false));
                double s = 0; for (float v : g) s += (double)v * v;
                printf("[grad-audit] %-22s |dw|2=%.6e nonzero=%d\n", p->name.c_str(), std::sqrt(s),
                       (int)(std::sqrt(s) > 1e-12f));
            }
            fflush(stdout);
        }
        opt.step();
        sx.pool.refresh_bf16_shadows(b);
        if (st % log_every == 0 || st == 1) {
            printf("[r8 step %d/%d] exp=%s loss=%.4f cfd=%.4f cons=%.4f ast=%.4f fwd=%.1fms bwd=%.1fms\n",
                   st, steps, fcr_exp.c_str(), out.loss_lm, out.loss_cfd, out.loss_cons, out.loss_ast,
                   out.forward_ms, out.backward_ms); fflush(stdout);
            evaluate(gen, b, sx, hold, ("step" + std::to_string(st)).c_str());
        }
    }
    std::string save_p = args.gs("save");
    if (!save_p.empty()) {
        save_sxw(save_p, b, sx.pool, sx.cfg, (uint64_t)steps);
        printf("[r8] saved=%s steps=%d\n", save_p.c_str(), steps); fflush(stdout);
    }
    return 0;
}

// R2-CSMPS: strict paired counterfactual condition-prediction experiment (groups A-E).
// Uses SXPLModel::train_step with per-pair answer slots + L_cf + L_sens; never modifies ckpt_step17500.sxw.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <fstream>
#include <random>

using namespace sxpl;

struct KV {
    std::map<std::string, std::string> m;
    KV(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string s(argv[i]); auto e = s.find('=');
            if (e != std::string::npos) m[s.substr(0, e)] = s.substr(e + 1);
        }
    }
    std::string gs(const std::string& k, const std::string& d = "") const {
        auto it = m.find(k); return it == m.end() ? d : it->second;
    }
    int gi(const std::string& k, int d) const {
        auto it = m.find(k); return it == m.end() ? d : std::atoi(it->second.c_str());
    }
    float gf(const std::string& k, float d) const {
        auto it = m.find(k); return it == m.end() ? d : (float)std::atof(it->second.c_str());
    }
};

struct Pair {
    std::string group, split, a_text, b_text;
    std::vector<int32_t> a, b, ans_a, ans_b;
    int ans_pos = 0;
};

static std::vector<Pair> load_pairs(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Pair> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        // Minimal JSON field extraction (fields are flat, key order fixed by generator)
        Pair p;
        auto after_key = [&](const char* key) {
            std::string k = std::string("\"") + key + "\":";
            size_t a = line.find(k);
            if (a == std::string::npos) return std::string::npos;
            a += k.size();
            while (a < line.size() && (line[a] == ' ' || line[a] == '\t')) ++a;
            return a;
        };
        auto get_str = [&](const char* key) {
            size_t a = after_key(key); if (a == std::string::npos || line[a] != '"') return std::string();
            ++a; size_t b = line.find('"', a); return line.substr(a, b - a);
        };
        auto get_int = [&](const char* key, int def) {
            size_t a = after_key(key); if (a == std::string::npos) return def;
            return std::atoi(line.c_str() + a);
        };
        auto get_arr = [&](const char* key) {
            std::vector<int32_t> v;
            size_t a = after_key(key); if (a == std::string::npos || line[a] != '[') return v;
            ++a; size_t b = line.find(']', a);
            std::stringstream ss(line.substr(a, b - a)); std::string q;
            while (std::getline(ss, q, ',')) if (!q.empty()) v.push_back(std::atoi(q.c_str()));
            return v;
        };
        p.group = get_str("group"); p.split = get_str("split");
        p.a_text = get_str("a_text"); p.b_text = get_str("b_text");
        p.ans_pos = get_int("ans_pos", 0);
        p.a = get_arr("a_ids"); p.b = get_arr("b_ids");
        p.ans_a = get_arr("ans_a"); p.ans_b = get_arr("ans_b");
        if (p.a.size() == p.b.size()) out.push_back(p);
    }
    return out;
}

// Evaluate paired answer sensitivity by exact autoregressive forward to <ans> position.
static void evaluate(NativeGenerator& gen, SXPLModel& sx, Backend* b, const std::vector<Pair>& pairs,
                     const std::string& label, std::ofstream& fo) {
    const int S = sx.cfg.chunk_size, V = sx.cfg.vocab;
    int flip = 0, ans_a_correct = 0, ans_b_correct = 0, both_prior = 0;
    double p_a_gold = 0, p_b_gold = 0;
    std::map<std::string, std::pair<int,int>> by_group;
    double delta_swap_a = 0, delta_swap_b = 0; int n_swap = 0;
    for (auto& p : pairs) {
        std::vector<int32_t> buf(S, 4);
        for (size_t i = 0; i < p.a.size() && i < (size_t)S; ++i) buf[i] = p.a[i];
        auto lg_a = gen.partial_chunk_logits(b, sx, buf, std::max(1, std::min(S, p.ans_pos + 1)));
        for (size_t i = 0; i < p.b.size() && i < (size_t)S; ++i) buf[i] = p.b[i];
        auto lg_b = gen.partial_chunk_logits(b, sx, buf, std::max(1, std::min(S, p.ans_pos + 1)));
        auto prob = [&](const std::vector<float>& lg, const std::vector<int32_t>& ans) {
            double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
            double z = 0; for (float v : lg) z += std::exp((double)v - mx);
            double s = 0; for (int32_t id : ans) s += std::exp((double)lg[id] - mx);
            return s / z;
        };
        double pa = prob(lg_a, p.ans_a), pb = prob(lg_b, p.ans_b);
        if (label == "step0" && &p == &pairs[0]) {
            double mxa = -1e30; int arg = 0;
            for (int v = 0; v < V; ++v) if ((double)lg_a[v] > mxa) { mxa = lg_a[v]; arg = v; }
            printf("[r2-dbg] first pair ans_pos=%d len=%zu max=%.3f arg=%d lg[ans_a]=%.3f lg[ans_b]=%.3f top1=%.6f\n",
                   p.ans_pos, p.a.size(), mxa, arg, lg_a[p.ans_a[0]], lg_a[p.ans_b[0]], std::exp(mxa - mxa) / 1.0);
        }
        double pa_wrong = prob(lg_a, p.ans_b), pb_wrong = prob(lg_b, p.ans_a);
        bool ok_a = pa > pa_wrong, ok_b = pb > pb_wrong;
        ans_a_correct += ok_a; ans_b_correct += ok_b;
        flip += (ok_a && ok_b);
        both_prior += (!ok_a && !ok_b);
        p_a_gold += pa; p_b_gold += pb;
        std::string base = p.group;
        auto d = base.find("_d"); if (d != std::string::npos) base = base.substr(0, d);
        by_group[base].first++; by_group[base].second += (ok_a && ok_b);
        if (base == "entity_swap" && p.ans_a.size() == 1 && p.ans_b.size() == 1) {
            delta_swap_a += (double)lg_a[p.ans_a[0]] - (double)lg_a[p.ans_b[0]];
            delta_swap_b += (double)lg_b[p.ans_a[0]] - (double)lg_b[p.ans_b[0]];
            n_swap++;
        }
    }
    int n = (int)pairs.size();
    printf("[r2] %s n=%d flip=%d (%.3f) ansA=%d ansB=%d both_prior=%d p_gold=%.4f/%.4f swap_delta=%.4f/%.4f\n",
           label.c_str(), n, flip, n ? (double)flip / n : 0, ans_a_correct, ans_b_correct, both_prior,
           n ? p_a_gold / n : 0, n ? p_b_gold / n : 0, n_swap ? delta_swap_a / n_swap : 0, n_swap ? delta_swap_b / n_swap : 0);
    for (auto& kv : by_group)
        printf("[r2]   %-14s flip=%d/%d\n", kv.first.c_str(), kv.second.second, kv.second.first);
    fo << "{\"tag\":\"" << jesc(label) << "\",\"n\":" << n << ",\"flip\":" << flip
       << ",\"flip_rate\":\"" << (n ? (double)flip / n : 0) << "\",\"ans_a_correct\":" << ans_a_correct
       << ",\"ans_b_correct\":" << ans_b_correct << ",\"both_prior\":" << both_prior
       << ",\"p_a_gold\":\"" << (n ? p_a_gold / n : 0) << "\",\"p_b_gold\":\"" << (n ? p_b_gold / n : 0)
       << "\",\"" << "swap_delta_a\":\"" << (n_swap ? delta_swap_a / n_swap : 0)
       << "\",\"swap_delta_b\":\"" << (n_swap ? delta_swap_b / n_swap : 0) << "\",\"groups\":{";
    bool f = true;
    for (auto& kv : by_group) { if (!f) fo << ','; f = false; fo << '"' << kv.first << "\":[" << kv.second.second << ',' << kv.second.first << ']'; }
    fo << "}}\n"; fo.flush();
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KV args(argc, argv);
        std::string group = args.gs("group", "A");
        std::string ckpt = args.gs("ckpt", "K:/SXPL4D/runs/r1_age_on/ckpt/final.sxw");
        std::string blapo = args.gs("blapo", "K:/SXPL4D/runs/r1_age_on/ckpt/ckpt_step100.blapo");
        std::string out_dir = args.gs("out_dir", "K:/SXPL4D/runs/r2_" + group);
        std::string train_jsonl = args.gs("train", "K:/SXPL4D/data/r2_cf_train.jsonl");
        std::string hold_jsonl = args.gs("holdout", "K:/SXPL4D/data/r2_cf_holdout.jsonl");
        int steps = args.gi("steps", 150), log_every = args.gi("log_every", 25);
        float lr = args.gf("lr", 0.0003f), cfd_w = args.gf("cfd_w", 1.0f), sens_w = args.gf("sens_w", 0.1f);
        uint64_t seed = (uint64_t)std::strtoll(args.gs("seed", "20261214").c_str(), nullptr, 10);
        std::filesystem::create_directories(out_dir);
        auto train_p = load_pairs(train_jsonl), hold_p = load_pairs(hold_jsonl);
        if (train_p.empty() || hold_p.empty()) throw std::runtime_error("empty pairs");

        int dev = 0; { int nd = 0; hipGetDeviceCount(&nd); size_t best = 0;
            const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
            if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
            else {
                for (int d = 0; d < nd; ++d) { hipDeviceProp_t p{}; hipGetDeviceProperties(&p, d);
                    if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; } }
            }
            hipSetDevice(dev); }
        std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
        ModelConfig cfg; SXPLModel sx; sx.init(b.get(), cfg, seed, true);
        sx.configure_arenas(768ULL << 20, 256ULL << 20, 3ULL << 30, 768ULL << 20);
        load_sxw(ckpt, b.get(), sx.pool);
        sx.pool.refresh_bf16_shadows(b.get());
        g_blapo_state_pool = &sx.pool;
        BlapoOptimizer opt; build_blapo_for_pool(opt, sx.pool, 0);
        if (!blapo.empty() && std::filesystem::exists(blapo)) load_blapo_state_into(opt, blapo);
        std::vector<float> lrs(opt.group_count(), lr); opt.set_lr(lrs);
        NativeGenerator gen; gen.init(b.get(), sx);
        std::ofstream fo(out_dir + "/r2_eval.jsonl");
        const bool eval_train = args.gi("eval_train", 0) != 0;
        if (eval_train) evaluate(gen, sx, b.get(), train_p, "train_step0", fo);
        evaluate(gen, sx, b.get(), hold_p, "step0", fo);

        const int S = cfg.chunk_size, V = cfg.vocab, B = 8, P = 4; // P pairs: rows 0..P-1 (A), B/2..B/2+P-1 (B)
        NativeDataLoader loader;
        std::vector<int32_t> real_tok, real_lm;
        loader.load_schedule("K:/SXPL4D/data/schedule_train_dlg25.tsv", 512, 1.0, seed);
        size_t ei = loader.pick_bucket();
        const auto& pb = *loader.entries[ei].pb;
        int64_t max_start = pb.n_tokens - (int64_t)(B * S) - 1;
        std::mt19937_64 rng(seed);
        uint64_t wh0 = 0;
        { double s = 0; for (auto* p : sx.pool.params()) { auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel})); for (float x : v) { s += x; uint32_t u; std::memcpy(&u, &x, 4); wh0 ^= u; wh0 *= 1099511628211ull; } } }

        std::vector<float> g_lm, g_cf;
        if (group == "E") {
            size_t n = (size_t)sx.pool.total_params();
            g_lm.resize(n); g_cf.resize(n);
        }
        for (int st = 1; st <= steps; ++st) {
            int64_t st0 = (int64_t)(rng() % (uint64_t)max_start);
            std::vector<int32_t> tk((size_t)B * S, 4), lm((size_t)B * S, -1), rec((size_t)B * S, -1), ast((size_t)B * S, -1);
            if (group != "F") {
                for (int br = 0; br < B; ++br)
                    for (int s = 0; s < S; ++s) {
                        size_t dst = (size_t)br * S + s;
                        tk[dst] = pb.tok[st0 + (int64_t)br * S + s];
                        lm[dst] = pb.tok[st0 + (int64_t)br * S + s + 1];
                    }
            }
            std::vector<int32_t> slots(P, 0);
            bool answer_only = (group == "B" || group == "D" || group == "E");
            for (int p = 0; p < P; ++p) {
                const auto& pr = train_p[(size_t)((st * 7 + p) % (int)train_p.size())];
                int len = std::min(S, (int)pr.a.size());
                int slot = std::min(S - 1, pr.ans_pos);
                slots[p] = slot;
                for (int s = 0; s < len; ++s) {
                    tk[(size_t)p * S + s] = pr.a[s];
                    tk[(size_t)(B / 2 + p) * S + s] = pr.b[s];
                    lm[(size_t)p * S + s] = -1;
                    lm[(size_t)(B / 2 + p) * S + s] = -1;
                }
                if (pr.ans_pos >= 0 && pr.ans_pos < S) {
                    for (int32_t id : pr.ans_a) lm[(size_t)p * S + pr.ans_pos] = id;
                    for (int32_t id : pr.ans_b) lm[(size_t)(B / 2 + p) * S + pr.ans_pos] = id;
                }
                (void)answer_only;
            }
            StepInputs in; in.B = B; in.n_chunks = 1; in.cfd_pairs = P; in.cfd_chunk = 0; in.cfd_slot = -1;
            in.tokens_i32 = Tensor(b->malloc_raw((size_t)B * S * 4), DType::I32, {1, B, S}, false);
            in.targets_lm_i32 = Tensor(b->malloc_raw((size_t)B * S * 4), DType::I32, {1, B, S}, false);
            in.targets_rec_i32 = Tensor(b->malloc_raw((size_t)B * S * 4), DType::I32, {1, B, S}, false);
            in.targets_ast_i32 = Tensor(b->malloc_raw((size_t)B * S * 4), DType::I32, {1, B, S}, false);
            in.cfd_slots = Tensor(b->malloc_raw((size_t)P * 4), DType::I32, {P}, false);
            b->copy_h2d(in.tokens_i32.ptr, tk.data(), tk.size() * 4);
            b->copy_h2d(in.targets_lm_i32.ptr, lm.data(), lm.size() * 4);
            b->copy_h2d(in.targets_rec_i32.ptr, rec.data(), rec.size() * 4);
            b->copy_h2d(in.targets_ast_i32.ptr, ast.data(), ast.size() * 4);
            b->copy_h2d(in.cfd_slots.ptr, slots.data(), slots.size() * 4);

            LossWeights lw; lw.lm = 1; lw.stable = 0.1f; lw.route = 0.02f; lw.cfd = 0; lw.sens = 0;
            if (group == "F") { lw.stable = 0; lw.route = 0; } // pure answer-token CE, no corpus LM dilution
            if (group == "C") { lw.cfd = cfd_w; }
            if (group == "D") { lw.cfd = cfd_w; lw.sens = sens_w; }
            if (group == "E") {
                // Selective PCGrad: separate LM and CF+Sens backward, project negative cosine conflict.
                sx.pool.zero_grads(b.get());
                StepOutput solm = sx.train_step(in, lw, 1, false, false);
                size_t off = 0;
                for (auto* p : sx.pool.params()) {
                    auto v = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}));
                    std::memcpy(g_lm.data() + off, v.data(), v.size() * 4); off += v.size();
                }
                sx.pool.zero_grads(b.get());
                LossWeights lwcf = lw; lwcf.lm = 0; lwcf.cfd = cfd_w; lwcf.sens = sens_w;
                StepOutput socf = sx.train_step(in, lwcf, 1, false, false);
                off = 0;
                for (auto* p : sx.pool.params()) {
                    auto v = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}));
                    std::memcpy(g_cf.data() + off, v.data(), v.size() * 4); off += v.size();
                }
                double dot = 0, nl = 0, nc = 0;
                for (size_t i = 0; i < g_lm.size(); ++i) { dot += (double)g_lm[i] * g_cf[i]; nl += (double)g_lm[i]*g_lm[i]; nc += (double)g_cf[i]*g_cf[i]; }
                double cos = (nl > 0 && nc > 0) ? dot / std::sqrt(nl * nc) : 0;
                double coef = (cos < 0 && nl > 0) ? -dot / nl : 0;
                for (size_t i = 0; i < g_lm.size(); ++i) g_lm[i] = (float)(g_lm[i] + g_cf[i] + coef * g_lm[i]);
                off = 0;
                for (auto* p : sx.pool.params()) {
                    b->copy_h2d(p->dw_f32, g_lm.data() + off, (size_t)p->numel * 4); off += (size_t)p->numel;
                }
                if (st % log_every == 0) printf("[r2] step=%d PCGrad cos=%.4f coef=%.4f lm=%.4f cfd=%.4f\n", st, cos, coef, solm.loss_lm, socf.loss_cfd);
            } else {
                sx.pool.zero_grads(b.get());
                StepOutput so = sx.train_step(in, lw, 1, false, false);
                if (st % log_every == 0) printf("[r2] step=%d lm=%.4f cfd=%.4f top1=%.4f\n", st, so.loss_lm, so.loss_cfd, so.top1_acc);
            }
            opt.step(); b->synchronize(); sx.pool.refresh_bf16_shadows(b.get());
            for (Tensor* t : {&in.tokens_i32, &in.targets_lm_i32, &in.targets_rec_i32, &in.targets_ast_i32, &in.cfd_slots})
                b->free_raw(t->ptr);
        }
        if (eval_train) evaluate(gen, sx, b.get(), train_p, "train_final", fo);
        evaluate(gen, sx, b.get(), hold_p, "final", fo);
        std::string final_sxw = out_dir + "/final.sxw";
        save_sxw(final_sxw, b.get(), sx.pool, sx.cfg, 0);
        double s1 = 0; uint64_t wh1 = 0;
        { for (auto* p : sx.pool.params()) { auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel})); for (float x : v) { s1 += x; uint32_t u; std::memcpy(&u, &x, 4); wh1 ^= u; wh1 *= 1099511628211ull; } } }
        fo << "{\"baseline_whash\":\"" << wh0 << "\",\"final_whash\":\"" << wh1 << "\",\"updated\":" << (wh1 != wh0 ? "true" : "false") << "}\n";
        printf("[r2] done group=%s steps=%d out=%s\n", group.c_str(), steps, final_sxw.c_str());
        gen.release(b.get()); sx.release();
        return 0;
    } catch (const std::exception& ex) { std::fprintf(stderr, "[r2] ERROR: %s\n", ex.what()); return 1; }
}

// SXPL-4D Native C++20 Inference & Speed Benchmark Executable (zero Python).
#include "../../tools/common/sxpl_tool_common.hpp"
#include "training/baselines.hpp"

using namespace sxpl;

struct KVArgs {
    std::map<std::string, std::string> m;
    KVArgs(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string s(argv[i]);
            if (!s.empty() && s[0] == '@') {
                std::ifstream f(s.substr(1));
                std::string line;
                while (std::getline(f, line)) {
                    size_t h = line.find('#');
                    if (h != std::string::npos) line = line.substr(0, h);
                    auto eq = line.find('=');
                    if (eq != std::string::npos) m[line.substr(0, eq)] = line.substr(eq + 1);
                }
                continue;
            }
            auto eq = s.find('=');
            if (eq != std::string::npos) m[s.substr(0, eq)] = s.substr(eq + 1);
        }
    }
    std::string gs(const std::string& k, const std::string& d) const { auto it = m.find(k); return it == m.end() ? d : it->second; }
    int gi(const std::string& k, int d) const { auto it = m.find(k); return it == m.end() ? d : std::stoi(it->second); }
    long long gll(const std::string& k, long long d) const { auto it = m.find(k); return it == m.end() ? d : std::stoll(it->second); }
    double gd(const std::string& k, double d) const { auto it = m.find(k); return it == m.end() ? d : std::stod(it->second); }
};

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KVArgs args(argc, argv);
        HipBackend hip_b;
        Backend* b = &hip_b;
        std::string model_kind = args.gs("model_kind", "sxpl");
        bool is_base = (model_kind == "baseline");
        uint64_t seed = (uint64_t)args.gll("seed", 20261214);
        ModelConfig mcfg;
        std::string ckpt = args.gs("ckpt", "");
        std::string tok_path = args.gs("tokenizer", "K:/SXPL4D/tokenizer/sxpl_bpe.txt");
        Tokenizer tok;
        tok.load(tok_path);

        std::unique_ptr<SXPLModel> sx;
        std::unique_ptr<BaselineTransformer> bm;
        std::unique_ptr<NativeGenerator> gen;
        int64_t param_count = 0;

        if (!is_base) {
            sx = std::make_unique<SXPLModel>();
            sx->init(b, mcfg, seed, true);
            sx->configure_arenas(512ULL << 20, 128ULL << 20, 2ULL << 30, 256ULL << 20);
            if (!ckpt.empty()) load_sxw(ckpt, b, sx->pool);
            // BLAPO output-sensitivity probe: SXPL_PERTURB="name:eps;name:eps" adds a deterministic
            // pseudo-random perturbation of RMS eps*||w||/sqrt(n) per element (both f32 master & bf16 shadow).
            if (const char* ps = std::getenv("SXPL_PERTURB")) {
                std::string spec(ps);
                size_t pos = 0;
                while (pos < spec.size()) {
                    size_t semi = spec.find(';', pos);
                    std::string item = spec.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
                    pos = semi == std::string::npos ? spec.size() : semi + 1;
                    size_t col = item.find(':');
                    if (col == std::string::npos) continue;
                    std::string nm = item.substr(0, col);
                    double eps = 0.0; double abs_scale = -1.0;
                    {
                        std::string vs = item.substr(col + 1);
                        if (!vs.empty() && vs[0] == 'a') abs_scale = std::atof(vs.c_str() + 1);
                        else eps = std::atof(vs.c_str());
                    }
                    ParamTensor* pt = sx->pool.find(nm);
                    if (!pt) { printf("[perturb] param not found: %s\n", nm.c_str()); continue; }
                    int64_t n = pt->numel;
                    std::vector<float> wh = b->to_host_vec<float>(Tensor(pt->w_f32, DType::F32, {n}));
                    double s2 = 0.0;
                    for (int64_t i = 0; i < n; ++i) s2 += (double)wh[(size_t)i] * wh[(size_t)i];
                    double rms = std::sqrt(s2 / (double)std::max<int64_t>(1, n));
                    double scale = abs_scale >= 0.0 ? abs_scale : eps * rms;
                    uint64_t h = 1469598103934665603ull;
                    for (char ch : nm) { h ^= (unsigned char)ch; h *= 1099511628211ull; }
                    for (int64_t i = 0; i < n; ++i) {
                        h ^= (uint64_t)i; h *= 1099511628211ull; h ^= h >> 29;
                        double u1 = ((double)(h & 0xFFFFFF) + 0.5) / 16777216.0;
                        h *= 1099511628211ull; h ^= h >> 31;
                        double u2 = ((double)(h & 0xFFFFFF) + 0.5) / 16777216.0;
                        double g = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                        wh[(size_t)i] += (float)(scale * g);
                    }
                    b->copy_h2d(pt->w_f32, wh.data(), (size_t)n * 4);
                    printf("[perturb] %s eps=%.3g rms=%.4g delta_rms=%.4g n=%lld\n", nm.c_str(), eps, rms, scale, (long long)n);
                }
            }
            sx->pool.refresh_bf16_shadows(b);
            param_count = sx->pool.total_params();
            gen = std::make_unique<NativeGenerator>();
            gen->init(b, *sx);
        } else {
            bm = std::make_unique<BaselineTransformer>();
            BaselineConfig bc;
            bm->init(b, bc, seed, true, 3072);
            if (!ckpt.empty()) {
                load_sxw(ckpt, b, bm->pool);
                bm->pool.refresh_bf16_shadows(b);
            }
            param_count = bm->pool.total_params();
        }
        printf("[infer] model_kind=%s ckpt=%s params=%lld\n", model_kind.c_str(), ckpt.c_str(), (long long)param_count);

        std::string mode = args.gs("mode", "prompt");
        int max_new = args.gi("max_new", 80);
        double temp = args.gd("temp", 0.8);
        int top_k = args.gi("top_k", 40);
        int stop_tok = args.gi("stop_tok", -1); // -1 = don't stop on special token id; or pass id of <end>

        if (mode == "prompt") {
            std::string prompt = args.gs("prompt", "你好，");
            auto ids = tok.encode(prompt);
            double pre_ms = 0, dec_ms = 0;
            std::vector<int32_t> out;
            if (!is_base) {
                out = gen->generate(b, *sx, ids, max_new, temp, top_k, &pre_ms, &dec_ms, nullptr, stop_tok);
            } else {
                double tot_ms = 0;
                out = bm->generate_step_tokens(ids, max_new, temp, top_k, seed, &tot_ms);
                dec_ms = tot_ms;
                pre_ms = 0;
            }
            std::string full = tok.decode(out, false);
            std::string clean = tok.decode(out, true);
            printf("[PROMPT] %s\n[GEN_RAW] %s\n[GEN_CLEAN] %s\nprefill_ms=%.3f decode_ms_per_tok=%.4f state_bytes_per_seq=%llu\n",
                   prompt.c_str(), full.c_str(), clean.c_str(), pre_ms, dec_ms,
                   is_base ? (unsigned long long)0 : (unsigned long long)fixed_state_bytes_per_seq(*sx));
            return 0;
        }

        if (mode == "diag") {
            // P3-GEN-ROOT read-only diagnostic: teacher-forcing vs autoregressive per-position signal.
            std::string in_path = args.gs("input_jsonl", "");
            std::string out_path = args.gs("out_jsonl", "");
            std::ifstream f(in_path);
            std::ofstream of(out_path, std::ios::trunc);
            if (!f || !of) throw std::runtime_error("Cannot open diag input/output");
            std::string line;
            while (std::getline(f, line)) {
                if (line.empty()) continue;
                std::string id, prompt, target, tag;
                json_get_string(line, "id", id);
                json_get_string(line, "prompt", prompt);
                json_get_string(line, "target", target);
                json_get_string(line, "tag", tag);
                int mnew = 16; json_get_int(line, "max_new", mnew);
                auto ids = tok.encode(prompt);
                auto tgt = tok.encode(target);
                int target_id = tgt.empty() ? -1 : tgt[0];
                // Teacher forcing: logits at each prefix position (predict next real token).
                of << "{\"id\":\"" << jesc(id) << "\",\"tag\":\"" << jesc(tag) << "\",\"prompt_len\":" << ids.size()
                   << ",\"tf\":[";
                double tf_ce = 0.0, tf_p_tgt = 0.0;
                int tf_hit = 0, tf_n = 0;
                for (size_t k = 1; k < ids.size(); ++k) {
                    std::vector<int32_t> pref(ids.begin(), ids.begin() + k);
                    auto lg = gen->prompt_logits(b, *sx, pref);
                    double mx = -1e30;
                    for (float v : lg) if ((double)v > mx) mx = v;
                    double sum = 0.0;
                    for (float v : lg) sum += std::exp((double)v - mx);
                    int pred = NativeGenerator::argmax_logits(lg.data(), (int)lg.size());
                    int gold = ids[k];
                    double p = std::exp((double)lg[gold] - mx) / sum;
                    double ce = -std::log(std::max(1e-12, p));
                    tf_ce += ce; tf_hit += (pred == gold); ++tf_n;
                    (void)tf_p_tgt;
                    if (k > 1) of << ',';
                    of << "{\"pos\":" << k << ",\"gold\":" << gold << ",\"pred\":" << pred
                       << ",\"p\":\"" << p << "\",\"ce\":\"" << ce << "\"}";
                }
                if (target_id >= 0) {
                    auto lgf = gen->prompt_logits(b, *sx, ids);
                    double mx = -1e30;
                    for (float v : lgf) if ((double)v > mx) mx = v;
                    double sum = 0.0;
                    for (float v : lgf) sum += std::exp((double)v - mx);
                    tf_p_tgt = std::exp((double)lgf[target_id] - mx) / sum;
                }
                of << "],\"tf_mean_ce\":\"" << (tf_n ? tf_ce / tf_n : 0.0) << "\",\"tf_top1\":\"" << (tf_n ? (double)tf_hit / tf_n : 0.0)
                   << "\",\"tf_p_target\":\"" << tf_p_tgt << "\",\"ar\":[";
                auto tr = gen->generate_trace(b, *sx, ids, mnew, 14, target_id);
                for (size_t i = 0; i < tr.size(); ++i) {
                    if (i) of << ',';
                    of << "{\"step\":" << tr[i].step << ",\"next_id\":" << tr[i].next_id
                       << ",\"fill\":" << tr[i].cur_fill << ",\"entropy\":\"" << tr[i].entropy
                       << "\",\"top1_p\":\"" << tr[i].top1_p << "\",\"p_target\":\"" << tr[i].p_target
                       << "\",\"h_norm\":\"" << tr[i].h_norm << "\",\"h_delta\":\"" << tr[i].h_delta << "\"}";
                }
                of << "]}\n";
                of.flush();
                printf("[diag] %s done tf_n=%d ar_n=%zu\n", id.c_str(), tf_n, tr.size());
            }
            printf("[diag] DONE\n");
            return 0;
        }

        if (mode == "batch_jsonl") {
            std::string in_path = args.gs("input_jsonl", "");
            std::string out_path = args.gs("out_jsonl", "");
            int n_max = args.gi("limit", 1000000);
            std::ifstream f(in_path);
            std::ofstream of(out_path, std::ios::trunc);
            if (!f || !of) throw std::runtime_error("Cannot open input/output JSONL for inference");
            std::string line;
            int cnt = 0;
            double pre_sum = 0, dec_sum = 0;
            std::mt19937_64 rng(seed);
            while (std::getline(f, line) && cnt < n_max) {
                if (line.empty()) continue;
                std::string prompt, meta_id;
                json_get_string(line, "prompt", prompt);
                json_get_string(line, "id", meta_id);
                int mnew = max_new; json_get_int(line, "max_new", mnew);
                double tp = temp; json_get_double(line, "temp", tp);
                int tk = top_k; json_get_int(line, "top_k", tk);
                auto ids = tok.encode(prompt);
                double pre_ms = 0, dec_ms = 0;
                std::vector<int32_t> out;
                if (!is_base) {
                    out = gen->generate(b, *sx, ids, mnew, tp, tk, &pre_ms, &dec_ms, &rng, stop_tok);
                } else {
                    out = bm->generate_step_tokens(ids, mnew, tp, tk, seed + (uint64_t)cnt, &dec_ms);
                }
                std::string raw = tok.decode(out, false);
                std::string clean = tok.decode(out, true);
                std::string diag;
                if (!is_base && std::getenv("SXPL_DIAG_LOGITS")) {
                    auto lg = gen->prompt_logits(b, *sx, ids);
                    double mx = -1e30;
                    for (float v : lg) if ((double)v > mx) mx = v;
                    double sum = 0.0;
                    std::vector<double> pr(lg.size());
                    for (size_t i = 0; i < lg.size(); ++i) { pr[i] = std::exp((double)lg[i] - mx); sum += pr[i]; }
                    double ent = 0.0;
                    for (double p : pr) { double q = p / sum; ent -= q * std::log(q); }
                    std::vector<int> idx(lg.size());
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                                      [&](int x, int y) { return lg[x] > lg[y]; });
                    std::vector<int> top(5);
                    for (int i = 0; i < 5; ++i) top[i] = idx[i];
                    char buf[512];
                    snprintf(buf, sizeof(buf),
                             ",\"diag\":{\"top1\":%d,\"top1_p\":%.5f,\"top2\":%d,\"top2_p\":%.5f,\"top3\":%d,\"top3_p\":%.5f,\"top4\":%d,\"top4_p\":%.5f,\"top5\":%d,\"top5_p\":%.5f,\"entropy\":%.4f,\"pA\":%.6f,\"pB\":%.6f,\"pC\":%.6f,\"pD\":%.6f,\"pEOS\":%.6f,\"logit_A\":%.3f,\"logit_B\":%.3f,\"logit_C\":%.3f,\"logit_D\":%.3f,\"logit_EOS\":%.3f}",
                             top[0], pr[top[0]] / sum, top[1], pr[top[1]] / sum,
                             top[2], pr[top[2]] / sum, top[3], pr[top[3]] / sum,
                             top[4], pr[top[4]] / sum, ent,
                             pr[48] / sum, pr[49] / sum, pr[50] / sum, pr[51] / sum, pr[14] / sum,
                             lg[48], lg[49], lg[50], lg[51], lg[14]);
                    diag = buf;
                    if (const char* sf = std::getenv("SXPL_DIAG_STATE_FILE")) {
                        std::vector<uint16_t> hs(gen->H_s.numel());
                        b->copy_d2h(hs.data(), gen->H_s.ptr, hs.size() * 2);
                        std::ofstream hf(sf, std::ios::binary | std::ios::app);
                        int64_t ne = (int64_t)hs.size();
                        hf.write((const char*)&ne, sizeof(ne));
                        hf.write((const char*)hs.data(), (std::streamsize)(hs.size() * 2));
                    }
                    if (const char* lf2 = std::getenv("SXPL_DIAG_LOGITS_FILE")) {
                        std::ofstream gf(lf2, std::ios::binary | std::ios::app);
                        int64_t nv = (int64_t)lg.size();
                        gf.write((const char*)&nv, sizeof(nv));
                        gf.write((const char*)lg.data(), (std::streamsize)(lg.size() * sizeof(float)));
                    }
                }
                of << "{\"id\":\"" << jesc(meta_id) << "\",\"prompt\":\"" << jesc(prompt)
                   << "\",\"pred_raw\":\"" << jesc(raw) << "\",\"pred_clean\":\"" << jesc(clean)
                   << "\",\"prefill_ms\":" << pre_ms << ",\"decode_ms_per_tok\":" << dec_ms
                   << ",\"n_new\":" << out.size() << diag << "}\n";
                pre_sum += pre_ms; dec_sum += dec_ms;
                ++cnt;
                if (cnt % 50 == 0) { of.flush(); printf("[infer batch] %d done avg_prefill=%.2fms avg_dec_ms=%.3f\n", cnt, pre_sum / cnt, dec_sum / cnt); }
            }
            of.flush();
            printf("[infer batch] DONE n=%d avg_prefill=%.3fms avg_decode_ms_per_tok=%.4f -> %s\n",
                   cnt, cnt ? pre_sum / cnt : 0, cnt ? dec_sum / cnt : 0, out_path.c_str());
            return 0;
        }

        if (mode == "speed") {
            // Measure prefill & per-token decode latency vs context length for both models on equal footing.
            // Protocol clearly labeled:
            //  - SXPL: infer_chunk incremental state (constant state size; commit 32-token chunks), decode = 1 token predicted after appending to partial chunk
            //  - Baseline: full-context causal self-attention forward over current L tokens (no KV-cache wrapper in C++ baseline -> honestly labeled)
            std::vector<int> ctx_lens = {128, 512, 1024, 2048};
            int steps = args.gi("speed_steps", 30);
            std::string out_json = args.gs("out_json", "K:/SXPL4D/runs/infer_speed.json");
            std::ofstream jf(out_json, std::ios::trunc);
            jf << "[\n";
            bool first = true;
            for (int L : ctx_lens) {
                if (is_base) {
                    double fwd_ms_avg = 0;
                    for (int r = 0; r < steps; ++r) {
                        std::vector<int32_t> ids(L, 100 + (r % 50));
                        BaselineBatch bb; bb.B = 1; bb.L = L;
                        size_t bytes = (size_t)L * 4;
                        void* dp = b->malloc_raw(bytes);
                        b->copy_h2d(dp, ids.data(), bytes);
                        bb.tokens_i32 = Tensor(dp, DType::I32, {1, L}, false);
                        size_t lgb = (size_t)L * bm->cfg.vocab * 2;
                        void* dlg = b->malloc_raw(lgb);
                        Tensor lg_t(dlg, DType::BF16, {L, bm->cfg.vocab}, false);
                        auto t0 = std::chrono::steady_clock::now();
                        bm->forward_logits(bb, lg_t);
                        b->synchronize();
                        auto t1 = std::chrono::steady_clock::now();
                        fwd_ms_avg += std::chrono::duration<double, std::milli>(t1 - t0).count();
                        b->free_raw(dp); b->free_raw(dlg);
                    }
                    fwd_ms_avg /= steps;
                    fwd_ms_avg = std::max(1e-6, fwd_ms_avg);
                    // baseline decode via full re-forward per generated token (honest label)
                    std::vector<int32_t> p(L, 101);
                    double dec_ms = 0;
                    bm->generate_step_tokens(p, 5, 0.8, 40, seed, &dec_ms); // warm
                    bm->generate_step_tokens(p, 16, 0.8, 40, seed, &dec_ms);
                    double kv_cache_bytes_if_cached = 2.0 * L * bm->cfg.n_layers * bm->cfg.d_model * 2.0;
                    if (!first) jf << ",\n";
                    first = false;
                    jf << "  {\"model_kind\":\"baseline\",\"context_len\":" << L
                       << ",\"prefill_ms\":" << fwd_ms_avg << ",\"prefill_tokens_per_s\":" << ((double)L / (fwd_ms_avg / 1000.0))
                       << ",\"decode_ms_per_tok\":" << dec_ms
                       << ",\"decode_protocol\":\"full_context_reforward_no_kv_cache_cpp_ref\""
                       << ",\"kv_cache_bytes_if_cached\":" << (long long)kv_cache_bytes_if_cached
                       << ",\"actual_kv_cache_allocated_bytes\":0"
                       << ",\"fixed_state_bytes\":0}";
                    printf("[speed-baseline] L=%d prefill=%.3fms decode(full-recompute)=%.3fms/tok KV-if-cached=%.2fMB\n",
                           L, fwd_ms_avg, dec_ms, kv_cache_bytes_if_cached / 1e6);
                } else {
                    int S = mcfg.chunk_size, V = mcfg.vocab;
                    int nch = L / S;
                    if (nch < 1) nch = 1;
                    // prefill: commit nch chunks of S tokens sequentially via infer_chunk commit_state=true
                    double pre_ms_sum = 0, dec_ms_sum = 0;
                    for (int r = 0; r < steps; ++r) {
                        std::vector<int32_t> chunk(S);
                        for (int s = 0; s < S; ++s) chunk[s] = 16 + ((r * 31 + s * 7) % 20000);
                        auto t0 = std::chrono::steady_clock::now();
                        gen->reset_state(b, *sx);
                        for (int c = 0; c < nch; ++c) gen->commit_chunk(b, *sx, chunk);
                        b->synchronize();
                        auto t1 = std::chrono::steady_clock::now();
                        if (r >= 5) pre_ms_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                        std::vector<int32_t> partial(S, 1);
                        partial[0] = chunk[0];
                        double dec_acc = 0;
                        for (int t = 0; t < 32; ++t) {
                            auto ta = std::chrono::steady_clock::now();
                            auto lg = gen->partial_chunk_logits(b, *sx, partial, 1);
                            int nx = NativeGenerator::argmax_logits(lg.data(), V);
                            b->synchronize();
                            auto tb = std::chrono::steady_clock::now();
                            if (r >= 5) dec_acc += std::chrono::duration<double, std::milli>(tb - ta).count();
                            (void)nx;
                        }
                        if (r >= 5) dec_ms_sum += dec_acc / 32.0;
                    }
                    double denom = std::max(1, steps - 5);
                    double pre_ms = std::max(1e-6, pre_ms_sum / denom), dec_ms = std::max(1e-6, dec_ms_sum / denom);
                    size_t st_bytes = fixed_state_bytes_per_seq(*sx);
                    if (!first) jf << ",\n";
                    first = false;
                    jf << "  {\"model_kind\":\"sxpl\",\"context_len\":" << (nch * S)
                       << ",\"prefill_ms\":" << pre_ms << ",\"prefill_tokens_per_s\":" << ((double)(nch * S) / (pre_ms / 1000.0))
                       << ",\"decode_ms_per_tok\":" << dec_ms
                       << ",\"decode_protocol\":\"incremental_manifold_state_no_kv_cache\""
                       << ",\"fixed_state_bytes\":" << (long long)st_bytes << "}";
                    printf("[speed-sxpl] L=%d prefill=%.3fms (%.0f tok/s) decode=%.3fms/tok fixed_state=%.3fMB\n",
                           nch * S, pre_ms, (double)(nch * S) / (pre_ms / 1000.0), dec_ms, st_bytes / 1e6);
                }
            }
            jf << "\n]\n";
            return 0;
        }

        // ============ P0-3 generation diagnostics (v0.2) ============
        // For each prompt: (A) greedy/sampling autoregressive rollout recording per-step output distribution
        // (top1_p, top5_mass, entropy, p_eos, p_repeat, logit min/max) + manifold state stats after each commit
        // (norm/mean/std/maxabs/delta_l2/delta_rel/cos_prev); (B) teacher-forcing chunked re-forward over the same
        // token sequence comparing per-step logits and chunk-boundary states with the AR path (train/infer consistency);
        // (C) reference state stats on real training-bucket text chunks.
        if (mode == "diag") {
            if (is_base) { fprintf(stderr, "[diag] only supports model_kind=sxpl\n"); return 2; }
            std::string prompts_jsonl = args.gs("input_jsonl", "K:/SXPL4D/data/continuation_prompts.jsonl");
            int limit = args.gi("limit", 4);
            int dmax = args.gi("max_new", 256);
            double dtemp = args.gd("temp", 0.0);
            int dtopk = args.gi("top_k", 1);
            int eos_id = args.gi("eos_id", 14);
            std::string out_json = args.gs("out_json", "K:/SXPL4D/runs/v02/gen_diag/gen_diag.json");
            std::string ref_dir = args.gs("ref_dir", "K:/SXPL4D/data/buckets_train/L0_C0_S0");
            int ref_chunks = args.gi("ref_chunks", 8);
            std::mt19937_64 rng(12345);

            int S = mcfg.chunk_size, V = mcfg.vocab, N = sx->cur_N, Ds = mcfg.state_width;
            auto read_state = [&]() { return bf16_ptr_to_host_float(b, gen->H_s.ptr, (size_t)N * Ds); };
            struct StStat { double norm = 0, mean = 0, stdv = 0, maxabs = 0, delta_l2 = 0, delta_rel = 0, cos_prev = 1.0; };
            auto stat_of = [&](const std::vector<float>& h, const std::vector<float>* prev) -> StStat {
                StStat s;
                double sum = 0, sq = 0, mx = 0;
                for (float v : h) { sum += v; sq += (double)v * v; if (std::fabs((double)v) > mx) mx = std::fabs((double)v); }
                size_t n = h.size();
                s.mean = sum / (double)n; s.norm = std::sqrt(sq); s.maxabs = mx;
                double var = 0; for (float v : h) { double d = (double)v - s.mean; var += d * d; }
                s.stdv = std::sqrt(var / (double)n);
                if (prev) {
                    double d2 = 0, dot = 0, p2 = 0;
                    for (size_t i = 0; i < n; ++i) {
                        double d = (double)h[i] - (*prev)[i]; d2 += d * d;
                        dot += (double)h[i] * (*prev)[i]; p2 += (double)(*prev)[i] * (*prev)[i];
                    }
                    s.delta_l2 = std::sqrt(d2);
                    s.delta_rel = s.delta_l2 / (std::sqrt(p2) + 1e-12);
                    s.cos_prev = dot / (std::sqrt(sq) * std::sqrt(p2) + 1e-12);
                }
                return s;
            };
            struct DistStat { double top1_p = 0, top5_mass = 0, entropy = 0, p_eos = 0, p_repeat = 0, lmax = 0, lmin = 0; int choice = 0; };
            auto dist_stat = [&](const std::vector<float>& lg, const std::vector<char>& seen) -> DistStat {
                DistStat d;
                float mx = lg[0]; for (float v : lg) if (v > mx) mx = v;
                float mn = lg[0]; for (float v : lg) if (v < mn) mn = v;
                double sum = 0; for (float v : lg) sum += std::exp((double)v - mx);
                double logsum = std::log(sum);
                double top1 = 0, top5 = 0, ent = 0, peos = 0, prep = 0;
                int c1 = 0; float v1 = -1e30f;
                float t5[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                for (int i = 0; i < V; ++i) {
                    double p = std::exp((double)lg[i] - mx) / sum;
                    double lp = ((double)lg[i] - mx) - logsum;
                    ent -= p * lp;
                    if (lg[i] > v1) { v1 = lg[i]; c1 = i; }
                    if (lg[i] > t5[4]) {
                        int j = 4; while (j > 0 && lg[i] > t5[j - 1]) { t5[j] = t5[j - 1]; --j; }
                        t5[j] = lg[i];
                    }
                    if (i == eos_id) peos = p;
                    if (i < (int)seen.size() && seen[i]) prep += p;
                }
                for (int k = 0; k < 4; ++k) top5 += std::exp((double)t5[k] - mx) / sum;
                top1 = std::exp((double)v1 - mx) / sum;
                d.top1_p = top1; d.top5_mass = top5; d.entropy = ent; d.p_eos = peos; d.p_repeat = prep;
                d.lmax = mx; d.lmin = mn; d.choice = c1;
                return d;
            };

            // ---------- (C) reference state stats on real training-bucket text ----------
            std::ostringstream rj;
            rj << "{\"ref_dir\":\"" << jesc(ref_dir) << "\",\"chunks\":[";
            {
                std::ifstream tf(ref_dir + "/tokens.u16", std::ios::binary);
                std::vector<uint16_t> rtok((size_t)ref_chunks * S);
                if (tf) {
                    tf.read(reinterpret_cast<char*>(rtok.data()), (std::streamsize)(rtok.size() * 2));
                    int got = (int)(tf.gcount() / 2);
                    int nch_ok = got / S;
                    gen->reset_state(b, *sx);
                    std::vector<float> prev_st;
                    for (int c = 0; c < nch_ok; ++c) {
                        std::vector<int32_t> cb(S);
                        for (int s2 = 0; s2 < S; ++s2) cb[s2] = (int32_t)rtok[(size_t)c * S + s2];
                        b->copy_h2d(gen->d_ids_cur, cb.data(), (size_t)S * 4);
                        Tensor ids_t(gen->d_ids_cur, DType::I32, {1, S}, false);
                        Tensor lg_t(gen->d_logits_out, DType::BF16, {1, S, V}, false);
                        sx->infer_chunk(ids_t, gen->H_s, gen->pos_s, gen->z_s, gen->act_s, gen->F_s, lg_t, *gen->scratch_arena, true);
                        auto h = read_state();
                        StStat ss = stat_of(h, prev_st.empty() ? nullptr : &prev_st);
                        if (c) rj << ",";
                        rj << "{\"chunk\":" << c << ",\"norm\":" << ss.norm << ",\"mean\":" << ss.mean << ",\"std\":" << ss.stdv
                           << ",\"maxabs\":" << ss.maxabs << ",\"delta_rel\":" << ss.delta_rel << ",\"cos_prev\":" << ss.cos_prev << "}";
                        prev_st = h;
                    }
                    rj << "],\"n_chunks_read\":" << nch_ok << "}";
                } else {
                    rj << "],\"error\":\"cannot open ref tokens\"}";
                }
            }

            // ---------- prompts ----------
            std::vector<std::pair<std::string, std::string>> prompts;
            {
                std::ifstream pf(prompts_jsonl);
                if (!pf) { fprintf(stderr, "[diag] cannot open %s\n", prompts_jsonl.c_str()); return 2; }
                std::string line;
                while (std::getline(pf, line) && (int)prompts.size() < limit) {
                    if (line.empty()) continue;
                    std::string pr, pid;
                    json_get_string(line, "prompt", pr);
                    json_get_string(line, "id", pid);
                    prompts.push_back({pid, pr});
                }
            }
            std::ostringstream oj;
            oj << "{\"mode\":\"diag\",\"ckpt\":\"" << jesc(ckpt) << "\",\"max_new\":" << dmax << ",\"temp\":" << dtemp
               << ",\"top_k\":" << dtopk << ",\"ref_state\":" << rj.str() << ",\"prompts\":[\n";
            for (size_t pi = 0; pi < prompts.size(); ++pi) {
                const std::string& pid = prompts[pi].first;
                const std::string& prompt = prompts[pi].second;
                auto prompt_ids = tok.encode(prompt);
                int plen = (int)prompt_ids.size();
                gen->reset_state(b, *sx);
                std::vector<int32_t> cur_buf(S, 1);
                int cur_fill = 0;
                size_t n_commit = (plen >= 1) ? ((((size_t)plen - 1) / (size_t)S) * (size_t)S) : 0;
                std::vector<std::vector<float>> ar_states;
                std::ostringstream csj;
                csj << "[";
                int cs_n = 0;
                std::vector<float> prev_state;
                auto on_commit = [&](const char* where, int gen_so_far) {
                    auto h = read_state();
                    StStat ss = stat_of(h, prev_state.empty() ? nullptr : &prev_state);
                    prev_state = h;
                    ar_states.push_back(h);
                    auto pick = [&](const std::string& k) -> double {
                        if (k == "norm") return ss.norm; if (k == "mean") return ss.mean; if (k == "std") return ss.stdv;
                        if (k == "maxabs") return ss.maxabs; if (k == "delta_l2") return ss.delta_l2;
                        if (k == "delta_rel") return ss.delta_rel; return ss.cos_prev;
                    };
                    (void)pick; (void)where; (void)gen_so_far;
                    if (cs_n) csj << ",";
                    csj << "{\"chunk\":" << cs_n << ",\"gen_so_far\":" << gen_so_far << ",\"norm\":" << ss.norm
                        << ",\"mean\":" << ss.mean << ",\"std\":" << ss.stdv << ",\"maxabs\":" << ss.maxabs
                        << ",\"delta_l2\":" << ss.delta_l2 << ",\"delta_rel\":" << ss.delta_rel << ",\"cos_prev\":" << ss.cos_prev << "}";
                    ++cs_n;
                };
                for (size_t off = 0; off < n_commit; off += S) {
                    std::vector<int32_t> cb(prompt_ids.begin() + off, prompt_ids.begin() + off + S);
                    gen->commit_chunk(b, *sx, cb);
                    NativeGenerator::clamp_state_norm(b, gen->H_s);
                    on_commit("prefill", 0);
                }
                for (size_t i = n_commit; i < (size_t)plen; ++i) cur_buf[(size_t)((int)i - (int)n_commit)] = prompt_ids[i];
                cur_fill = (int)((size_t)plen - n_commit);
                if (cur_fill == 0) cur_fill = 1;

                std::vector<int32_t> out_ids;
                std::vector<std::vector<float>> ar_logits;
                std::vector<char> seen(V, 0);
                std::ostringstream perj;
                perj << "[";
                auto t_ar0 = std::chrono::steady_clock::now();
                for (int t = 0; t < dmax; ++t) {
                    auto lg = gen->partial_chunk_logits(b, *sx, cur_buf, cur_fill);
                    NativeGenerator::apply_rep_penalty(lg, out_ids, V, NativeGenerator::rep_penalty_env(), NativeGenerator::rep_window_env());
                    DistStat ds = dist_stat(lg, seen);
                    int next_id = NativeGenerator::sample_topk(lg.data(), V, dtemp, dtopk, rng);
                    ar_logits.push_back(lg);
                    out_ids.push_back(next_id);
                    seen[next_id] = 1;
                    if (t) perj << ",";
                    perj << "{\"t\":" << t << ",\"next\":" << next_id << ",\"top1_p\":" << ds.top1_p
                         << ",\"top5_mass\":" << ds.top5_mass << ",\"entropy\":" << ds.entropy << ",\"p_eos\":" << ds.p_eos
                         << ",\"p_repeat\":" << ds.p_repeat << ",\"lmax\":" << ds.lmax << ",\"lmin\":" << ds.lmin << "}";
                    bool stop = (stop_tok >= 0 && next_id == stop_tok);
                    if (cur_fill >= S) {
                        gen->commit_chunk(b, *sx, cur_buf);
                        NativeGenerator::clamp_state_norm(b, gen->H_s);
                        on_commit("gen", t + 1);
                        std::fill(cur_buf.begin(), cur_buf.end(), 1);
                        cur_buf[0] = next_id;
                        cur_fill = 1;
                    } else {
                        cur_buf[cur_fill] = next_id;
                        cur_fill += 1;
                    }
                    if (stop) break;
                }
                perj << "]";
                csj << "]";
                double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ar0).count() / std::max(1, (int)out_ids.size());

                // ---- (B) teacher-forcing consistency over prompt + out_ids[:-1] ----
                gen->reset_state(b, *sx);
                std::vector<int32_t> seq_tf(prompt_ids.begin(), prompt_ids.end());
                seq_tf.insert(seq_tf.end(), out_ids.begin(), out_ids.end());
                if (!out_ids.empty()) seq_tf.pop_back();
                int n_tf = (int)seq_tf.size();
                int n_tf_chunks = (n_tf + S - 1) / S;
                double tf_logit_max_abs = 0, tf_logit_min_cos = 1.0; int tf_logit_cmp = 0;
                double tf_state_max_diff = 0, tf_state_min_cos = 1.0; int tf_state_cmp = 0;
                for (int c = 0; c < n_tf_chunks; ++c) {
                    std::vector<int32_t> cb(S, 1);
                    for (int s2 = 0; s2 < S; ++s2) { int idx = c * S + s2; if (idx < n_tf) cb[s2] = seq_tf[idx]; }
                    b->copy_h2d(gen->d_ids_cur, cb.data(), (size_t)S * 4);
                    Tensor ids_t(gen->d_ids_cur, DType::I32, {1, S}, false);
                    Tensor lg_t(gen->d_logits_out, DType::BF16, {1, S, V}, false);
                    sx->infer_chunk(ids_t, gen->H_s, gen->pos_s, gen->z_s, gen->act_s, gen->F_s, lg_t, *gen->scratch_arena, true);
                    auto all = bf16_ptr_to_host_float(b, gen->d_logits_out, (size_t)S * V);
                    for (int s2 = 0; s2 < S; ++s2) {
                        int abs_pos = c * S + s2;
                        int t = abs_pos - (plen - 1);
                        if (t < 0 || t >= (int)ar_logits.size()) continue;
                        const float* a = ar_logits[t].data();
                        const float* f = all.data() + (size_t)s2 * V;
                        double ma = 0, dot = 0, na = 0, nf = 0;
                        for (int v = 0; v < V; ++v) {
                            double d = std::fabs((double)a[v] - (double)f[v]); if (d > ma) ma = d;
                            dot += (double)a[v] * (double)f[v]; na += (double)a[v] * (double)a[v]; nf += (double)f[v] * (double)f[v];
                        }
                        double cs = dot / (std::sqrt(na) * std::sqrt(nf) + 1e-12);
                        tf_logit_max_abs = std::max(tf_logit_max_abs, ma);
                        tf_logit_min_cos = std::min(tf_logit_min_cos, cs);
                        ++tf_logit_cmp;
                    }
                    if (c < (int)ar_states.size()) {
                        auto htf = read_state();
                        const auto& har = ar_states[c];
                        double ma = 0, dot = 0, na = 0, nf = 0;
                        for (size_t i = 0; i < htf.size(); ++i) {
                            double d = std::fabs((double)htf[i] - (double)har[i]); if (d > ma) ma = d;
                            dot += (double)htf[i] * (double)har[i]; na += (double)htf[i] * (double)htf[i]; nf += (double)har[i] * (double)har[i];
                        }
                        double cs = dot / (std::sqrt(na) * std::sqrt(nf) + 1e-12);
                        tf_state_max_diff = std::max(tf_state_max_diff, ma);
                        tf_state_min_cos = std::min(tf_state_min_cos, cs);
                        ++tf_state_cmp;
                    }
                }
                auto gen_full = tok.decode(out_ids, true);
                if (pi) oj << ",\n";
                oj << "{\"id\":\"" << jesc(pid) << "\",\"prompt\":\"" << jesc(prompt) << "\",\"n_prompt_tokens\":" << plen
                   << ",\"gen_text\":\"" << jesc(gen_full) << "\",\"gen_token_ids\":[";
                for (size_t i = 0; i < out_ids.size(); ++i) { if (i) oj << ","; oj << out_ids[i]; }
                oj << "],\"decode_ms_per_tok\":" << dec_ms
                   << ",\"tf_consistency\":{\"n_logit_steps\":" << tf_logit_cmp << ",\"logits_max_abs_diff\":" << tf_logit_max_abs
                   << ",\"logits_min_cos\":" << tf_logit_min_cos << ",\"n_state_checks\":" << tf_state_cmp
                   << ",\"state_max_abs_diff\":" << tf_state_max_diff << ",\"state_min_cos\":" << tf_state_min_cos << "}"
                   << ",\"chunk_state_stats\":" << csj.str()
                   << ",\"per_step\":" << perj.str() << "}";
                printf("[diag] prompt %zu/%zu plen=%d gen=%zu tf_logit_maxdiff=%.3e tf_state_maxdiff=%.3e\n",
                       pi + 1, prompts.size(), plen, out_ids.size(), tf_logit_max_abs, tf_state_max_diff);
                fflush(stdout);
            }
            oj << "\n]}\n";
            std::filesystem::create_directories(std::filesystem::path(out_json).parent_path());
            std::ofstream ojf(out_json, std::ios::trunc);
            ojf << oj.str();
            ojf.flush();
            printf("[diag] DONE -> %s\n", out_json.c_str());
            return 0;
        }

        fprintf(stderr, "Unknown infer mode: %s\n", mode.c_str());
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "[FATAL infer] %s\n", e.what());
        return 2;
    }
}

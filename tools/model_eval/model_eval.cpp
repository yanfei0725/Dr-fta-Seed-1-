// SXPL-4D Native C++20 Gate A/B/C/D + OOD + Ablation + Baseline Evaluation Executable.
// Zero Python in loops; NoGrad evaluation (gradients only in BPTT probe, cleared right after).
#include "../../tools/common/sxpl_tool_common.hpp"
#include "training/baselines.hpp"
#include <set>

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
    double gd(const std::string& k, double d) const { auto it = m.find(k); return it == m.end() ? d : std::stod(it->second); }
};

static std::string norm_text(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) o.push_back((char)c);
        else if (c >= 'A' && c <= 'Z') o.push_back((char)(c + 32));
        else if (c >= 0x80) o.push_back((char)c);
    }
    return o;
}

struct OodItem {
    std::string text, prompt_full, lang, ability, source_kind;
};

struct AccAgg {
    double ce_wsum = 0, tok_ok = 0, tok_cnt = 0;
    void add(double mean_ce, double mean_top1, double cnt) {
        if (cnt <= 0) return;
        ce_wsum += mean_ce * cnt;
        tok_ok += mean_top1 * cnt;
        tok_cnt += cnt;
    }
    double ce() const { return tok_cnt > 0 ? ce_wsum / tok_cnt : 0.0; }
    double top1() const { return tok_cnt > 0 ? tok_ok / tok_cnt : 0.0; }
};

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KVArgs args(argc, argv);
        HipBackend hip_b;
        Backend* b = &hip_b;
        hipSetDevice(hip_b.hip_device_id());

        ModelConfig mcfg;
        std::string ckpt = args.gs("ckpt", "");
        uint64_t seed = (uint64_t)std::stoull(args.gs("seed", "20261214"));
        std::string out_json = args.gs("out_json", "K:/SXPL4D/runs/gates_eval.json");
        std::string tag = args.gs("tag", "eval");
        bool is_base = (args.gs("model_kind", "sxpl") == "baseline");
        int n_chunks_eval = args.gi("n_chunks", 16);
        int S = mcfg.chunk_size;

        std::unique_ptr<SXPLModel> sx;
        std::unique_ptr<BaselineTransformer> bm;
        if (!is_base) {
            sx = std::make_unique<SXPLModel>();
            sx->init(b, mcfg, seed, true);
            sx->configure_arenas(1ULL << 30, 512ULL << 20, 4ULL << 30, 1ULL << 30);
            if (!ckpt.empty()) load_sxw(ckpt, b, sx->pool);
            sx->pool.refresh_bf16_shadows(b);
        } else {
            bm = std::make_unique<BaselineTransformer>();
            BaselineConfig bc;
            bm->init(b, bc, seed, true, 3072);
            if (!ckpt.empty()) {
                load_sxw(ckpt, b, bm->pool);
                bm->pool.refresh_bf16_shadows(b);
            }
        }

        Tokenizer tok;
        tok.load(args.gs("tokenizer", "K:/SXPL4D/tokenizer/sxpl_bpe.txt"));
        int end_id = -1;
        {
            auto eids = tok.encode("<end>");
            if (eids.size() == 1) end_id = eids[0];
        }

        int64_t param_count = is_base ? bm->pool.total_params() : sx->pool.total_params();
        std::vector<std::string> sections;
        DeviceBatch db;
        LossWeights lw_lm1{1.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        NativeDataLoader val_loader;
        bool has_val = false;
        std::string val_tsv = args.gs("val_tsv", "K:/SXPL4D/data/schedule_val.tsv");
        if (std::filesystem::exists(val_tsv)) {
            try { val_loader.load_schedule(val_tsv, n_chunks_eval * S, 1.0, seed + 777ULL); has_val = true; }
            catch (...) { has_val = false; }
        }

        auto draw_val_batch_sx = [&](int B, int nch, uint64_t rs, int fixed_entry = -1)
            -> std::pair<std::vector<int32_t>, std::vector<int32_t>> {
            int L = nch * S;
            size_t tot = (size_t)nch * B * S;
            std::vector<int32_t> t(tot, 1), l(tot, -1);
            std::mt19937_64 rr(rs);
            size_t ei = fixed_entry >= 0 ? (size_t)fixed_entry : (size_t)(rr() % val_loader.entries.size());
            if (ei >= val_loader.entries.size()) ei = 0;
            const auto& pb = *val_loader.entries[ei].pb;
            int64_t maxs = std::max<int64_t>(1, pb.n_tokens - L - 1);
            for (int br = 0; br < B; ++br) {
                int64_t st = (int64_t)(rr() % (uint64_t)maxs);
                for (int cc = 0; cc < nch; ++cc)
                    for (int s = 0; s < S; ++s) {
                        size_t pos = (size_t)cc * S + s;
                        size_t dst = ((size_t)cc * B + br) * S + s;
                        t[dst] = pb.tok[st + pos];
                        l[dst] = pb.tok[st + pos + 1];
                    }
            }
            return {t, l};
        };

        auto sx_eval_ce_top1 = [&](int B, int nch, const std::vector<int32_t>& t, const std::vector<int32_t>& l,
                                   double& out_top1, int64_t& out_count) -> double {
            db.ensure(b, B, nch, S);
            std::vector<int32_t> neg(t.size(), -1);
            db.upload(b, t, l, neg, neg);
            db.in.has_cons_pairs = false;
            auto eo = sx->eval_loss(db.in, lw_lm1);
            out_top1 = eo.top1_acc;
            out_count = eo.count_lm;
            return eo.loss_lm;
        };

        // ================= Val PPL (held-out source documents) =================
        {
            double lm_sum = 0, top_sum = 0; int cnt = 0;
            double mask_ce_sum = 0, mask_top_sum = 0; int mcnt = 0;
            if (has_val) {
                int nv = std::min((int)val_loader.entries.size(), args.gi("val_batches", 32));
                for (int i = 0; i < nv; ++i) {
                    int B = 8, nch = n_chunks_eval;
                    auto [t, l] = draw_val_batch_sx(B, nch, 100000 + i * 37ULL, i % (int)val_loader.entries.size());
                    double top1 = 0; int64_t ccnt = 0;
                    double ce = is_base ? 0.0 : sx_eval_ce_top1(B, nch, t, l, top1, ccnt);
                    if (is_base) {
                        BaselineBatch bb; bb.B = B; bb.L = nch * S;
                        size_t totb = (size_t)B * nch * S;
                        std::vector<int32_t> tb(totb), lb(totb);
                        for (int br = 0; br < B; ++br) for (int s = 0; s < nch * S; ++s) {
                            tb[(size_t)br * nch * S + s] = t[(size_t)(s / S) * B * S + (size_t)br * S + (s % S)];
                            lb[(size_t)br * nch * S + s] = l[(size_t)(s / S) * B * S + (size_t)br * S + (s % S)];
                        }
                        void *pt = b->malloc_raw(totb * 4), *pl = b->malloc_raw(totb * 4);
                        b->copy_h2d(pt, tb.data(), totb * 4); b->copy_h2d(pl, lb.data(), totb * 4);
                        bb.tokens_i32 = Tensor(pt, DType::I32, {B, nch * S}, false);
                        bb.targets_lm_i32 = Tensor(pl, DType::I32, {B, nch * S}, false);
                        auto eo = bm->eval_loss(bb);
                        ce = eo.loss_lm; top1 = eo.acc_lm_top1; ccnt = (int64_t)totb;
                        b->free_raw(pt); b->free_raw(pl);
                    }
                    lm_sum += ce; top_sum += top1; ++cnt;

                    // Masked token recovery on same sequences: replace 15% of non-special tokens with <mask>=4
                    if (!is_base) {
                        std::vector<int32_t> tm = t, lm(t.size(), -1);
                        std::mt19937_64 rm(7777 + i);
                        for (size_t k = 0; k < t.size(); ++k) {
                            if (t[k] >= 16 && (rm() % 1000) < 150) { tm[k] = 4; lm[k] = l[k]; }
                        }
                        double mtop = 0; int64_t mcount = 0;
                        double mce = sx_eval_ce_top1(B, nch, tm, lm, mtop, mcount);
                        if (mcount > 0) { mask_ce_sum += mce; mask_top_sum += mtop; ++mcnt; }
                    }
                }
            }
            double vce = cnt ? lm_sum / cnt : 0.0;
            std::ostringstream os;
            os << "\"val\": {\"n_batches\":" << cnt << ",\"val_lm_ce\":" << vce
               << ",\"val_ppl\":" << (vce < 50.0 ? std::exp(vce) : 1e21) << ",\"val_top1\":" << (cnt ? top_sum / cnt : 0.0)
               << ",\"masked_recover_ce_15pct\":" << (mcnt ? mask_ce_sum / mcnt : -1.0)
               << ",\"masked_recover_top1_15pct\":" << (mcnt ? mask_top_sum / mcnt : -1.0) << "}";
            sections.push_back(os.str());
            printf("[eval] Val PPL: ce=%.4f ppl=%.2f top1=%.4f (batches=%d) mask_recover_ce=%.4f top1=%.4f\n",
                   vce, vce < 50.0 ? std::exp(vce) : 0.0, cnt ? top_sum / cnt : 0.0, cnt,
                   mcnt ? mask_ce_sum / mcnt : -1.0, mcnt ? mask_top_sum / mcnt : -1.0);
        }

        // ================= Gate A: Non-collapse & embedding spectrum =================
        {
            printf("[eval] Gate A...\n");
            double cross_std_sum = 0, unit_err_sum = 0, min_den_glob = 1e9, grp_max_sum = 0, grp_mean_sum = 0;
            int n_rep = 8;
            if (!is_base) {
                for (int r = 0; r < n_rep; ++r) {
                    auto [t, l] = draw_val_batch_sx(4, 4, 9000 + r * 13, r % std::max(1, (int)val_loader.entries.size()));
                    db.ensure(b, 4, 4, S);
                    std::vector<int32_t> neg(t.size(), -1);
                    db.upload(b, t, l, neg, neg);
                    db.in.has_cons_pairs = false;
                    auto so = sx->train_step(db.in, stage_warmup(), 4, true, true);
                    cross_std_sum += so.cross_node_std;
                    unit_err_sum += so.mean_unit_norm_err;
                    min_den_glob = std::min(min_den_glob, so.min_den_rational);
                    grp_max_sum += so.hard_group_max_size;
                    grp_mean_sum += so.hard_group_mean_size;
                }
                sx->pool.zero_grads(b);
            }

            // Embedding spectrum via 384x384 subsampled covariance Jacobi eig (fast, deterministic, exact for submatrix)
            double emb_pr = 0.0, top10_share = 1.0;
            ParamTensor* emb_p = nullptr;
            TensorPool& pool = is_base ? bm->pool : sx->pool;
            for (auto* p : pool.params()) {
                if (p->shape.size() == 2 && (int)p->shape[0] == 24000) { emb_p = p; break; }
            }
            if (emb_p) {
                int D = (int)emb_p->shape[1];
                int subD = std::min(D, 384);
                std::vector<float> wf((size_t)emb_p->numel);
                b->copy_d2h(wf.data(), emb_p->w_f32, (size_t)emb_p->numel * 4);
                int V_emb = (int)emb_p->shape[0], M_samp = 4096;
                std::vector<double> g((size_t)subD * subD, 0.0), mean_v((size_t)subD, 0.0);
                for (int ri = 0; ri < M_samp; ++ri) {
                    const float* v = wf.data() + (size_t)(ri * V_emb / M_samp) * D;
                    for (int d = 0; d < subD; ++d) mean_v[d] += v[d];
                }
                for (int d = 0; d < subD; ++d) mean_v[d] /= M_samp;
                for (int ri = 0; ri < M_samp; ++ri) {
                    const float* v = wf.data() + (size_t)(ri * V_emb / M_samp) * D;
                    for (int i = 0; i < subD; ++i) {
                        double xi = (double)v[i] - mean_v[i];
                        double* row = g.data() + (size_t)i * subD;
                        for (int j = i; j < subD; ++j) row[j] += xi * ((double)v[j] - mean_v[j]);
                    }
                }
                for (int i = 0; i < subD; ++i) for (int j = 0; j < i; ++j) g[(size_t)i * subD + j] = g[(size_t)j * subD + i];
                std::vector<double> a = g;
                for (int sw = 0; sw < 30; ++sw) {
                    double offmax = 0;
                    for (int p_ = 0; p_ < subD; ++p_) for (int q_ = p_ + 1; q_ < subD; ++q_) {
                        double apq = std::abs(a[(size_t)p_ * subD + q_]);
                        if (apq > offmax) offmax = apq;
                        if (apq < 1e-12) continue;
                        double app = a[(size_t)p_ * subD + p_], aqq = a[(size_t)q_ * subD + q_];
                        double th = 0.5 * std::atan2(2.0 * apq, aqq - app);
                        double c = std::cos(th), s = std::sin(th);
                        for (int k = 0; k < subD; ++k) {
                            double akp = a[(size_t)k * subD + p_], akq = a[(size_t)k * subD + q_];
                            a[(size_t)k * subD + p_] = c * akp - s * akq;
                            a[(size_t)k * subD + q_] = s * akp + c * akq;
                        }
                        for (int k = 0; k < subD; ++k) {
                            double apk = a[(size_t)p_ * subD + k], aqk = a[(size_t)q_ * subD + k];
                            a[(size_t)p_ * subD + k] = c * apk - s * aqk;
                            a[(size_t)q_ * subD + k] = s * apk + c * aqk;
                        }
                    }
                    if (offmax < 1e-10) break;
                }
                std::vector<double> eig(subD);
                double sl = 0, sl2 = 0;
                for (int i = 0; i < subD; ++i) { eig[i] = std::max(0.0, a[(size_t)i * subD + i]); sl += eig[i]; sl2 += eig[i] * eig[i]; }
                if (sl2 > 0) emb_pr = (sl * sl) / sl2;
                std::sort(eig.begin(), eig.end(), std::greater<double>());
                double t10 = 0; for (int i = 0; i < std::min(10, subD); ++i) t10 += eig[i];
                top10_share = sl > 0 ? t10 / sl : 1.0;
            }

            bool pass_a = (is_base) || (min_den_glob > 0.0 && (cross_std_sum / n_rep) > 1e-3 && emb_pr > 5.0);
            std::ostringstream os;
            os << "\"gate_a\": {\"cross_node_std_mean\":" << (cross_std_sum / n_rep)
               << ",\"unit_norm_err_mean\":" << (unit_err_sum / n_rep)
               << ",\"min_den_rational_min\":" << (is_base ? -1.0 : min_den_glob)
               << ",\"hard_group_max_size_mean\":" << (grp_max_sum / n_rep)
               << ",\"hard_group_mean_size_mean\":" << (grp_mean_sum / n_rep)
               << ",\"embedding_sub384_participation_ratio\":" << emb_pr
               << ",\"embedding_top10_eig_share\":" << top10_share
               << ",\"noncollapse_pass\":" << (pass_a ? "true" : "false") << "}";
            sections.push_back(os.str());
            printf("[eval] Gate A: cross_std=%.4f min_den=%.4f emb_PR=%.2f top10_share=%.3f pass=%d\n",
                   cross_std_sum / n_rep, min_den_glob, emb_pr, top10_share, pass_a);
        }

        // ================= Gate B: bmm audit (token x token == 0 for SXPL) =================
        {
            printf("[eval] Gate B...\n");
            int tt_count = 0;
            std::map<std::string, int> shape_hist;
            if (!is_base) {
                int nch_b = 8;
                size_t tot = (size_t)nch_b * 4 * S;
                std::vector<int32_t> t(tot), l(tot, 25), r(tot, -1), a(tot, -1);
                std::mt19937_64 rr(1234);
                for (size_t i = 0; i < tot; ++i) t[i] = 16 + (int)(rr() % 23000);
                db.ensure(b, 4, nch_b, S);
                db.upload(b, t, l, r, a);
                db.in.has_cons_pairs = false;
                sx->train_step(db.in, stage_joint(), 4, true, true);
                sx->pool.zero_grads(b);
                for (auto& e : sx->last_bmm_log) {
                    char buf[64]; snprintf(buf, sizeof(buf), "k%lld_M%lld_N%lld", (long long)e[0], (long long)e[2], (long long)e[3]);
                    shape_hist[buf]++;
                    if (e[2] == S && e[3] == S) tt_count++;
                }
            } else {
                BaselineBatch bb; bb.B = 2; bb.L = 256;
                size_t totb = (size_t)bb.B * bb.L;
                std::vector<int32_t> tb(totb, 100), lb(totb, 101);
                void *pt = b->malloc_raw(totb * 4), *pl = b->malloc_raw(totb * 4);
                b->copy_h2d(pt, tb.data(), totb * 4); b->copy_h2d(pl, lb.data(), totb * 4);
                bb.tokens_i32 = Tensor(pt, DType::I32, {2, 256}, false);
                bb.targets_lm_i32 = Tensor(pl, DType::I32, {2, 256}, false);
                bm->train_step(bb, true);
                bm->pool.zero_grads(b);
                for (auto& e : bm->last_bmm_log) {
                    char buf[64]; snprintf(buf, sizeof(buf), "k%lld_M%lld_N%lld", (long long)e[0], (long long)e[2], (long long)e[3]);
                    shape_hist[buf]++;
                    if (e[2] == 256 && e[3] == 256) tt_count++;
                }
                b->free_raw(pt); b->free_raw(pl);
            }
            size_t st_bytes = is_base ? 0 : fixed_state_bytes_per_seq(*sx);
            double kv_bytes_2k = 2.0 * 2048.0 * (is_base ? bm->cfg.n_layers : 4) * 768.0 * 2.0;
            std::ostringstream os;
            os << "\"gate_b\": {\"token_by_token_bmm_count\":" << tt_count
               << ",\"token_by_token_bmm_zero_pass\":" << (is_base ? "true" : (tt_count == 0 ? "true" : "false"))
               << ",\"fixed_state_bytes_per_seq\":" << (long long)st_bytes
               << ",\"reference_4layer_kv_cache_bytes_at_2k\":" << (long long)kv_bytes_2k
               << ",\"bmm_shape_histogram\":{";
            bool first = true;
            for (auto& kv : shape_hist) {
                if (!first) os << ","; first = false;
                os << "\"" << kv.first << "\":" << kv.second;
            }
            os << "},\"note\":\"SXPL has token-node [B,32,128] and node-token [B,128,32] interactions for block-state aggregation and queries [B,32,128] token-to-node attention, NOT token x token self-attention. Zero KV cache.\"}";
            sections.push_back(os.str());
            printf("[eval] Gate B: token_x_token bmm count = %d (is_base=%d) fixed_state=%zu bytes\n", tt_count, is_base, st_bytes);
        }

        // ================= Gate C: Causality, long-range state sensitivity, BPTT credit assignment =================
        if (!is_base) {
            printf("[eval] Gate C...\n");
            int nch = 16, L = nch * S;
            auto [t_full, l_full] = draw_val_batch_sx(1, nch, 424242, 0);
            std::vector<int32_t> seq(L);
            for (int cc = 0; cc < nch; ++cc) for (int s = 0; s < S; ++s) seq[cc * S + s] = t_full[(size_t)cc * S + s];

            size_t n_out = (size_t)L * mcfg.vocab;
            void* d_lg0 = b->malloc_raw(n_out * 2);
            void* d_lg1 = b->malloc_raw(n_out * 2);
            Tensor lg0(d_lg0, DType::BF16, {L, mcfg.vocab}, false);
            Tensor lg1(d_lg1, DType::BF16, {L, mcfg.vocab}, false);
            db.ensure(b, 1, nch, S);
            std::vector<int32_t> neg(L, -1), r(L, -1), a(L, -1);
            db.upload(b, seq, neg, r, a); db.in.has_cons_pairs = false;
            sx->forward_logits_only(db.in, lg0, nullptr);
            int cut_chunk = 8;
            std::vector<int32_t> seq_mod = seq;
            std::mt19937_64 rmod(777);
            for (int i = cut_chunk * S; i < L; ++i) seq_mod[i] = 16 + (int)(rmod() % 23000);
            db.upload(b, seq_mod, neg, r, a);
            sx->forward_logits_only(db.in, lg1, nullptr);
            int n_check = cut_chunk * S;
            std::vector<uint16_t> raw0((size_t)n_check * mcfg.vocab), raw1((size_t)n_check * mcfg.vocab);
            b->copy_d2h(raw0.data(), d_lg0, raw0.size() * 2);
            b->copy_d2h(raw1.data(), d_lg1, raw1.size() * 2);
            double causal_max_diff = 0; int same_arg = 0;
            for (int s = 0; s < n_check; ++s) {
                int best0 = 0, best1 = 0; float bv0 = -1e30f, bv1 = -1e30f;
                for (int v = 0; v < mcfg.vocab; ++v) {
                    float f0 = bf16_to_float_u16(raw0[(size_t)s * mcfg.vocab + v]);
                    float f1 = bf16_to_float_u16(raw1[(size_t)s * mcfg.vocab + v]);
                    causal_max_diff = std::max(causal_max_diff, (double)std::abs(f0 - f1));
                    if (f0 > bv0) { bv0 = f0; best0 = v; }
                    if (f1 > bv1) { bv1 = f1; best1 = v; }
                }
                if (best0 == best1) ++same_arg;
            }
            double causal_argmax_same = (double)same_arg / n_check;
            b->free_raw(d_lg0); b->free_raw(d_lg1);

            // Partial chunk no-commit logits invariance vs full forward
            double infer_vs_full_max_diff = 0;
            {
                int nch_s = 3, L_s = nch_s * S;
                auto [ts, ls] = draw_val_batch_sx(1, nch_s, 55555, 1);
                std::vector<int32_t> seq_s(L_s);
                for (int cc = 0; cc < nch_s; ++cc) for (int s = 0; s < S; ++s) seq_s[cc * S + s] = ts[cc * S + s];
                size_t no = (size_t)L_s * mcfg.vocab;
                void* dl = b->malloc_raw(no * 2);
                Tensor lgt(dl, DType::BF16, {L_s, mcfg.vocab}, false);
                db.ensure(b, 1, nch_s, S);
                std::vector<int32_t> n2(L_s, -1), r2(L_s, -1), a2(L_s, -1);
                db.upload(b, seq_s, n2, r2, a2); db.in.has_cons_pairs = false;
                sx->forward_logits_only(db.in, lgt, nullptr);
                auto fullh = bf16_ptr_to_host_float(b, dl, no);
                b->free_raw(dl);
                Arena sar, scr;
                sar.init(64ULL << 20, false, b->hip_device_id());
                scr.init(3ULL << 30, false, b->hip_device_id());
                Tensor H, P, Z, A, F;
                sar.reset();
                sx->make_initial_state_tensors(1, sar, H, P, Z, A, F, mcfg.n_base);
                void *di = b->malloc_raw((size_t)S * 4), *dl2 = b->malloc_raw((size_t)S * mcfg.vocab * 2);
                Tensor idt(di, DType::I32, {1, S}, false), lgt2(dl2, DType::BF16, {1, S, mcfg.vocab}, false);
                for (int c = 0; c < nch_s - 1; ++c) {
                    std::vector<int32_t> cb(S);
                    for (int s = 0; s < S; ++s) cb[s] = seq_s[c * S + s];
                    b->copy_h2d(di, cb.data(), (size_t)S * 4);
                    sx->infer_chunk(idt, H, P, Z, A, F, lgt2, scr, true);
                }
                int cur_fill = 11;
                std::vector<int32_t> pbuf(S, 1);
                for (int s = 0; s < cur_fill; ++s) pbuf[s] = seq_s[(nch_s - 1) * S + s];
                b->copy_h2d(di, pbuf.data(), (size_t)S * 4);
                sx->infer_chunk(idt, H, P, Z, A, F, lgt2, scr, false);
                auto ph = bf16_ptr_to_host_float(b, dl2, (size_t)S * mcfg.vocab);
                int pos_idx = (nch_s - 1) * S + (cur_fill - 1);
                for (int v = 0; v < mcfg.vocab; ++v) {
                    infer_vs_full_max_diff = std::max(infer_vs_full_max_diff,
                        (double)std::abs(ph[(size_t)(cur_fill - 1) * mcfg.vocab + v] - fullh[(size_t)pos_idx * mcfg.vocab + v]));
                }
                b->free_raw(di); b->free_raw(dl2);
                sar.release(); scr.release();
            }

            // Long-range manifold state sensitivity at distances 64, 256, 1024, 2048 tokens
            auto measure_H_sens = [&](int distance_tokens) -> double {
                int n_ch_tot = distance_tokens / S + 3; // leaves >=2 chunks after perturbed chunk 1
                Arena stA, stB, scr;
                stA.init(64ULL << 20, false, b->hip_device_id());
                stB.init(64ULL << 20, false, b->hip_device_id());
                scr.init(2ULL << 30, false, b->hip_device_id());
                Tensor HA, posA, zA, actA, FA, HB, posB, zB, actB, FB;
                stA.reset(); sx->make_initial_state_tensors(1, stA, HA, posA, zA, actA, FA, mcfg.n_base);
                stB.reset(); sx->make_initial_state_tensors(1, stB, HB, posB, zB, actB, FB, mcfg.n_base);
                auto [ft, fl] = draw_val_batch_sx(1, n_ch_tot, 1234567 + distance_tokens, 2);
                std::vector<int32_t> seqA(n_ch_tot * S), seqB(n_ch_tot * S);
                for (int i = 0; i < n_ch_tot * S; ++i) seqA[i] = seqB[i] = ft[i % ft.size()];
                for (int i = S; i < 2 * S; ++i) {
                    seqA[i] = 16 + ((i * 13 + distance_tokens) % 20000);
                    seqB[i] = 16 + ((i * 97 + distance_tokens * 3) % 20000);
                }
                void *di = b->malloc_raw((size_t)S * 4), *dl = b->malloc_raw((size_t)S * mcfg.vocab * 2);
                Tensor idt(di, DType::I32, {1, S}, false), lgt(dl, DType::BF16, {1, S, mcfg.vocab}, false);
                for (int c = 0; c < n_ch_tot; ++c) {
                    std::vector<int32_t> cb(S);
                    for (int s = 0; s < S; ++s) cb[s] = seqA[c * S + s];
                    b->copy_h2d(di, cb.data(), (size_t)S * 4);
                    sx->infer_chunk(idt, HA, posA, zA, actA, FA, lgt, scr, true);
                    for (int s = 0; s < S; ++s) cb[s] = seqB[c * S + s];
                    b->copy_h2d(di, cb.data(), (size_t)S * 4);
                    sx->infer_chunk(idt, HB, posB, zB, actB, FB, lgt, scr, true);
                }
                b->synchronize();
                auto ha = bf16_ptr_to_host_float(b, HA.ptr, HA.numel());
                auto hb = bf16_ptr_to_host_float(b, HB.ptr, HB.numel());
                double num = 0, den = 0;
                for (size_t i = 0; i < ha.size(); ++i) { double d = ha[i] - hb[i]; num += d * d; den += hb[i] * hb[i]; }
                b->free_raw(di); b->free_raw(dl);
                stA.release(); stB.release(); scr.release();
                return den > 0 ? std::sqrt(num / den) : 0.0;
            };
            double s64 = measure_H_sens(64), s256 = measure_H_sens(256), s1024 = measure_H_sens(1024), s2048 = measure_H_sens(2048);

            // Cross-chunk gradient flow (exact full BPTT vs T-BPTT seg=4) cosine on gradients
            double grad_cos_full_vs_tbptt = 0.0, grad_norm_last_chunk = 0.0;
            {
                auto gvec = [&](int seg_c) -> std::vector<float> {
                    int Bb = 2, nch_g = 8;
                    size_t tot = (size_t)nch_g * Bb * S;
                    std::vector<int32_t> t(tot), l(tot, -1), r(tot, -1), a(tot, -1);
                    std::mt19937_64 rg(4242);
                    for (size_t i = 0; i < tot; ++i) t[i] = 16 + (int)(rg() % 23000);
                    for (int bi = 0; bi < Bb; ++bi)
                        for (int s = 0; s < S; ++s) {
                            size_t dst = ((size_t)(nch_g - 1) * Bb + bi) * S + s;
                            l[dst] = 16 + (int)((dst * 7919ULL) % 23000);
                        }
                    db.ensure(b, Bb, nch_g, S);
                    db.upload(b, t, l, r, a); db.in.has_cons_pairs = false;
                    sx->pool.zero_grads(b);
                    LossWeights lw{1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    sx->train_step(db.in, lw, seg_c, true, false);
                    std::vector<float> out;
                    for (auto* p : sx->pool.params()) {
                        int take = (int)std::min<int64_t>(p->numel, 2000);
                        auto g = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}));
                        for (int i = 0; i < take; ++i) out.push_back(g[(size_t)i * p->numel / take]);
                    }
                    sx->pool.zero_grads(b);
                    return out;
                };
                auto g_full = gvec(8), g_tb = gvec(4);
                double dot = 0, n1 = 0, n2 = 0;
                for (size_t i = 0; i < g_full.size(); ++i) { dot += (double)g_full[i] * g_tb[i]; n1 += (double)g_full[i] * g_full[i]; n2 += (double)g_tb[i] * g_tb[i]; }
                grad_norm_last_chunk = std::sqrt(n1);
                grad_cos_full_vs_tbptt = (n1 > 0 && n2 > 0) ? dot / std::sqrt(n1 * n2) : 0.0;
            }

            std::ostringstream os;
            os << "\"gate_c\": {\"causal_future_perturb_max_abs_diff\":" << causal_max_diff
               << ",\"causal_argmax_unchanged_frac\":" << causal_argmax_same
               << ",\"partial_chunk_no_commit_vs_full_max_abs_diff\":" << infer_vs_full_max_diff
               << ",\"state_sensitivity_rel_frob\": {\"dist_64_tok\":" << s64 << ",\"dist_256_tok\":" << s256
               << ",\"dist_1024_tok\":" << s1024 << ",\"dist_2048_tok\":" << s2048 << "}"
               << ",\"cross_chunk_grad_norm_last_chunk_only_loss\":" << grad_norm_last_chunk
               << ",\"bptt_full_vs_tbptt_seg4_grad_cosine\":" << grad_cos_full_vs_tbptt << "}";
            sections.push_back(os.str());
            printf("[eval] Gate C: causal_diff=%.6f argmax_same=%.4f partial_diff=%.5f | state_sens 64/256/1k/2k=%.4f/%.4f/%.4f/%.4f | grad_cos=%.4f\n",
                   causal_max_diff, causal_argmax_same, infer_vs_full_max_diff, s64, s256, s1024, s2048, grad_cos_full_vs_tbptt);
        }

        // ================= Checkpoint roundtrip & Manifold snapshot =================
        if (!is_base) {
            std::string tmp_sxw = out_json + ".roundtrip.sxw";
            save_sxw(tmp_sxw, b, sx->pool, mcfg, 0);
            SXPLModel m2;
            m2.init(b, mcfg, 999, false);
            m2.configure_arenas(64ULL << 20, 64ULL << 20, 256ULL << 20, 64ULL << 20);
            load_sxw(tmp_sxw, b, m2.pool);
            m2.pool.refresh_bf16_shadows(b);
            double max_diff = 0;
            for (auto* p1 : sx->pool.params()) {
                auto* q = m2.pool.find(p1->name);
                if (!q) { max_diff = 1e9; break; }
                auto a = b->to_host_vec<float>(Tensor(p1->w_f32, DType::F32, {p1->numel}));
                auto bb = b->to_host_vec<float>(Tensor(q->w_f32, DType::F32, {q->numel}));
                for (size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, (double)std::abs(a[i] - bb[i]));
            }
            m2.release();
            std::error_code ec; std::filesystem::remove(tmp_sxw, ec);

            std::string snap_path = args.gs("snapshot_json", out_json + ".manifold.json");
            auto [t, l] = draw_val_batch_sx(2, 4, 31337, 0);
            db.ensure(b, 2, 4, S);
            std::vector<int32_t> neg(t.size(), -1);
            db.upload(b, t, l, neg, neg); db.in.has_cons_pairs = false;
            sx->save_manifold_snapshot_json(db.in, snap_path);

            std::ostringstream os;
            os << "\"checkpoint_check\": {\"sxw_roundtrip_max_abs_diff\":" << max_diff
               << ",\"manifold_snapshot_json\":\"" << jesc(snap_path) << "\"}";
            sections.push_back(os.str());
            printf("[eval] .sxw roundtrip max diff = %.3g\n", max_diff);
        }

        // ================= CPU <-> HIP forward parity (SXPL) =================
        if (!is_base && args.gi("run_cpu_parity", 1) == 1) {
            try {
                Backend* cpu_b = BackendFactory::create(DeviceType::CPU);
                SXPLModel mcpu;
                mcpu.init(cpu_b, mcfg, 777, false);
                mcpu.configure_arenas(128ULL << 20, 64ULL << 20, 512ULL << 20, 128ULL << 20);
                load_sxw(args.gs("ckpt", ""), cpu_b, mcpu.pool);
                mcpu.pool.refresh_bf16_shadows(cpu_b);
                int nch_p = std::max(1, args.gi("cpu_parity_nch", 1)), Lp = nch_p * S;
                auto [t, l] = draw_val_batch_sx(1, nch_p, 8888, 0);
                std::vector<int32_t> seq(Lp);
                for (int cc = 0; cc < nch_p; ++cc) for (int s = 0; s < S; ++s) seq[cc * S + s] = t[cc * S + s];
                size_t no = (size_t)Lp * mcfg.vocab;
                void* d_gpu = b->malloc_raw(no * 2);
                Tensor lgg(d_gpu, DType::BF16, {Lp, mcfg.vocab}, false);
                db.ensure(b, 1, nch_p, S);
                std::vector<int32_t> neg(Lp, -1), r(Lp, -1), a(Lp, -1);
                db.upload(b, seq, neg, r, a); db.in.has_cons_pairs = false;
                sx->forward_logits_only(db.in, lgg, nullptr);
                auto gh = bf16_ptr_to_host_float(b, d_gpu, no);
                b->free_raw(d_gpu);

                DeviceBatch dbc;
                dbc.ensure(cpu_b, 1, nch_p, S);
                dbc.upload(cpu_b, seq, neg, r, a); dbc.in.has_cons_pairs = false;
                size_t cpu_bytes = no * (cpu_b->type() == DeviceType::CPU ? 4 : 2);
                // CPU backend may use BF16 or F32 storage for logits — forward_logits_only writes BF16 tensor by contract
                void* cpu_lg = cpu_b->malloc_raw(no * 2);
                Tensor lgc(cpu_lg, DType::BF16, {Lp, mcfg.vocab}, false);
                mcpu.forward_logits_only(dbc.in, lgc, nullptr);
                auto ch = bf16_ptr_to_host_float(cpu_b, cpu_lg, no);
                cpu_b->free_raw(cpu_lg);
                double max_d = 0, mean_d = 0;
                int arg_same = 0;
                for (int s = 0; s < Lp; ++s) {
                    int bg = 0, bc = 0; float vg = -1e30f, vc = -1e30f;
                    for (int v = 0; v < mcfg.vocab; ++v) {
                        double x = gh[(size_t)s * mcfg.vocab + v], y = ch[(size_t)s * mcfg.vocab + v];
                        double d = std::abs(x - y);
                        max_d = std::max(max_d, d); mean_d += d;
                        if (x > vg) { vg = (float)x; bg = v; }
                        if (y > vc) { vc = (float)y; bc = v; }
                    }
                    if (bg == bc) ++arg_same;
                }
                mean_d /= (double)no;
                dbc.release(cpu_b);
                mcpu.release();
                delete cpu_b;
                (void)cpu_bytes;
                std::ostringstream os;
                os << "\"cpu_hip_parity\": {\"max_abs_logit_diff\":" << max_d << ",\"mean_abs_logit_diff\":" << mean_d
                   << ",\"argmax_agreement_frac\":" << ((double)arg_same / Lp) << "}";
                sections.push_back(os.str());
                printf("[eval] CPU-HIP parity: max_diff=%.5f mean_diff=%.6f argmax_agree=%.4f\n", max_d, mean_d, (double)arg_same / Lp);
            } catch (const std::exception& ex) {
                std::ostringstream os;
                os << "\"cpu_hip_parity\": {\"error\":\"" << jesc(ex.what()) << "\"}";
                sections.push_back(os.str());
                printf("[eval] CPU-HIP parity skipped with error: %s\n", ex.what());
            }
        }

        // ================= Gate D: OASP / AGE work & zero-shot functional ablations =================
        if (!is_base) {
            printf("[eval] Gate D OASP / AGE work & timing ablations...\n");
            int Bb = 8, nch = n_chunks_eval;
            auto [t, l] = draw_val_batch_sx(Bb, nch, 202020, 3);
            std::vector<int32_t> neg(t.size(), -1);

            auto bench_cfg = [&](bool oasp_on, bool age_on, int steps) -> std::pair<double, double> {
                sx->oasp_enabled_cfg = oasp_on; sx->age_enabled_cfg = age_on;
                // warmup 2
                for (int w = 0; w < 2; ++w) {
                    db.ensure(b, Bb, nch, S);
                    db.upload(b, t, l, neg, neg); db.in.has_cons_pairs = false;
                    sx->train_step(db.in, stage_joint(), 4, true, false);
                    sx->pool.zero_grads(b);
                }
                b->synchronize();
                auto t0 = std::chrono::steady_clock::now();
                double rows_last = 0;
                for (int i = 0; i < steps; ++i) {
                    db.ensure(b, Bb, nch, S);
                    db.upload(b, t, l, neg, neg); db.in.has_cons_pairs = false;
                    auto so = sx->train_step(db.in, stage_joint(), 4, true, false);
                    sx->pool.zero_grads(b);
                    rows_last = oasp_on ? (double)sx->last_oasp_rows_shared : (double)sx->last_oasp_rows_baseline;
                    (void)so;
                }
                b->synchronize();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
                sx->oasp_enabled_cfg = true; sx->age_enabled_cfg = true;
                return {ms, rows_last};
            };
            auto [ms_oasp_on, rows_shared] = bench_cfg(true, true, 15);
            auto [ms_oasp_off, rows_off] = bench_cfg(false, true, 15);
            int64_t rows_base_model_val = sx->last_oasp_rows_baseline; // from last train_step
            auto [ms_age_on, dummy1] = bench_cfg(true, true, 15);
            auto [ms_age_off, dummy2] = bench_cfg(true, false, 15);

            // Active set coverage & turnover over 64 chunks with AGE on vs off (inference dynamics)
            auto active_dyn = [&](bool age_on) -> std::pair<double, double> {
                sx->age_enabled_cfg = age_on;
                Arena sar, scr;
                sar.init(64ULL << 20, false, b->hip_device_id());
                scr.init(2ULL << 30, false, b->hip_device_id());
                Tensor H, P, Z, A, F;
                sar.reset(); sx->make_initial_state_tensors(1, sar, H, P, Z, A, F, mcfg.n_base);
                void *di = b->malloc_raw((size_t)S * 4), *dl = b->malloc_raw((size_t)S * mcfg.vocab * 2);
                Tensor idt(di, DType::I32, {1, S}, false), lgt(dl, DType::BF16, {1, S, mcfg.vocab}, false);
                std::set<int> seen;
                std::vector<int32_t> prev, cur;
                double changed_frac = 0; int nch_tot = 64;
                for (int c = 0; c < nch_tot; ++c) {
                    std::vector<int32_t> cb(S);
                    for (int s = 0; s < S; ++s) cb[s] = 16 + ((c * 131 + s * 17) % 23000);
                    b->copy_h2d(di, cb.data(), (size_t)S * 4);
                    sx->infer_chunk(idt, H, P, Z, A, F, lgt, scr, true);
                    cur = b->to_host_vec<int32_t>(A);
                    for (int x : cur) seen.insert(x);
                    if (c > 0) {
                        int ch = 0;
                        for (size_t k = 0; k < cur.size() && k < prev.size(); ++k) if (cur[k] != prev[k]) ++ch;
                        changed_frac += (double)ch / (double)A.numel();
                    }
                    prev = cur;
                }
                b->free_raw(di); b->free_raw(dl);
                sar.release(); scr.release();
                sx->age_enabled_cfg = true;
                return {changed_frac / (nch_tot - 1), (double)seen.size() / (double)mcfg.n_base};
            };
            auto [turn_age_on, cov_age_on] = active_dyn(true);
            auto [turn_age_off, cov_age_off] = active_dyn(false);

            std::ostringstream os;
            os << "\"gate_d_ablations\": {\"oasp_operator_rows_shared\":"
               << (int64_t)sx->last_oasp_rows_shared
               << ",\"oasp_operator_rows_baseline\":"
               << (int64_t)sx->last_oasp_rows_baseline
               << ",\"oasp_rows_shared_from_run\":" << (long long)rows_shared
               << ",\"oasp_rows_off_from_run\":" << (long long)rows_off
               << ",\"oasp_fwd_bwd_step_ms_on\":" << ms_oasp_on << ",\"oasp_fwd_bwd_step_ms_off\":" << ms_oasp_off
               << ",\"age_fwd_bwd_step_ms_on\":" << ms_age_on << ",\"age_fwd_bwd_step_ms_off\":" << ms_age_off
               << ",\"age_active_turnover_per_chunk_on\":" << turn_age_on << ",\"age_active_turnover_per_chunk_off\":" << turn_age_off
               << ",\"age_distinct_nodes_covered_over_64_chunks_on\":" << cov_age_on
               << ",\"age_distinct_nodes_covered_over_64_chunks_off\":" << cov_age_off
               << ",\"active_nodes_A\":" << mcfg.active_nodes << ",\"total_nodes_N\":" << mcfg.n_base << "}";
            sections.push_back(os.str());
            printf("[eval] OASP rows shared vs off: %lld vs %lld | fwd_bwd ms on/off %.2f / %.2f | AGE turnover on/off %.4f/%.4f coverage %.3f/%.3f\n",
                   (long long)rows_shared, (long long)rows_off, ms_oasp_on, ms_oasp_off, turn_age_on, turn_age_off, cov_age_on, cov_age_off);

            // Save snapshot for OOD ablation block below
        }

        // ================= OOD Structured (teacher-forced answer CE/top1 + open-loop greedy) =================
        std::string ood_path = args.gs("ood_jsonl", "K:/SXPL4D/data/structured_gen/structured_ood.jsonl");
        if (std::filesystem::exists(ood_path) && !is_base) {
            printf("[eval] Loading strict OOD structured dataset: %s\n", ood_path.c_str());
            std::vector<OodItem> all_items;
            {
                std::ifstream f(ood_path);
                std::string line;
                while (std::getline(f, line)) {
                    if (line.empty()) continue;
                    OodItem it;
                    json_get_string(line, "text", it.text);
                    json_get_string(line, "prompt_full", it.prompt_full);
                    json_get_string(line, "lang", it.lang);
                    json_get_string(line, "ability", it.ability);
                    json_get_string(line, "source_kind", it.source_kind);
                    if (!it.prompt_full.empty() && it.text.size() >= it.prompt_full.size()) all_items.push_back(it);
                }
            }
            printf("[eval] OOD loaded items=%zu end_id=%d\n", all_items.size(), end_id);

            const std::vector<std::string> six_ab = {"time_change", "compose_multi", "conflict_detect", "long_range_ref", "merge_facts", "uncertain_missing"};
            const std::vector<std::string> four_src = {"program", "natural_extract", "manual", "real_kg"};
            int cap_cell = args.gi("ood_cap_per_cell", 300);

            // Deterministic reservoir / stride selection per (lang in {zh,en}, ability in six) so both languages and all abilities covered
            std::vector<OodItem> eval_items;
            for (const auto& lang : {std::string("zh"), std::string("en"), std::string("other")}) {
                for (const auto& ab : six_ab) {
                    std::vector<OodItem> pool_v;
                    for (auto& it : all_items) if (it.lang == lang && it.ability == ab) pool_v.push_back(it);
                    if (pool_v.empty()) continue;
                    int cap = (lang == "other") ? std::min(cap_cell, 60) : cap_cell;
                    int take = std::min((int)pool_v.size(), cap);
                    for (int k = 0; k < take; ++k) {
                        size_t idx = (size_t)((int64_t)k * pool_v.size() / take);
                        eval_items.push_back(pool_v[idx]);
                    }
                }
            }

            {
                // Pre-group items by ability/lang/source to evaluate each group cleanly with Bv-batched exact logits download of only target rows
                auto eval_set_exact = [&](const std::vector<int>& item_indices, double& out_ce, double& out_top1,
                                          double& out_seq_exact, int64_t& out_tok_cnt, int& out_seq_cnt) {
                    AccAgg ag;
                    long long seq_all_ok = 0;
                    int n = (int)item_indices.size();
                    const int Bv = 8;
                    for (int base = 0; base < n; base += Bv) {
                        int nb = std::min(Bv, n - base);
                        int max_nch = 2;
                        std::vector<std::vector<int32_t>> fl(nb);
                        std::vector<int> lcp(nb, 1);
                        for (int i = 0; i < nb; ++i) {
                            const auto& it = eval_items[item_indices[base + i]];
                            fl[i] = tok.encode(it.text);
                            auto pid = tok.encode(it.prompt_full);
                            int m = (int)std::min(fl[i].size(), pid.size()), k = 0;
                            while (k < m && fl[i][k] == pid[k]) ++k;
                            lcp[i] = std::max(1, k);
                            if (fl[i].size() > (size_t)(64 * S)) fl[i].resize(64 * S);
                            max_nch = std::max(max_nch, std::max(2, ((int)fl[i].size() + S - 1) / S));
                        }
                        size_t tot = (size_t)max_nch * Bv * S;
                        std::vector<int32_t> t(tot, 1), l(tot, -1), neg(tot, -1);
                        std::vector<std::vector<std::pair<int, int32_t>>> tpos(nb);
                        for (int i = 0; i < nb; ++i) {
                            int Lw = max_nch * S;
                            for (int p = 0; p < Lw - 1; ++p) {
                                int cc = p / S, s = p % S;
                                size_t dst = ((size_t)cc * Bv + i) * S + s;
                                t[dst] = (p < (int)fl[i].size()) ? fl[i][p] : 1;
                                if (p >= lcp[i] - 1 && (p + 1) < (int)fl[i].size() && fl[i][p + 1] >= 16) {
                                    l[dst] = fl[i][p + 1];
                                    tpos[i].push_back({(int)dst, fl[i][p + 1]});
                                }
                            }
                        }
                        db.ensure(b, Bv, max_nch, S);
                        db.upload(b, t, l, neg, neg); db.in.has_cons_pairs = false;
                        size_t lg_rows = (size_t)max_nch * Bv * S;
                        void* d_lg = b->malloc_raw(lg_rows * mcfg.vocab * 2);
                        Tensor lgt(d_lg, DType::BF16, {(int64_t)lg_rows, mcfg.vocab}, false);
                        sx->forward_logits_only(db.in, lgt, nullptr);
                        for (int i = 0; i < nb; ++i) {
                            int ok_tok = 0, tot_tok = 0, seq_ok = 1;
                            double row_ce_sum = 0;
                            for (auto [flat_dst, target] : tpos[i]) {
                                std::vector<uint16_t> row(mcfg.vocab);
                                b->copy_d2h(row.data(), (const uint8_t*)d_lg + (size_t)flat_dst * mcfg.vocab * 2, (size_t)mcfg.vocab * 2);
                                int best = 0; float bmx = -1e30f;
                                double sumexp = 0, tl = 0;
                                // stable logsumexp in float
                                float mx = bf16_to_float_u16(row[0]);
                                for (int v = 1; v < mcfg.vocab; ++v) { float fv = bf16_to_float_u16(row[v]); if (fv > mx) mx = fv; }
                                for (int v = 0; v < mcfg.vocab; ++v) {
                                    float fv = bf16_to_float_u16(row[v]);
                                    double e = std::exp((double)(fv - mx));
                                    sumexp += e;
                                    if (fv > bmx) { bmx = fv; best = v; }
                                }
                                (void)bmx;
                                tl = std::log(sumexp) + (double)mx - (double)bf16_to_float_u16(row[target]);
                                row_ce_sum += tl;
                                if (best == target) ++ok_tok; else seq_ok = 0;
                                ++tot_tok;
                            }
                            if (tot_tok > 0) {
                                ag.add(row_ce_sum / tot_tok, (double)ok_tok / tot_tok, tot_tok);
                                seq_all_ok += seq_ok;
                            }
                        }
                        b->free_raw(d_lg);
                    }
                    out_ce = ag.ce(); out_top1 = ag.top1(); out_tok_cnt = (int64_t)ag.tok_cnt;
                    out_seq_cnt = n;
                    out_seq_exact = n > 0 ? (double)seq_all_ok / n : 0.0;
                };

                // Build group indices
                std::map<std::string, std::vector<int>> ab_idx, src_idx, lang_idx;
                std::vector<int> all_idx;
                for (int i = 0; i < (int)eval_items.size(); ++i) {
                    all_idx.push_back(i);
                    ab_idx[eval_items[i].ability].push_back(i);
                    src_idx[eval_items[i].source_kind].push_back(i);
                    lang_idx[eval_items[i].lang].push_back(i);
                }

                auto run_full_tf_bundle = [&](bool oasp_on, bool age_on, std::string& json_out) {
                    sx->oasp_enabled_cfg = oasp_on; sx->age_enabled_cfg = age_on;
                    double ce, t1, seq_em; int64_t tcnt; int scnt;
                    eval_set_exact(all_idx, ce, t1, seq_em, tcnt, scnt);
                    std::ostringstream os;
                    os << "{\"oasp_enabled\":" << (oasp_on ? "true" : "false") << ",\"age_enabled\":" << (age_on ? "true" : "false")
                       << ",\"overall\": {\"answer_ce\":" << ce << ",\"answer_ppl\":" << (ce < 50 ? std::exp(ce) : 1e21)
                       << ",\"answer_token_top1\":" << t1 << ",\"answer_seq_exact_match_teacher_forced\":" << seq_em
                       << ",\"n_answer_tokens\":" << (long long)tcnt << ",\"n_samples\":" << scnt << "},\"by_ability\":{";
                    bool f1 = true;
                    for (const auto& ab : six_ab) {
                        if (!ab_idx.count(ab)) continue;
                        eval_set_exact(ab_idx[ab], ce, t1, seq_em, tcnt, scnt);
                        if (!f1) os << ","; f1 = false;
                        os << "\"" << ab << "\": {\"ce\":" << ce << ",\"token_top1\":" << t1 << ",\"seq_em_tf\":" << seq_em
                           << ",\"n_samples\":" << scnt << "}";
                    }
                    os << "},\"by_source\":{";
                    bool f2 = true;
                    for (const auto& src : four_src) {
                        if (!src_idx.count(src)) continue;
                        eval_set_exact(src_idx[src], ce, t1, seq_em, tcnt, scnt);
                        if (!f2) os << ","; f2 = false;
                        os << "\"" << src << "\": {\"ce\":" << ce << ",\"token_top1\":" << t1 << ",\"n_samples\":" << scnt << "}";
                    }
                    os << "},\"by_lang\":{";
                    bool f3 = true;
                    for (const auto& lg : {std::string("zh"), std::string("en"), std::string("other")}) {
                        if (!lang_idx.count(lg)) continue;
                        eval_set_exact(lang_idx[lg], ce, t1, seq_em, tcnt, scnt);
                        if (!f3) os << ","; f3 = false;
                        os << "\"" << lg << "\": {\"ce\":" << ce << ",\"token_top1\":" << t1 << ",\"n_samples\":" << scnt << "}";
                    }
                    os << "}}";
                    sx->oasp_enabled_cfg = true; sx->age_enabled_cfg = true;
                    json_out = os.str();
                };

                std::string tf_base_json;
                run_full_tf_bundle(true, true, tf_base_json);
                printf("[eval] OOD TF (baseline config on): done. OASP off / AGE off ablations running...\n");
                std::string tf_oasp_off_json, tf_age_off_json;
                run_full_tf_bundle(false, true, tf_oasp_off_json);
                run_full_tf_bundle(true, false, tf_age_off_json);

                std::ostringstream ood_tf_os;
                ood_tf_os << "\"ood_teacher_forced\": " << tf_base_json
                          << ",\"ood_ablation_oasp_off\": " << tf_oasp_off_json
                          << ",\"ood_ablation_age_off\": " << tf_age_off_json;
                sections.push_back(ood_tf_os.str());

                // Open-loop greedy generation on a representative subset per ability
                int gen_per_ab = args.gi("ood_gen_per_ability", 40);
                int max_new_gen = args.gi("ood_gen_max_new", 40);
                std::vector<int> gen_items;
                for (const auto& ab : six_ab) {
                    auto& v = ab_idx[ab];
                    std::vector<int> zh_v, en_v;
                    for (int idx : v) {
                        if (eval_items[idx].lang == "zh") zh_v.push_back(idx);
                        else if (eval_items[idx].lang == "en") en_v.push_back(idx);
                    }
                    int per_l = std::max(4, gen_per_ab / 2);
                    for (int k = 0; k < (int)zh_v.size() && k < per_l; ++k) gen_items.push_back(zh_v[(size_t)k * zh_v.size() / per_l]);
                    for (int k = 0; k < (int)en_v.size() && k < per_l; ++k) gen_items.push_back(en_v[(size_t)k * en_v.size() / per_l]);
                }

                NativeGenerator gen;
                gen.init(b, *sx);
                int em_cnt = 0, contain_cnt = 0;
                std::map<std::string, std::pair<int, int>> ab_em; // ability -> (em, total)
                std::vector<std::string> sample_examples;
                for (int idx : gen_items) {
                    const auto& it = eval_items[idx];
                    auto pid = tok.encode(it.prompt_full);
                    double pre_ms = 0, dec_ms = 0;
                    auto out_ids = gen.generate(b, *sx, pid, max_new_gen, 0.0, 1, nullptr, &dec_ms, nullptr, end_id);
                    std::string raw = tok.decode(out_ids, false);
                    // Cut raw at <end> if present
                    size_t epos = raw.find("<end>");
                    if (epos != std::string::npos) raw = raw.substr(0, epos);
                    // Ground-truth suffix after prompt_full
                    std::string gt = it.text.substr(it.prompt_full.size());
                    // Strip <ans> tag from both ends for comparison
                    auto strip_tags = [](std::string s) -> std::string {
                        size_t a = s.find("<ans>");
                        if (a != std::string::npos) s = s.substr(a + 5);
                        size_t e = s.find("<end>");
                        if (e != std::string::npos) s = s.substr(0, e);
                        while (!s.empty() && (s.front() == ' ' || s.front() == '\n' || s.front() == '\r')) s.erase(s.begin());
                        while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r')) s.pop_back();
                        return s;
                    };
                    std::string pred_c = norm_text(strip_tags(raw));
                    std::string gt_c = norm_text(strip_tags(gt));
                    bool is_em = (!gt_c.empty() && pred_c == gt_c);
                    bool is_cont = (!gt_c.empty() && pred_c.find(gt_c) != std::string::npos);
                    if (is_em) { ++em_cnt; ab_em[it.ability].first++; }
                    if (is_cont) ++contain_cnt;
                    ab_em[it.ability].second++;
                    if ((int)sample_examples.size() < 24) {
                        std::ostringstream ex;
                        ex << "{\"ability\":\"" << jesc(it.ability) << "\",\"source\":\"" << jesc(it.source_kind)
                           << "\",\"lang\":\"" << jesc(it.lang) << "\",\"gt\":\"" << jesc(strip_tags(gt))
                           << "\",\"pred_raw\":\"" << jesc(raw) << "\",\"em\":" << (is_em ? "true" : "false")
                           << ",\"contains\":" << (is_cont ? "true" : "false") << "}";
                        sample_examples.push_back(ex.str());
                    }
                }
                gen.release(b);

                std::ostringstream go;
                go << "\"ood_open_loop_greedy\": {\"n_samples\":" << gen_items.size()
                   << ",\"max_new_tokens\":" << max_new_gen << ",\"em_norm_exact_match\":" << (gen_items.empty() ? 0.0 : (double)em_cnt / gen_items.size())
                   << ",\"contains_answer_rate\":" << (gen_items.empty() ? 0.0 : (double)contain_cnt / gen_items.size())
                   << ",\"per_ability_em\":{";
                bool fa = true;
                for (auto& kv : ab_em) {
                    if (!fa) go << ","; fa = false;
                    go << "\"" << kv.first << "\": {\"em\":" << (kv.second.second ? (double)kv.second.first / kv.second.second : 0.0)
                       << ",\"n\":" << kv.second.second << "}";
                }
                go << "},\"examples\":[";
                for (size_t i = 0; i < sample_examples.size(); ++i) { if (i) go << ","; go << sample_examples[i]; }
                go << "]}";
                sections.push_back(go.str());
                printf("[eval] OOD open-loop greedy: n=%d EM=%.4f Contains=%.4f\n",
                       (int)gen_items.size(), gen_items.empty() ? 0.0 : (double)em_cnt / gen_items.size(),
                       gen_items.empty() ? 0.0 : (double)contain_cnt / gen_items.size());
            }
        }

        // ================= 7-class AST relation head accuracy on held-out structured val =================
        if (!is_base && has_val) {
            int ast_entry = -1;
            for (size_t i = 0; i < val_loader.entries.size(); ++i) if (val_loader.entries[i].c == 6) { ast_entry = (int)i; break; }
            if (ast_entry >= 0) {
                int Bb = 16, nch = n_chunks_eval;
                size_t tot = (size_t)nch * Bb * S;
                double top_sum = 0, bal_sum = 0, maj_sum = 0; int nb_val = 8;
                int64_t tot_labeled = 0;
                std::vector<int64_t> conf_all(49, 0);
                const auto& pb = *val_loader.entries[ast_entry].pb;
                for (int rep = 0; rep < nb_val; ++rep) {
                    std::vector<int32_t> t(tot, 1), l(tot, -1), r(tot, -1), a(tot, -1);
                    std::mt19937_64 rr(60000 + rep);
                    int64_t maxs = std::max<int64_t>(1, pb.n_tokens - nch * S - 1);
                    for (int br = 0; br < Bb; ++br) {
                        int64_t st = (int64_t)(rr() % (uint64_t)maxs);
                        for (int cc = 0; cc < nch; ++cc) for (int s = 0; s < S; ++s) {
                            size_t pos = (size_t)cc * S + s, dst = ((size_t)cc * Bb + br) * S + s;
                            t[dst] = pb.tok[st + pos]; l[dst] = pb.tok[st + pos + 1];
                            if (pb.ast) { uint8_t av = pb.ast[st + pos]; a[dst] = (av == 255) ? -1 : (int32_t)av; }
                        }
                    }
                    db.ensure(b, Bb, nch, S);
                    db.upload(b, t, l, r, a); db.in.has_cons_pairs = false;
                    int64_t rcnt = 0; double rbal = 0, rmaj = 0; std::vector<int64_t> rconf;
                    double rtop = sx->eval_relation_top1(db.in, a, &rcnt, &rbal, &rmaj, &rconf);
                    top_sum += rtop; bal_sum += rbal; maj_sum += rmaj; tot_labeled += rcnt;
                    if (rconf.size() == 49) for (int ci = 0; ci < 49; ++ci) conf_all[ci] += rconf[ci];
                }
                std::ostringstream os;
                os << "\"ast_relation_7class\": {\"val_top1\":" << (top_sum / nb_val)
                   << ",\"val_balanced_acc\":" << (bal_sum / nb_val)
                   << ",\"val_majority_baseline\":" << (maj_sum / nb_val)
                   << ",\"confusion_7x7_gold_by_pred\":[";
                for (int ci = 0; ci < 49; ++ci) { if (ci) os << ","; os << conf_all[ci]; }
                os << "],\"labeled_positions_per_8batches\":" << (long long)tot_labeled
                   << ",\"class_ids_note\":\"0=实体关联,1=属性,2=因果,3=时间,4=条件,5=从属,6=矛盾\"}";
                sections.push_back(os.str());
                printf("[eval] AST 7-class val top1 = %.4f (balanced=%.4f majority_baseline=%.4f)\n", top_sum / nb_val, bal_sum / nb_val, maj_sum / nb_val);
            }
        }

        // ================= Training throughput & BLAPO timing & Speed by context length =================
        if (args.gi("skip_speed_bench", 0) == 0) {
            printf("[eval] Training & inference speed benchmark...\n");
            double bwd_train_ms = 0, tok_per_s_train = 0, blapo_ms = 0;
            if (!is_base) {
                int Bb = 16, nch = 16, seg = 4;
                auto [t, l] = draw_val_batch_sx(Bb, nch, 99991, 0);
                std::vector<int32_t> neg(t.size(), -1);
                db.ensure(b, Bb, nch, S);
                // BLAPO setup for speed timing
                BlapoOptimizer opt;
                build_blapo_for_pool(opt, sx->pool, 0);
                auto do_step = [&]() {
                    sx->pool.zero_grads(b);
                    db.upload(b, t, l, neg, neg); db.in.has_cons_pairs = false;
                    sx->train_step(db.in, stage_joint(), seg, true, false);
                    opt.step();
                    sx->pool.refresh_bf16_shadows(b);
                    b->synchronize();
                };
                for (int w = 0; w < 4; ++w) do_step();
                int steps = 25;
                auto t0 = std::chrono::steady_clock::now();
                double tb_sum = 0;
                for (int i = 0; i < steps; ++i) {
                    auto tb0 = std::chrono::steady_clock::now();
                    do_step();
                    auto tb1 = std::chrono::steady_clock::now();
                    tb_sum += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                }
                bwd_train_ms = tb_sum / steps;
                tok_per_s_train = (double)(Bb * nch * S) / (bwd_train_ms / 1000.0);
                // standalone BLAPO step on existing grads (timing)
                for (int w = 0; w < 3; ++w) { opt.step(); b->synchronize(); }
                auto b0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 30; ++i) { opt.step(); b->synchronize(); }
                auto b1 = std::chrono::steady_clock::now();
                blapo_ms = std::chrono::duration<double, std::milli>(b1 - b0).count() / 30.0;
            } else {
                // baseline train step speed at B=16, L=512
                int Bb = 8, L = 512;
                size_t totb = (size_t)Bb * L;
                std::vector<int32_t> tb(totb, 100), lb(totb, 101);
                void *pt = b->malloc_raw(totb * 4), *pl = b->malloc_raw(totb * 4);
                b->copy_h2d(pt, tb.data(), totb * 4); b->copy_h2d(pl, lb.data(), totb * 4);
                BaselineBatch bb; bb.B = Bb; bb.L = L;
                bb.tokens_i32 = Tensor(pt, DType::I32, {Bb, L}, false);
                bb.targets_lm_i32 = Tensor(pl, DType::I32, {Bb, L}, false);
                BlapoOptimizer opt;
                build_blapo_for_pool(opt, bm->pool, 0);
                for (int w = 0; w < 3; ++w) { bm->pool.zero_grads(b); bm->train_step(bb, true); opt.step(); bm->pool.refresh_bf16_shadows(b); b->synchronize(); }
                auto t0 = std::chrono::steady_clock::now();
                int steps = 15;
                for (int i = 0; i < steps; ++i) {
                    bm->pool.zero_grads(b); bm->train_step(bb, true); opt.step(); bm->pool.refresh_bf16_shadows(b);
                }
                b->synchronize();
                auto t1 = std::chrono::steady_clock::now();
                bwd_train_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
                tok_per_s_train = (double)(Bb * L) / (bwd_train_ms / 1000.0);
                b->free_raw(pt); b->free_raw(pl);
            }

            // Inference prefill/decode latency at L=512 and L=2048
            std::ostringstream speed_os;
            speed_os << "\"speed\": {\"train_step_ms_including_blapo_at_L512\": " << bwd_train_ms
                     << ",\"train_tokens_per_s_L512\": " << tok_per_s_train
                     << ",\"blapo_step_only_ms\": " << blapo_ms << ",\"infer_latency\": [";
            if (!is_base) {
                NativeGenerator gen;
                gen.init(b, *sx);
                std::vector<int> cls = {512, 2048};
                for (size_t ci = 0; ci < cls.size(); ++ci) {
                    int L = cls[ci];
                    int nch = L / S;
                    std::vector<int32_t> chunk(S, 100);
                    double pre_sum = 0, dec_sum = 0; int reps = 20;
                    for (int r = 0; r < reps; ++r) {
                        auto t0 = std::chrono::steady_clock::now();
                        gen.reset_state(b, *sx);
                        for (int c = 0; c < nch; ++c) gen.commit_chunk(b, *sx, chunk);
                        b->synchronize();
                        auto t1 = std::chrono::steady_clock::now();
                        std::vector<int32_t> part(S, 1); part[0] = 123;
                        auto ta = std::chrono::steady_clock::now();
                        for (int k = 0; k < 16; ++k) {
                            auto lg = gen.partial_chunk_logits(b, *sx, part, 1);
                            (void)NativeGenerator::argmax_logits(lg.data(), mcfg.vocab);
                        }
                        b->synchronize();
                        auto tb = std::chrono::steady_clock::now();
                        if (r >= 5) {
                            pre_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                            dec_sum += std::chrono::duration<double, std::milli>(tb - ta).count() / 16.0;
                        }
                    }
                    if (ci) speed_os << ",";
                    int nmeas = reps - 5;
                    speed_os << "{\"context_len\":" << L << ",\"prefill_ms\":" << pre_sum / nmeas
                             << ",\"decode_ms_per_tok_partial_chunk\":" << dec_sum / nmeas << "}";
                }
                gen.release(b);
            } else {
                std::vector<int> cls = {512, 2048};
                for (size_t ci = 0; ci < cls.size(); ++ci) {
                    int L = cls[ci];
                    size_t lgb = (size_t)L * bm->cfg.vocab * 2;
                    void* dp = b->malloc_raw((size_t)L * 4), *dlg = b->malloc_raw(lgb);
                    std::vector<int32_t> ids(L, 100);
                    b->copy_h2d(dp, ids.data(), (size_t)L * 4);
                    Tensor lgt(dlg, DType::BF16, {L, bm->cfg.vocab}, false);
                    BaselineBatch bb; bb.B = 1; bb.L = L;
                    bb.tokens_i32 = Tensor(dp, DType::I32, {1, L}, false);
                    double sum = 0; int reps = 15;
                    for (int r = 0; r < reps; ++r) {
                        auto t0 = std::chrono::steady_clock::now();
                        bm->forward_logits(bb, lgt);
                        auto t1 = std::chrono::steady_clock::now();
                        if (r >= 3) sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    }
                    b->free_raw(dp); b->free_raw(dlg);
                    if (ci) speed_os << ",";
                    speed_os << "{\"context_len\":" << L << ",\"prefill_ms_full_self_attn\":" << sum / (reps - 3) << "}";
                }
            }
            speed_os << "]}";
            sections.push_back(speed_os.str());
            printf("[eval] Train speed: step_ms=%.2f tok/s=%.0f blapo_only_ms=%.2f\n", bwd_train_ms, tok_per_s_train, blapo_ms);
        }

        // Write complete valid JSON in one shot
        std::ofstream jf(out_json, std::ios::trunc);
        jf << "{\n  \"meta\": {\"tag\":\"" << jesc(tag) << "\",\"ckpt\":\"" << jesc(ckpt)
           << "\",\"model_kind\":\"" << (is_base ? "baseline" : "sxpl") << "\",\"params\":" << param_count
           << ",\"param_budget\":64000000,\"param_budget_ok\":" << (param_count <= 64000000 ? "true" : "false")
           << ",\"N\":" << mcfg.n_base << ",\"Ds\":" << mcfg.state_width
           << ",\"A\":" << mcfg.active_nodes << ",\"V\":" << mcfg.vocab << ",\"S\":" << mcfg.chunk_size
           << ",\"BLAPO_version\":25261214,\"generated_unix\":" << (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count() << "},\n";
        for (size_t i = 0; i < sections.size(); ++i) {
            jf << "  " << sections[i] << (i + 1 < sections.size() ? ",\n" : "\n");
        }
        jf << "}\n";
        jf.close();
        printf("[EVAL DONE] Complete valid JSON written to %s\n", out_json.c_str());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[FATAL eval] %s\n", e.what());
        fflush(stderr);
        return 2;
    }
}

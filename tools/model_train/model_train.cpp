// SXPL-4D Native C++20 Trainer + Batch/Seg Throughput Sweep + LR Grid Scan.
// BLAPO ONLY (for both SXPL-4D and standard self-attention baseline). Zero Python in loop.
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
    std::string gs(const std::string& k, const std::string& d) const {
        auto it = m.find(k); return it == m.end() ? d : it->second;
    }
    int gi(const std::string& k, int d) const {
        auto it = m.find(k); return it == m.end() ? d : std::stoi(it->second);
    }
    long long gll(const std::string& k, long long d) const {
        auto it = m.find(k); return it == m.end() ? d : std::stoll(it->second);
    }
    float gf(const std::string& k, float d) const {
        auto it = m.find(k); return it == m.end() ? d : std::stof(it->second);
    }
    double gd(const std::string& k, double d) const {
        auto it = m.find(k); return it == m.end() ? d : std::stod(it->second);
    }
};

struct MicroStats {
    double loss_lm = 0, loss_ast = 0, loss_recover = 0, loss_cons = 0, loss_stable = 0, loss_route = 0, loss_cfd = 0, loss_total = 0, top1 = 0;
    double fwd_ms = 0, bwd_ms = 0, step_ms = 0;
    double min_den = 1e9, unit_err = 0, cross_std = 0;
    int64_t tokens = 0;
    int64_t cnt_lm = 0, cnt_ast = 0, cnt_rec = 0;
    int cons_pairs_used = 0;
    int64_t peak_oa = 0, peak_og = 0, peak_ia = 0, peak_ig = 0;
    bool finite = true;
};

struct Engine {
    HipBackend hip_b;
    Backend* b = &hip_b;
    ModelConfig mcfg;
    std::unique_ptr<SXPLModel> sx;
    std::unique_ptr<BaselineTransformer> bm;
    TensorPool* pool = nullptr;
    std::unique_ptr<BlapoOptimizer> opt;
    bool is_base = false;
    DeviceBatch db;
    bool overfit_fixed = false;
    int fix_bucket_idx = -1, bucket_persist_n = 1, bucket_hold_left = 0;
    size_t bucket_hold_idx = 0;
    int cons_rows_cli = 0;            // E0: total rows devoted to CONS pairs in a cons-bearing batch (0 = auto B/4)
    bool has_lw_override = false;    // CLI LossWeights override (train stream only; validation still uses warmup)
    LossWeights lw_override;
    const NativeDataLoader* train_loader_ref = nullptr;
    std::vector<int32_t> fx_t, fx_l, fx_r, fx_a;
    bool fx_has = false;
    size_t fx_n = 0;
    struct BaseDev {
        void *pt = nullptr, *pl = nullptr; size_t cap = 0;
        BaselineBatch bb;
        void ensure(Backend* bb_, int B, int L) {
            size_t n = (size_t)B * L;
            if (n > cap || !pt) {
                if (pt) { bb_->free_raw(pt); bb_->free_raw(pl); }
                pt = bb_->malloc_raw(n * 4); pl = bb_->malloc_raw(n * 4); cap = n;
            }
            bb.B = B; bb.L = L;
            bb.tokens_i32 = Tensor(pt, DType::I32, {B, L}, false);
            bb.targets_lm_i32 = Tensor(pl, DType::I32, {B, L}, false);
        }
        void upload(Backend* bb_, const std::vector<int32_t>& t, const std::vector<int32_t>& l) {
            size_t n = (size_t)bb.B * bb.L;
            bb_->copy_h2d(pt, t.data(), n * 4); bb_->copy_h2d(pl, l.data(), n * 4);
        }
    } bdev;

    void init(const KVArgs& args) {
        is_base = (args.gs("model_kind", "sxpl") == "baseline");
        uint64_t seed = (uint64_t)args.gll("seed", 20261214);
        if (!is_base) {
            sx = std::make_unique<SXPLModel>();
            sx->init(b, mcfg, seed, true);
            sx->configure_arenas(1ULL << 30, 512ULL << 20, 4ULL << 30, 1ULL << 30);
            pool = &sx->pool;
        } else {
            bm = std::make_unique<BaselineTransformer>();
            BaselineConfig bc;
            bm->init(b, bc, seed, true, 2048);
            pool = &bm->pool;
        }
        std::string init_sxw = args.gs("init_sxw", "");
        if (!init_sxw.empty()) {
            pool->zero_grads(b);
            load_sxw(init_sxw, b, *pool);
            pool->refresh_bf16_shadows(b);
            printf("[engine] Loaded initial weights: %s\n", init_sxw.c_str());
        }
        g_blapo_state_pool = pool;
        opt = std::make_unique<BlapoOptimizer>();
        build_blapo_for_pool(*opt, *pool, args.gi("blapo_diag_on", 0));
        printf("[engine] Initialized (%s) params=%lld (%.3fM), BLAPO version=%d (expected %d)\n",
               is_base ? "baseline_self_attn" : "sxpl4d", (long long)pool->total_params(),
               pool->total_params() / 1e6, opt->version(), BlapoOptimizer::kExpectedVersion);
    }

    // E4 CFD: synthetic counterfactual pair pool (A/B differ only in the fact sentence and answer token).
    bool cfd_on = false;
    bool cfd_data_on = false;
    float cfd_weight = 0.0f;
    int cfd_ans_pos = 0;
    std::vector<std::vector<uint16_t>> cfd_A, cfd_B;
    std::vector<int> cfd_ans;
    void init_cfd(const KVArgs& args, int n_chunks) {
        cfd_on = args.gi("cfd", 0) != 0;
        cfd_data_on = args.gi("cfd_data", 0) != 0 || cfd_on;
        if (!cfd_data_on) return;
        cfd_weight = args.gf("cfd_weight", 0.1f);
        Tokenizer tok; tok.load(args.gs("cfd_bpe", "K:/SXPL4D/tokenizer/sxpl_bpe.txt"));
        int S = mcfg.chunk_size, L = n_chunks * S;
        cfd_ans_pos = L - 1;
        std::vector<std::string> fillers = {
            "背景资料：本次记录用于说明城市与人员的居住信息，以下条目按顺序排列，每条均包含姓名、时间与地点三个字段，供后续核对使用。\n",
            "说明：以下材料为归档记录，内容涉及人员登记、地点变更及时间顺序，请按条目逐项阅读并保留关键字段。\n",
            "备注：档案编号与登记日期见封面，正文仅列示与居住地址相关的事实条目，其他信息不作为本题依据。\n",
            "记录：本段文字用于提供足够的上下文长度，以便检验后续问题能否从先前叙述中检索到对应事实。\n",
            "附录：数值、日期与地点均已按统一格式录入，阅读时请注意区分不同姓名所对应的地点信息。\n"
        };
        std::vector<std::vector<uint16_t>> ftoks;
        for (auto& s : fillers) ftoks.push_back(tok.encode_u16(s));
        std::vector<std::string> cities = {"北京","上海","广州","深圳","成都","杭州","南京","武汉","西安","重庆","天津","苏州"};
        std::vector<int> city_ids;
        for (auto& c : cities) { auto v = tok.encode_u16(c); if (v.size() == 1) city_ids.push_back((int)v[0]); }
        if (city_ids.size() < 2) throw std::runtime_error("E4 CFD: fewer than 2 single-token cities");
        std::vector<std::string> names = {"小明","小红","小刚","小丽","小强","小芳","小军","小敏","小亮","小雪"};
        std::mt19937_64 rng(20261214);
        int npairs = args.gi("cfd_pairs", 96);
        for (int k = 0; k < npairs; ++k) {
            int ia = (int)(rng() % city_ids.size()), ib = (int)(rng() % city_ids.size());
            if (ib == ia) ib = (ib + 1) % (int)city_ids.size();
            std::string cA = cities[ia], cB = cities[ib];
            int idA = city_ids[ia], idB = city_ids[ib];
            std::string n1 = names[rng() % names.size()], n2 = names[rng() % names.size()];
            if (n2 == n1) n2 = names[(rng() + 1) % names.size()];
            std::string cD = cities[rng() % cities.size()];
            int tmpl = (int)(rng() % 4);
            std::string pre_s, suf_s;
            if (tmpl == 0) { pre_s = n1 + "住在"; suf_s = "。\n问：" + n1 + "住在哪里？"; }
            else if (tmpl == 1) { pre_s = n1 + "住在"; suf_s = "。" + n2 + "住在" + cD + "。\n问：" + n1 + "住在哪里？"; }
            else if (tmpl == 2) { pre_s = n1 + "的住处是"; suf_s = "。\n问：" + n1 + "的住处在哪个城市？"; }
            else { pre_s = "记录显示，" + n1 + "目前居住在"; suf_s = "，而" + n2 + "居住在" + cD + "。\n问：" + n1 + "居住在哪里？"; }
            auto tp = tok.encode_u16(pre_s), ts = tok.encode_u16(suf_s);
            auto make_fact_toks = [&](int cid) {
                std::vector<uint16_t> v = tp; v.push_back((uint16_t)cid); v.insert(v.end(), ts.begin(), ts.end()); return v;
            };
            std::vector<uint16_t> tailA = {6, 11, (uint16_t)idA}, tailB = {6, 11, (uint16_t)idB};
            auto fA = make_fact_toks(idA), fB = make_fact_toks(idB);
            int budget = L - 3 - (int)fA.size();
            std::vector<uint16_t> pre = {5}; // <u>
            auto append_fill = [&](int target) {
                while ((int)pre.size() < target) {
                    const auto& ft = ftoks[rng() % ftoks.size()];
                    size_t rem = (size_t)(target - (int)pre.size());
                    pre.insert(pre.end(), ft.begin(), ft.begin() + std::min(rem, ft.size()));
                }
            };
            // Vary fact position across full context (short-range to long-range retrieval)
            int fact_off = (int)(rng() % (uint64_t)std::max(1, budget - (int)pre.size()));
            append_fill(std::max<int>(1, fact_off));
            std::vector<uint16_t> fact_pre = pre;
            append_fill(budget);
            std::vector<uint16_t> pad = pre;
            pad.erase(pad.begin(), pad.begin() + (int)fact_pre.size());
            std::vector<uint16_t> sa = fact_pre, sb = fact_pre;
            sa.insert(sa.end(), fA.begin(), fA.end()); sb.insert(sb.end(), fB.begin(), fB.end());
            sa.insert(sa.end(), pad.begin(), pad.end()); sb.insert(sb.end(), pad.begin(), pad.end());
            sa.insert(sa.end(), tailA.begin(), tailA.end()); sb.insert(sb.end(), tailB.begin(), tailB.end());
            if ((int)sa.size() != L || (int)sb.size() != L) continue;
            cfd_A.push_back(std::move(sa)); cfd_B.push_back(std::move(sb));
            cfd_ans.push_back(idA);
        }
        printf("[cfd] init_cfd: pairs=%zu L=%d ans_pos=%d weight=%.3f cities=%zu\n",
               cfd_A.size(), L, cfd_ans_pos, cfd_weight, city_ids.size());
    }

    // Calibrated arena peak bytes per unit of (B * seg_chunks) — updated from real measured peaks after each step
    double pk_oa_u = 0, pk_og_u = 0, pk_ia_u = 0, pk_ig_u = 0, pk_ig_b = 0;

    void note_arena_peaks(int B, int seg_chunks, const MicroStats& ms) {
        double u = std::max(1.0, (double)B * seg_chunks);
        pk_oa_u = std::max(pk_oa_u, (double)ms.peak_oa / u);
        pk_og_u = std::max(pk_og_u, (double)ms.peak_og / u);
        pk_ia_u = std::max(pk_ia_u, (double)ms.peak_ia / u);
        pk_ig_u = std::max(pk_ig_u, (double)ms.peak_ig / u);
        pk_ig_b = std::max(pk_ig_b, (double)ms.peak_ig / std::max(1, B));
    }

    bool size_sx_arenas(int B, int seg_chunks, int n_chunks) {
        size_t free_b = 0, total_b = 0;
        hipMemGetInfo(&free_b, &total_b);
        if (is_base) {
            hipDeviceSynchronize();
            long long L = (long long)n_chunks * mcfg.chunk_size;
            size_t free_b2 = 0, tot_b2 = 0; hipMemGetInfo(&free_b2, &tot_b2);
            free_b = std::max(free_b, free_b2);
            double tokens = (double)B * L;
            double act_bytes = (tokens * 0.88 * 1048576.0) + 300.0 * 1048576.0 + (double)B * 12.0 * L * L * 8.0;
            double grad_bytes = (tokens * 0.98 * 1048576.0) + 300.0 * 1048576.0;
            size_t act_mb = (size_t)(act_bytes / 1048576.0), grad_mb = (size_t)(grad_bytes / 1048576.0);
            size_t budget_mb = std::min<size_t>((size_t)(free_b / 1048576.0) + 3072, (size_t)17600);
            printf("[arena-base] B=%d L=%lld free_b=%.2fGB act_mb=%zu grad_mb=%zu sum=%.2fGB budget=%.2fGB\n", B, L,
                   free_b / 1073741824.0, act_mb, grad_mb, (act_mb + grad_mb) / 1024.0, budget_mb / 1024.0);
            if ((act_mb + grad_mb) > budget_mb) return false;
            try {
                bm->set_arena_mb(act_mb, grad_mb);
            } catch (const std::exception& ex) {
                printf("[arena-base] set_arena_mb failed: %s\n", ex.what());
                hipGetLastError();
                return false;
            }
            return true;
        }
        sx->release_arenas();
        hipDeviceSynchronize();
        size_t free_b2 = 0;
        hipMemGetInfo(&free_b, &total_b);
        hipMemGetInfo(&free_b2, &total_b);
        free_b = std::max(free_b, free_b2);
        double u = std::max(1.0, (double)B * seg_chunks);
        // v2 DFR/CARM/UGD/align: first-step peaks measured ~17MB/u (outer_act) and ~11MB/u (outer_grad);
        // raise defaults so calibration never hits step-1 OOM.
        double e_oa = (pk_oa_u > 0 ? std::max(pk_oa_u, 20.0 * 1048576.0) : 20.0 * 1048576.0) * u * 1.12 + (64ULL << 20);
        // R7-STAGE1 + v2 DFR: +400MB headroom for Rank-64 LM-head adapter, +headroom for align/UGD/CARM grads.
        double e_og = (pk_og_u > 0 ? std::max(pk_og_u, 13.0 * 1048576.0) : 13.0 * 1048576.0) * u * 1.12 + (448ULL << 20);
        double e_ia = (pk_ia_u > 0 ? pk_ia_u : 22.5 * 1048576.0) * u * 1.12 + (96ULL << 20);
        double e_ig = (pk_ig_b > 0 ? pk_ig_b * 1.08 : 50.0 * 1048576.0) * (double)B + (96ULL << 20);
        size_t oa = (size_t)e_oa, og = (size_t)e_og, ia = (size_t)e_ia, ig = (size_t)e_ig;
        size_t sum_req = oa + og + ia + ig;
        double bud_gb = 16.5;
        if (const char* eb = getenv("SXPL_ARENA_BUDGET_GB")) bud_gb = atof(eb);
        size_t budget = (size_t)(std::min((double)free_b * 0.88, bud_gb * 1073741824.0));
        printf("[arena] u=%.0f free_b=%.2fGB req_total=%.2fGB budget=%.2fGB\n",
               u, free_b / 1073741824.0, sum_req / 1073741824.0, budget / 1073741824.0);
        if (sum_req > budget) return false;
        try {
            sx->configure_arenas(oa, og, ia, ig);
            return true;
        } catch (const std::exception& ex) {
            printf("[arena] configure_arenas failed: %s\n", ex.what());
            hipGetLastError();
            return false;
        }
    }

    MicroStats micro_step(NativeDataLoader& loader, const std::string& stage_lw, int B, int n_chunks, int seg_chunks,
                          double p_mask_base, bool allow_cons, float lw_scale, bool zero_grads, bool read_losses_flag = true,
                          bool eval_only = false) {
        MicroStats out;
        if (zero_grads) pool->zero_grads(b);

        bool is_train_stream = (train_loader_ref == &loader);
        LossWeights lw = (has_lw_override && is_train_stream) ? lw_override : stage_lw_by_name(stage_lw);
        int L_seq = n_chunks * mcfg.chunk_size;
        size_t entry_idx;
        if (loader.fixed_entry_idx >= 0 && loader.fixed_entry_idx < (int)loader.entries.size()) {
            entry_idx = (size_t)loader.fixed_entry_idx; // explicit caller override (run_val) always wins
        } else if (train_loader_ref == &loader && fix_bucket_idx >= 0 && fix_bucket_idx < (int)loader.entries.size()) {
            entry_idx = (size_t)fix_bucket_idx;
        } else if (train_loader_ref == &loader && bucket_persist_n > 1) {
            if (bucket_hold_left <= 0 || bucket_hold_idx >= loader.entries.size()) {
                bucket_hold_idx = loader.pick_bucket();
                bucket_hold_left = bucket_persist_n;
            }
            entry_idx = bucket_hold_idx;
            --bucket_hold_left;
        } else {
            entry_idx = loader.pick_bucket();
        }
        const auto& e = loader.entries[entry_idx];
        const PhysicalBucket& pb = *e.pb;
        int64_t max_start = pb.n_tokens - (int64_t)L_seq - 1;
        if (max_start < 1 || pb.tok == nullptr) {
            out.finite = false; // insufficient tokens in this bucket for a full sequence: skip safely
            return out;
        }
        // E0 (v0.2) AST/CONS coexistence: CONS no longer replaces the whole batch.
        // Only cons_rows rows (k = cons_rows/2 pairs: rows [0,k) paired with [B/2, B/2+k)) are filled from cons.u16;
        // all remaining rows are filled as normal LM/AST rows from pb.tok / pb.ast so AST labels stay supervised.
        int cons_rows = cons_rows_cli > 0 ? cons_rows_cli : std::max(2, B / 4);
        if (cons_rows % 2) ++cons_rows;
        if (cons_rows > B) cons_rows = B;
        int k_cons = cons_rows / 2;
        bool use_cons = !overfit_fixed && allow_cons && (lw.cons > 0.0f) && (pb.n_pairs >= 8) && (pb.cons != nullptr) && ((B % 2) == 0) && (L_seq <= 512) && (k_cons >= 1) && (k_cons <= B / 2);
        double sig_scale = (e.sigma == 0) ? (0.08 / 0.15) : ((e.sigma == 1) ? 1.0 : (0.22 / 0.15));
        float pm = (lw.recover > 0.0f) ? (float)(p_mask_base * sig_scale) : 0.0f;

        // Apply lw_scale (1/accum) and CLI overrides via mcfg-free global override map passed via loader? Pass overrides via static config:
        lw.lm *= lw_scale; lw.ast *= lw_scale; lw.cons *= lw_scale; lw.recover *= lw_scale; lw.stable *= lw_scale;

        auto t0 = std::chrono::steady_clock::now();
        if (is_base) {
            size_t tot = (size_t)B * L_seq;
            std::vector<int32_t> t(tot), l(tot);
            auto row_fill = [&](int br, const uint16_t* sp) {
                for (int s = 0; s < L_seq; ++s) {
                    size_t idx = (size_t)br * L_seq + s;
                    int32_t v = sp[s];
                    t[idx] = v; l[idx] = sp[s + 1];
                    if (pm > 0.0f && v >= 16) {
                        double u = (double)(loader.rng() % 1000000) / 1000000.0;
                        if (u < pm) t[idx] = 4;
                    }
                }
            };
            auto fill_base_normal = [&](int i) {
                int64_t st = max_start > 1 ? (int64_t)(loader.rng() % (uint64_t)max_start) : 0;
                row_fill(i, pb.tok + st);
            };
            if (use_cons) {
                for (int i = 0; i < k_cons; ++i) {
                    int64_t pi = (int64_t)(loader.rng() % (uint64_t)pb.n_pairs);
                    const uint16_t* pr = pb.cons + pi * (2 * 512);
                    row_fill(i, pr); row_fill(i + B / 2, pr + 512);
                }
                for (int i = k_cons; i < B / 2; ++i) fill_base_normal(i);
                for (int i = B / 2 + k_cons; i < B; ++i) fill_base_normal(i);
            } else {
                for (int i = 0; i < B; ++i) fill_base_normal(i);
            }
            if (overfit_fixed && fx_has && fx_n == tot) { t = fx_t; l = fx_l; }
            else if (overfit_fixed) { fx_t = t; fx_l = l; fx_n = tot; fx_has = true; }
            bdev.ensure(b, B, L_seq);
            bdev.upload(b, t, l);
            auto bo = bm->train_step(bdev.bb, read_losses_flag);
            if (lw_scale != 1.0f) {
                for (auto* p : pool->params()) {
                    Tensor gt(p->dw_f32, DType::F32, {p->numel});
                    b->scale(gt, lw_scale, gt);
                }
            }
            b->synchronize();
            auto t1 = std::chrono::steady_clock::now();
            out.loss_lm = bo.loss_lm; out.loss_total = bo.loss_lm; out.top1 = bo.acc_lm_top1;
            out.fwd_ms = bo.fwd_ms; out.bwd_ms = bo.bwd_ms;
            out.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out.tokens = B * L_seq;
            out.finite = std::isfinite(out.loss_lm) && std::isfinite(out.top1) && out.loss_lm < 1e4;
            return out;
        }

        db.ensure(b, B, n_chunks, mcfg.chunk_size);
        size_t tot = (size_t)n_chunks * B * mcfg.chunk_size;
        std::vector<int32_t> t(tot), l(tot), r(tot, -1), a(tot, -1);
        int S = mcfg.chunk_size;
        auto put_row = [&](int br, const uint16_t* sp, const uint8_t* ap) {
            for (int cc = 0; cc < n_chunks; ++cc)
                for (int s = 0; s < S; ++s) {
                    size_t pos = (size_t)cc * S + s;
                    size_t dst = ((size_t)cc * B + br) * S + s;
                    int32_t v = (int32_t)sp[pos];
                    t[dst] = v;
                    // In cons mode pr points to a 512-token half; avoid cross-sentence label at last position.
                    l[dst] = (use_cons && pos + 1 >= (size_t)L_seq) ? -1 : (int32_t)sp[pos + 1];
                    if (ap) { uint8_t av = ap[pos]; a[dst] = (av == 255) ? -1 : (int32_t)av; }
                    if (pm > 0.0f && v >= 16) {
                        double u = (double)(loader.rng() % 1000000) / 1000000.0;
                        if (u < pm) { t[dst] = 4; r[dst] = v; }
                    }
                }
        };
        auto fill_normal_row = [&](int i) {
            int64_t st = max_start > 1 ? (int64_t)(loader.rng() % (uint64_t)max_start) : 0;
            put_row(i, pb.tok + st, pb.ast ? (pb.ast + st) : nullptr);
        };
        if (use_cons) {
            for (int i = 0; i < k_cons; ++i) {
                int64_t pi = (int64_t)(loader.rng() % (uint64_t)pb.n_pairs);
                const uint16_t* pr = pb.cons + pi * (2 * 512);
                put_row(i, pr, nullptr); put_row(i + B / 2, pr + 512, nullptr);
            }
            // Remaining rows are normal LM/AST rows (AST labels preserved on structured buckets!)
            for (int i = k_cons; i < B / 2; ++i) fill_normal_row(i);
            for (int i = B / 2 + k_cons; i < B; ++i) fill_normal_row(i);
        } else {
            for (int i = 0; i < B; ++i) fill_normal_row(i);
        }
        if (overfit_fixed && fx_has && fx_n == tot) { t = fx_t; l = fx_l; r = fx_r; a = fx_a; }
        else if (overfit_fixed) { fx_t = t; fx_l = l; fx_r = r; fx_a = a; fx_n = tot; fx_has = true; }
        bool use_cfd = cfd_data_on && is_train_stream && !eval_only && (B % 2 == 0) && !cfd_A.empty() && (S == 32);
        if (use_cfd) {
            int P = B / 2;
            std::vector<int> pair_ids(P);
            for (int p = 0; p < P; ++p) {
                int pi = (int)(loader.rng() % cfd_A.size());
                pair_ids[p] = pi;
                const auto& sa = cfd_A[pi]; const auto& sb = cfd_B[pi];
                for (int cc = 0; cc < n_chunks; ++cc) for (int s = 0; s < S; ++s) {
                    int pos = cc * S + s;
                    size_t dA = ((size_t)cc * B + p) * S + s;
                    size_t dB = ((size_t)cc * B + p + P) * S + s;
                    t[dA] = sa[pos]; t[dB] = sb[pos];
                    l[dA] = (pos + 1 < L_seq) ? sa[pos + 1] : -1;
                    l[dB] = (pos + 1 < L_seq) ? sb[pos + 1] : -1;
                    r[dA] = -1; r[dB] = -1; a[dA] = -1; a[dB] = -1;
                }
                int cc = cfd_ans_pos / S, sl = cfd_ans_pos % S;
                if (cc < n_chunks) {
                    l[((size_t)cc * B + p) * S + sl] = sa[cfd_ans_pos];
                    l[((size_t)cc * B + p + P) * S + sl] = sb[cfd_ans_pos];
                }
            }
        }
        db.upload(b, t, l, r, a);
        db.in.has_cons_pairs = use_cons;
        db.in.cons_pairs = use_cons ? k_cons : 0;
        db.in.cfd_pairs = use_cfd ? B / 2 : 0;
        db.in.cfd_chunk = use_cfd ? cfd_ans_pos / S : -1;
        db.in.cfd_slot = use_cfd ? cfd_ans_pos % S : -1;
        if (use_cfd) lw.cfd = cfd_weight * lw_scale;
        StepOutput tr;
        if (eval_only) tr = sx->eval_loss(db.in, lw);   // v0.3: val no longer runs backward (faster val)
        else tr = sx->train_step(db.in, lw, seg_chunks, read_losses_flag, false);
        b->synchronize();
        auto t1 = std::chrono::steady_clock::now();
        out.loss_lm = tr.loss_lm; out.loss_ast = tr.loss_ast; out.loss_recover = tr.loss_recover;
        out.loss_cons = tr.loss_cons; out.loss_stable = tr.loss_stable; out.loss_route = tr.loss_route; out.loss_cfd = tr.loss_cfd; out.loss_total = tr.loss_total;
        out.top1 = tr.top1_acc; out.fwd_ms = tr.forward_ms; out.bwd_ms = tr.backward_ms;
        out.cnt_lm = tr.count_lm; out.cnt_ast = tr.count_ast; out.cnt_rec = tr.count_rec;
        out.cons_pairs_used = use_cons ? k_cons : 0;
        out.min_den = tr.min_den_rational; out.unit_err = tr.mean_unit_norm_err; out.cross_std = tr.cross_node_std;
        out.peak_oa = (int64_t)tr.peak_outer_act; out.peak_og = (int64_t)tr.peak_outer_grad;
        out.peak_ia = (int64_t)tr.peak_inner_act; out.peak_ig = (int64_t)tr.peak_inner_grad;
        note_arena_peaks(B, seg_chunks, out);
        out.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.tokens = (int64_t)B * L_seq;
        out.finite = std::isfinite(out.loss_lm) && std::isfinite(out.loss_total) && std::isfinite(out.loss_ast) && std::isfinite(out.loss_cfd) && out.loss_total < 1e5;
        return out;
    }

    void apply_opt(const std::vector<float>& lrs) {
        opt->set_lr(lrs);
        opt->step();
        pool->refresh_bf16_shadows(b);
        b->synchronize();
    }
};

static std::vector<float> make_lr_vec(float base_lr, float lr_emb, float lr_prop, float lr_mat, float lr_ro, float lr_norm,
                                      float lr_ast, float scale) {
    return {std::max(0.0f, lr_emb * scale), std::max(0.0f, lr_prop * scale), std::max(0.0f, lr_mat * scale),
            std::max(0.0f, lr_ro * scale), std::max(0.0f, lr_norm * scale), std::max(0.0f, lr_ast * scale)};
}
static void touch_unused_base_lr(float x) { (void)x; }

// N3/N4: full TrainingState + atomic checkpoint transaction (manifest-paired model/optimizer/state).
struct TrainingState {
    uint64_t global_step = 0, tokens_trained = 0, nan_skips = 0, speed_alert_count = 0;
    uint64_t loader_total_batches = 0;
    int bucket_hold_left = 0;
    size_t bucket_hold_idx = 0;
    NativeDataLoader::LoaderState loader;
    uint64_t config_hash = 0, schedule_hash = 0;
};
static uint64_t n4_fnv(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data; uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t n4_file_hash(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    uint64_t h = 1469598103934665603ull; char buf[65536];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) { h ^= n4_fnv(buf, (size_t)f.gcount()); h *= 1099511628211ull; }
    return h;
}
static bool n4_move_replace(const std::string& src, const std::string& dst) {
    std::wstring ws(src.begin(), src.end()), wd(dst.begin(), dst.end());
    return MoveFileExW(ws.c_str(), wd.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}
static void save_training_state(const std::string& path, const TrainingState& ts) {
    std::ostringstream os(std::ios::binary);
    auto wr = [&](const void* p, size_t n) { os.write(reinterpret_cast<const char*>(p), (std::streamsize)n); };
    wr(&ts.global_step, 8); wr(&ts.tokens_trained, 8); wr(&ts.nan_skips, 8); wr(&ts.speed_alert_count, 8);
    wr(&ts.loader_total_batches, 8); wr(&ts.bucket_hold_left, 4); wr(&ts.bucket_hold_idx, 8);
    wr(&ts.config_hash, 8); wr(&ts.schedule_hash, 8);
    uint64_t n = ts.loader.rng_state.size(); wr(&n, 8); wr(ts.loader.rng_state.data(), (size_t)n);
    n = ts.loader.deficit.size(); wr(&n, 8); wr(ts.loader.deficit.data(), (size_t)(n * 8));
    n = ts.loader.bucket_draw_counts.size(); wr(&n, 8); wr(ts.loader.bucket_draw_counts.data(), (size_t)(n * 8));
    std::string body = os.str();
    uint64_t crc = n4_fnv(body.data(), body.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    char magic[8] = {'S','X','P','L','T','R','N','1'};
    f.write(magic, 8); f.write(body.data(), (std::streamsize)body.size());
    f.write(reinterpret_cast<const char*>(&crc), 8);
}
static bool load_training_state(const std::string& path, TrainingState& ts) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamoff sz = f.tellg(); if (sz < 24) return false;
    f.seekg(0, std::ios::beg);
    char magic[8]; f.read(magic, 8);
    if (std::memcmp(magic, "SXPLTRN1", 8) != 0) return false;
    std::vector<char> body((size_t)(sz - 16));
    f.read(body.data(), (std::streamoff)body.size());
    uint64_t crc = 0; f.read(reinterpret_cast<char*>(&crc), 8);
    if (n4_fnv(body.data(), body.size()) != crc) throw std::runtime_error("TrainingState checksum mismatch");
    size_t o = 0;
    auto rd = [&](void* p, size_t n) { if (o + n > body.size()) throw std::runtime_error("TrainingState truncated"); std::memcpy(p, body.data() + o, n); o += n; };
    rd(&ts.global_step, 8); rd(&ts.tokens_trained, 8); rd(&ts.nan_skips, 8); rd(&ts.speed_alert_count, 8);
    rd(&ts.loader_total_batches, 8); rd(&ts.bucket_hold_left, 4); rd(&ts.bucket_hold_idx, 8);
    rd(&ts.config_hash, 8); rd(&ts.schedule_hash, 8);
    uint64_t n = 0; rd(&n, 8); ts.loader.rng_state.resize((size_t)n); rd(ts.loader.rng_state.data(), (size_t)n);
    rd(&n, 8); ts.loader.deficit.resize((size_t)n); rd(ts.loader.deficit.data(), (size_t)(n * 8));
    rd(&n, 8); ts.loader.bucket_draw_counts.resize((size_t)n); rd(ts.loader.bucket_draw_counts.data(), (size_t)(n * 8));
    return true;
}
// Atomic transaction: write all artifacts into a temp dir, verify hashes, then move-replace into place.
static void commit_checkpoint(const std::string& dir, const std::string& tag, Engine& eng, const TrainingState& ts,
                              const std::string& sched_tsv) {
    std::string tmp = dir + "/.txn_" + tag;
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    std::string sxw = tmp + "/" + tag + ".sxw", blapo = tmp + "/" + tag + ".blapo", tstate = tmp + "/training_state.bin";
    save_sxw(sxw, eng.b, *eng.pool, eng.mcfg, ts.global_step);
    save_blapo_state(eng.opt->export_state(), blapo, BlapoOptimizer::kExpectedVersion, eng.pool);
    save_training_state(tstate, ts);
    uint64_t mh = n4_file_hash(sxw), oh = n4_file_hash(blapo), th = n4_file_hash(tstate);
    uint64_t sh = n4_file_hash(sched_tsv), ch = ts.config_hash;
    std::ofstream mf(tmp + "/manifest.json", std::ios::trunc);
    mf << "{\"checkpoint_id\":\"" << jesc(tag) << "\",\"global_step\":" << ts.global_step
       << ",\"model_hash\":\"" << std::hex << mh << "\""
       << ",\"optimizer_hash\":\"" << oh << "\""
       << ",\"training_state_hash\":\"" << th << "\""
       << ",\"config_hash\":\"" << ch << "\""
       << ",\"schedule_hash\":\"" << sh << std::dec << "\"}\n";
    mf.flush();
    mf.close();
    if (!mf || !std::filesystem::exists(sxw) || !std::filesystem::exists(blapo) || !std::filesystem::exists(tmp + "/manifest.json"))
        throw std::runtime_error("Checkpoint transaction write failed");
    auto publish = [&](const std::string& src, const std::string& dst) {
        if (!n4_move_replace(src, dst)) throw std::runtime_error("Checkpoint atomic publish failed: " + dst);
    };
    publish(sxw, dir + "/" + tag + ".sxw");
    publish(blapo, dir + "/" + tag + ".blapo");
    publish(tstate, dir + "/" + tag + ".training_state.bin");
    publish(tmp + "/manifest.json", dir + "/" + tag + ".json");
    if (tag != "latest" && tag != "final") {
        auto pub_latest = [&](const std::string& src) {
            std::string dst = dir + "/latest" + src.substr(src.find(tag) + tag.size());
            if (!n4_move_replace(src, dst)) throw std::runtime_error("Checkpoint latest publish failed: " + dst);
            std::filesystem::copy_file(dst, src, std::filesystem::copy_options::overwrite_existing);
        };
        pub_latest(dir + "/" + tag + ".sxw");
        pub_latest(dir + "/" + tag + ".blapo");
        pub_latest(dir + "/" + tag + ".training_state.bin");
        pub_latest(dir + "/" + tag + ".json");
    }
    std::filesystem::remove_all(tmp);
    printf("[CKPT-TXN] tag=%s step=%llu model=%016llx opt=%016llx state=%016llx\n",
           tag.c_str(), (unsigned long long)ts.global_step, (unsigned long long)mh,
           (unsigned long long)oh, (unsigned long long)th);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KVArgs args(argc, argv);
        std::string mode = args.gs("mode", "train");
        std::string out_dir = args.gs("out_dir", "K:/SXPL4D/runs/train");
        std::filesystem::create_directories(out_dir);

        Engine eng;
        eng.init(args);
        eng.cons_rows_cli = args.gi("cons_rows", 0);
        {
            LossWeights lwbase = stage_lw_by_name(args.gs("stage_lw", "joint"));
            bool any_lw = args.m.count("lw_lm") || args.m.count("lw_ast") || args.m.count("lw_cons") || args.m.count("lw_recover") || args.m.count("lw_stable") || args.m.count("lw_route") || args.m.count("lw_cfd");
            if (any_lw) {
                lwbase.lm = args.gf("lw_lm", lwbase.lm);
                lwbase.ast = args.gf("lw_ast", lwbase.ast);
                lwbase.cons = args.gf("lw_cons", lwbase.cons);
                lwbase.recover = args.gf("lw_recover", lwbase.recover);
                lwbase.stable = args.gf("lw_stable", lwbase.stable);
                lwbase.route = args.gf("lw_route", lwbase.route);
                lwbase.cfd = args.gf("lw_cfd", lwbase.cfd);
                eng.has_lw_override = true;
                eng.lw_override = lwbase;
                printf("[train] CLI LossWeights override (train stream only; val stays warmup): lm=%.4f ast=%.4f cons=%.4f recover=%.4f stable=%.4f route=%.4f cfd=%.4f\n",
                       lwbase.lm, lwbase.ast, lwbase.cons, lwbase.recover, lwbase.stable, lwbase.route, lwbase.cfd);
            }
            printf("[train] E0 AST/CONS coexistence: cons_rows=%s (0=auto B/4) allow_cons=%d\n",
                   args.m.count("cons_rows") ? args.gs("cons_rows", "0").c_str() : "auto", args.gi("allow_cons", 1));
        }
        eng.overfit_fixed = (args.gi("overfit_fixed", 0) != 0);
        eng.fix_bucket_idx = args.gi("fix_bucket", -1);
        eng.bucket_persist_n = std::max(1, args.gi("bucket_persist", 1));

        float base_lr = args.gf("lr", 0.05f);
        float lr_emb = args.gf("lr_emb", base_lr), lr_prop = args.gf("lr_prop", base_lr);
        float lr_mat = args.gf("lr_mat", base_lr), lr_ro = args.gf("lr_ro", base_lr), lr_norm = args.gf("lr_norm", base_lr);
        float lr_ast = args.gf("lr_ast", base_lr); // v0.2 P1-1: dedicated LR for AST relation head (gid=5)
        touch_unused_base_lr(base_lr);
        std::string sched = args.gs("sched_tsv", "K:/SXPL4D/data/schedule_train.tsv");
        double pmask = args.gd("p_mask", 0.15);

        // For train: allow CLI lw overrides cleanly by wrapping stage lw with explicit overrides via a small local helper
        // (pass stage name; Engine uses standard stage_* tables from sxpl4d_model.hpp which match design doc).

        if (mode == "sweep") {
            int sweep_steps = args.gi("sweep_steps", 8), warmup_steps = args.gi("sweep_warmup", 3);
            double sweep_max_u = args.gd("sweep_max_u", 320.0);
            std::string nch_custom = args.gs("NCH_list", "");
            std::vector<int> nch_list;
            if (!nch_custom.empty()) {
                std::stringstream ss(nch_custom); std::string it;
                while (std::getline(ss, it, ',')) if (!it.empty()) nch_list.push_back(std::stoi(it));
            } else {
                nch_list = {args.gi("L_seq", 512) / eng.mcfg.chunk_size};
            }
            std::vector<int> B_list = {8, 16, 32, 64, 128, 256};
            std::string b_custom = args.gs("B_list", "");
            if (!b_custom.empty()) {
                B_list.clear(); std::stringstream ss(b_custom); std::string it;
                while (std::getline(ss, it, ',')) if (!it.empty()) B_list.push_back(std::stoi(it));
            }
            std::vector<int> seg_list = {2, 4, 8, 16};
            std::string seg_custom = args.gs("seg_list", "");
            if (!seg_custom.empty()) {
                seg_list.clear(); std::stringstream ss(seg_custom); std::string it;
                while (std::getline(ss, it, ',')) if (!it.empty()) seg_list.push_back(std::stoi(it));
            }
            std::string sw_json = args.gs("out_json", "K:/SXPL4D/runs/sweep_results.json");
            std::ofstream jf(sw_json, std::ios::trunc);
            jf << "[\n";
            bool first_row = true;
            for (int n_chunks : nch_list) {
                if (n_chunks < 1) n_chunks = 1;
                NativeDataLoader loader;
                loader.load_schedule(sched, n_chunks * eng.mcfg.chunk_size, 1.0, (uint64_t)args.gll("seed", 20261214));
                for (int B : B_list) {
                    for (int sg : seg_list) {
                        if (sg > n_chunks) continue;
                        if ((double)B * (double)sg > sweep_max_u) continue;
                        bool ok = true;
                        std::string err;
                        double ms_sum = 0, fwd_sum = 0, bwd_sum = 0, lm_sum = 0, top1_sum = 0, blapo_sum = 0;
                        double pk_oa_mb = 0, pk_og_mb = 0, pk_ia_mb = 0, pk_ig_mb = 0;
                        int done = 0;
                        double used_gb = 0;
                        try {
                            if (!eng.size_sx_arenas(B, sg, n_chunks)) {
                                ok = false; err = "arena_configure_failed";
                            } else {
                                for (int it = 0; it < warmup_steps + sweep_steps; ++it) {
                                    // Strict wall-clock timing with explicit GPU sync at each boundary (no async queue illusion)
                                    eng.b->synchronize();
                                    auto ta0 = std::chrono::steady_clock::now();
                                    auto r = eng.micro_step(loader, "joint", B, n_chunks, sg, pmask, false, 1.0f, true, false);
                                    eng.b->synchronize();
                                    auto ta1 = std::chrono::steady_clock::now();
                                    eng.apply_opt(make_lr_vec(base_lr, lr_emb, lr_prop, lr_mat, lr_ro, lr_norm, lr_ast, 1.0f));
                                    eng.b->synchronize();
                                    auto ta2 = std::chrono::steady_clock::now();
                                    double step_total_ms = std::chrono::duration<double, std::milli>(ta2 - ta0).count();
                                    double fb_total_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                                    double bms = std::chrono::duration<double, std::milli>(ta2 - ta1).count();
                                    if (!r.finite && r.loss_lm > 1e6) { ok = false; err = "nonfinite_loss_flag"; break; }
                                    if (it >= warmup_steps) {
                                        ms_sum += step_total_ms; fwd_sum += r.fwd_ms; bwd_sum += fb_total_ms; blapo_sum += bms;
                                        pk_oa_mb = std::max(pk_oa_mb, r.peak_oa / 1048576.0);
                                        pk_og_mb = std::max(pk_og_mb, r.peak_og / 1048576.0);
                                        pk_ia_mb = std::max(pk_ia_mb, r.peak_ia / 1048576.0);
                                        pk_ig_mb = std::max(pk_ig_mb, r.peak_ig / 1048576.0);
                                        ++done;
                                    }
                                }
                                if (ok && done > 0) {
                                    // One untimed loss read pass purely for reporting lm/top1 health
                                    auto rr = eng.micro_step(loader, "joint", B, n_chunks, sg, pmask, false, 1.0f, true, true);
                                    lm_sum = rr.loss_lm; top1_sum = rr.top1;
                                }
                            }
                        } catch (const std::exception& ex) {
                            ok = false; err = ex.what();
                            hipGetLastError();
                        }
                        size_t free_b = 0, total_b = 0;
                        hipMemGetInfo(&free_b, &total_b);
                        used_gb = (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
                        if (!first_row) jf << ",\n";
                        first_row = false;
                        double avg_ms = done > 0 ? ms_sum / done : 0.0;
                        double tok_s = (done > 0 && avg_ms > 0) ? ((double)B * n_chunks * eng.mcfg.chunk_size / (avg_ms / 1000.0)) : 0.0;
                        jf << "  {\"model_kind\":\"" << (eng.is_base ? "baseline" : "sxpl") << "\",\"B\":" << B
                           << ",\"a\":1,\"n_chunks\":" << n_chunks << ",\"L_seq\":" << (n_chunks * eng.mcfg.chunk_size)
                           << ",\"seg_chunks\":" << sg << ",\"ok\":" << (ok && done > 0 ? "true" : "false")
                           << ",\"error\":\"" << jesc(err) << "\",\"step_ms\":" << avg_ms
                           << ",\"fwd_ms\":" << (done > 0 ? fwd_sum / done : 0)
                           << ",\"bwd_ms\":" << (done > 0 ? bwd_sum / done : 0)
                           << ",\"blapo_ms\":" << (done > 0 ? blapo_sum / done : 0)
                           << ",\"tokens_per_s\":" << tok_s << ",\"used_vram_gb\":" << used_gb
                           << ",\"peak_oa_mb\":" << pk_oa_mb << ",\"peak_og_mb\":" << pk_og_mb
                           << ",\"peak_ia_mb\":" << pk_ia_mb << ",\"peak_ig_mb\":" << pk_ig_mb
                           << ",\"loss_lm_probe\":" << lm_sum << ",\"top1_probe\":" << top1_sum << "}";
                        jf.flush();
                        printf("[sweep] nch=%-2d B=%-4d L=%-4d seg=%-2d -> ok=%d ms=%.2f (fwd %.1f bwd %.1f blapo %.2f) tok/s=%.0f VRAM=%.2fGB pk_ia=%.0fMB lm_probe=%.3f %s\n",
                               n_chunks, B, n_chunks * eng.mcfg.chunk_size, sg, (ok && done > 0), avg_ms,
                               done > 0 ? fwd_sum / done : 0, done > 0 ? bwd_sum / done : 0, done > 0 ? blapo_sum / done : 0,
                               tok_s, used_gb, pk_ia_mb, lm_sum, err.c_str());
                        if (!ok) {
                            try { eng.size_sx_arenas(std::min(B, 16), std::min(sg, 4), std::min(n_chunks, 8)); } catch (...) {}
                        }
                    }
                }
            }
            jf << "\n]\n";
            return 0;
        }

        if (mode == "lr_scan") {
            int B = args.gi("B", 16), n_chunks = args.gi("n_chunks", 16), seg_chunks = args.gi("seg_chunks", 4);
            int a_accum = std::max(1, args.gi("a", args.gi("accum", 1)));
            int scan_steps = args.gi("scan_steps", 150);
            int L_seq = n_chunks * eng.mcfg.chunk_size;
            eng.size_sx_arenas(B, seg_chunks, n_chunks);
            std::string snap_dir = out_dir + "/lr_snap";
            std::filesystem::create_directories(snap_dir);
            std::string snap_sxw = snap_dir + "/shared_init.sxw";
            save_sxw(snap_sxw, eng.b, *eng.pool, eng.mcfg, 0);

            std::string grid_s = args.gs("lr_grid", "0.005,0.01,0.02,0.03,0.05,0.08,0.12,0.2,0.3");
            std::vector<float> lrs;
            std::stringstream ss(grid_s); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) lrs.push_back(std::stof(item));
            std::string stage_lw = args.gs("stage_lw", "joint");
            std::string sw_json = args.gs("out_json", "K:/SXPL4D/runs/lr_scan_results.json");
            // Safety: only ONE BlapoOptimizer instance may exist at a time for BLAPO FFI global state
            eng.opt.reset();
            std::ofstream jf(sw_json, std::ios::trunc);
            jf << "[\n";
            bool first_row = true;
            double best_score = 1e18; float best_lr = lrs.empty() ? 0.05f : lrs[0];
            for (float lr : lrs) {
                load_sxw(snap_sxw, eng.b, *eng.pool);
                eng.pool->zero_grads(eng.b);
                eng.pool->refresh_bf16_shadows(eng.b);
                // Fresh BLAPO moments per LR trial for strictly fair comparison; destroy previous before new
                std::unique_ptr<BlapoOptimizer> fresh_opt_ptr = std::make_unique<BlapoOptimizer>();
                BlapoOptimizer& fresh_opt = *fresh_opt_ptr;
                build_blapo_for_pool(fresh_opt, *eng.pool, args.gi("blapo_diag_on", 0));
                NativeDataLoader loader;
                loader.load_schedule(sched, L_seq, 1.0, (uint64_t)args.gll("seed", 20261214)); // identical seed -> identical data stream!
                float emb_mult = args.gf("lr_emb_mult", 1.0f);
                std::vector<float> g_lrs = {lr * emb_mult, lr, lr, lr, lr};
                double first_lm = 0.0, sum_last = 0.0, top_last = 0.0, last_lm = 0.0, min_lm = 1e9;
                int n_last = 0, cnt_tail = 0, st_done = 0;
                bool diverged = false;
                auto t0 = std::chrono::steady_clock::now();
                for (int st = 1; st <= scan_steps; ++st) {
                    st_done = st;
                    eng.pool->zero_grads(eng.b);
                    double r_lm = 0.0, r_top = 0.0; bool r_fin = true;
                    for (int m = 0; m < a_accum; ++m) {
                        auto rm = eng.micro_step(loader, stage_lw, B, n_chunks, seg_chunks, pmask, true, 1.0f / (float)a_accum, false, true);
                        r_lm += rm.loss_lm / (double)a_accum;
                        r_top += rm.top1 / (double)a_accum;
                        if (!rm.finite) r_fin = false;
                    }
                    if (!r_fin || r_lm > 50.0 || (st > 5 && first_lm > 0.0 && r_lm > first_lm * 4.0 + 5.0)) {
                        diverged = true;
                    }
                    if (st == 1) first_lm = r_lm;
                    min_lm = std::min(min_lm, r_lm);
                    if (st > scan_steps - std::min(20, scan_steps)) { sum_last += r_lm; top_last += r_top; ++cnt_tail; }
                    last_lm = r_lm;
                    fresh_opt.set_lr(g_lrs);
                    fresh_opt.step();
                    eng.pool->refresh_bf16_shadows(eng.b);
                    eng.b->synchronize();
                    if (st % 10 == 0) {
                        printf("[lr_scan] progress lr=%.5f step=%d/%d lm=%.4f finite=%d\n", lr, st, scan_steps, r_lm, (int)r_fin);
                        fflush(stdout);
                    }
                    if (diverged) break;
                }
                auto t1 = std::chrono::steady_clock::now();
                double wall_s = std::chrono::duration<double, std::milli>(t1 - t0).count() / 1000.0;
                double avg_tail = cnt_tail > 0 ? sum_last / cnt_tail : 1e9;
                if (!first_row) jf << ",\n";
                first_row = false;
                jf << "  {\"lr\":" << lr << ",\"lr_emb\":" << (lr * emb_mult) << ",\"scan_steps_done\":" << st_done
                   << ",\"first_lm\":" << first_lm << ",\"last_lm\":" << last_lm << ",\"tail_mean_lm\":" << avg_tail
                   << ",\"min_lm\":" << (min_lm < 1e8 ? min_lm : 0.0)
                   << ",\"tail_top1\":" << (cnt_tail > 0 ? top_last / cnt_tail : 0.0)
                   << ",\"diverged\":" << (diverged ? "true" : "false") << ",\"wall_s\":" << wall_s << "}";
                jf.flush();
                printf("[lr_scan] lr=%.4f emb_lr=%.4f -> first_lm=%.3f last_lm=%.3f tail_mean=%.3f min=%.3f top1_tail=%.3f diverged=%d wall=%.1fs\n",
                       lr, lr * emb_mult, first_lm, last_lm, avg_tail, min_lm < 1e8 ? min_lm : -1.0,
                       cnt_tail > 0 ? top_last / cnt_tail : 0.0, diverged, wall_s);
                if (!diverged && cnt_tail > 0 && avg_tail < best_score) {
                    best_score = avg_tail; best_lr = lr;
                }
            }
            jf << "\n]\n";
            std::ofstream bf(out_dir + "/best_lr.json", std::ios::trunc);
            bf << "{\"best_lr\":" << best_lr << ",\"best_tail_mean_lm\":" << best_score
               << ",\"grid\":\"" << grid_s << "\",\"B\":" << B << ",\"a\":" << a_accum << ",\"eff_B\":" << (B * a_accum) << ",\"L_seq\":" << L_seq
               << ",\"seg_chunks\":" << seg_chunks << ",\"stage_lw\":\"" << stage_lw << "\"}\n";
            printf("[lr_scan] Best LR = %.5f (tail mean LM = %.4f)\n", best_lr, best_score);
            return 0;
        }

        // ================= MODE 3: TRAIN =================
        int B = args.gi("B", 16), a_accum = args.gi("a", args.gi("accum", 1));
        int n_chunks = args.gi("n_chunks", 16), seg_chunks = args.gi("seg_chunks", 4);
        int L_seq = n_chunks * eng.mcfg.chunk_size;
        eng.init_cfd(args, n_chunks);
        long long tokens_per_opt_step = (long long)B * L_seq * a_accum;
        long long target_tokens = args.gll("total_tokens", 50000000);
        int max_steps = args.gi("max_steps", 0);
        if (max_steps <= 0) max_steps = std::max(1, (int)((target_tokens + tokens_per_opt_step - 1) / tokens_per_opt_step));
        int warmup_steps = args.gi("warmup_steps", std::min(200, max_steps / 10));
        double min_lr_ratio = args.gd("min_lr_ratio", 0.2);
        std::string decay_mode = args.gs("decay", "cosine");
        std::string stage_lw = args.gs("stage_lw", "joint");
        float struct_mult = args.gf("struct_mult", 1.0f);
        bool allow_cons = args.gi("allow_cons", 1) != 0;
        if (!eng.size_sx_arenas(B, seg_chunks, n_chunks)) {
            throw std::runtime_error("size_sx_arenas failed for train config B=" + std::to_string(B) + " seg=" + std::to_string(seg_chunks) + " n_chunks=" + std::to_string(n_chunks));
        }

        uint64_t train_seed = (uint64_t)args.gll("seed", 20261214);
        NativeDataLoader loader;
        eng.train_loader_ref = &loader;
        loader.load_schedule(sched, L_seq, struct_mult, train_seed);
        {
            int only_c = args.gi("only_c", -1);
            if (only_c >= 0) {
                std::vector<ScheduleEntry> keep;
                for (auto& e : loader.entries) if (e.c == only_c) keep.push_back(e);
                if (keep.empty()) throw std::runtime_error("only_c filter produced empty schedule: c=" + std::to_string(only_c));
                loader.entries = keep;
                double s = 0; for (auto& e : loader.entries) s += e.p;
                for (auto& e : loader.entries) e.p /= s;
                loader.deficit.assign(loader.entries.size(), 0.0);
                loader.bucket_draw_counts.assign(loader.entries.size(), 0);
                printf("[train] only_c=%d filter -> %zu buckets (p renormalized to 1)\n", only_c, loader.entries.size());
            }
        }
        double struct_mass = 0, total_mass = 0, l_mass[3] = {0, 0, 0}, c_mass[7] = {0};
        for (auto& e : loader.entries) {
            total_mass += e.p;
            l_mass[e.l] += e.p; c_mass[e.c] += e.p;
            if (e.c == 6) struct_mass += e.p;
        }
        printf("[train] Loader buckets=%zu | normalized lang=[%.4f, %.4f, %.4f] struct_mass=%.4f | start_step/max_steps=%d L_seq=%d B=%d a=%d seg=%d eff_tok/step=%lld\n",
               loader.entries.size(), l_mass[0] / total_mass, l_mass[1] / total_mass, l_mass[2] / total_mass,
               struct_mass / total_mass, max_steps, L_seq, B, a_accum, seg_chunks, tokens_per_opt_step);

        NativeDataLoader val_loader;
        bool has_val = false;
        std::string val_tsv = args.gs("val_tsv", "K:/SXPL4D/data/schedule_val.tsv");
        int val_every = args.gi("val_every", 200), val_batches = args.gi("val_batches", 6);
        if (args.gi("no_val", 0) == 0 && std::filesystem::exists(val_tsv)) {
            try {
                val_loader.load_schedule(val_tsv, L_seq, struct_mult, train_seed + 99991ULL);
                has_val = true;
            } catch (const std::exception& ex) {
                printf("[train] Val loader skipped: %s\n", ex.what());
            }
        }

        std::string ckpt_dir = args.gs("ckpt_dir", out_dir + "/ckpt");
        std::filesystem::create_directories(ckpt_dir);
        int ckpt_every = args.gi("ckpt_every", 250), log_every = args.gi("log_every", 10);
        int start_step = args.gi("start_step", 1);
        if (!args.gs("init_blapo_state", "").empty()) {
            load_blapo_state_into(*eng.opt, args.gs("init_blapo_state", ""));
            printf("[train] Resumed BLAPO state from %s\n", args.gs("init_blapo_state", "").c_str());
        }

        std::string log_jsonl_path = args.gs("log_jsonl", out_dir + "/train_log.jsonl");
        std::ofstream logf(log_jsonl_path, std::ios::app);
        std::ofstream valf(out_dir + "/val_log.jsonl", std::ios::app);
        std::string run_tag = args.gs("run_tag", "run");

        auto lr_scale_at = [&](int st) -> double {
            if (warmup_steps > 0 && st <= warmup_steps) {
                double t = (double)st / (double)warmup_steps;
                return 0.1 + 0.9 * t;
            }
            int rem = std::max(1, max_steps - warmup_steps);
            int pos = std::max(0, std::min(rem, st - warmup_steps));
            double prog = (double)pos / (double)rem;
            if (decay_mode == "cosine") {
                double c = 0.5 * (1.0 + std::cos(3.141592653589793 * prog));
                return min_lr_ratio + (1.0 - min_lr_ratio) * c;
            }
            if (decay_mode == "linear") {
                return (1.0 - prog) + prog * min_lr_ratio;
            }
            return 1.0;
        };

        long long tokens_trained = args.gll("tokens_offset", 0);
        long long run_tokens = 0;
        int global_step = 0, nan_skips = 0, speed_alert_count = 0;
        uint64_t cfg_hash = n4_fnv(&eng.mcfg, sizeof(eng.mcfg));
        std::string sched_tsv = args.gs("sched_tsv", "K:/SXPL4D/data/schedule_train.tsv");
        {
            std::string rpath = args.gs("resume_state", "");
            if (rpath.empty() && !args.gs("init_blapo_state", "").empty()) {
                std::string cand = ckpt_dir + "/latest.training_state.bin";
                if (std::filesystem::exists(cand)) rpath = cand;
            }
            if (!rpath.empty()) {
                TrainingState ts;
                if (!load_training_state(rpath, ts)) throw std::runtime_error("Cannot read TrainingState: " + rpath);
                loader.import_state(ts.loader);
                global_step = (int)ts.global_step;
                nan_skips = (int)ts.nan_skips;
                speed_alert_count = (int)ts.speed_alert_count;
                tokens_trained = (long long)ts.tokens_trained;
                eng.bucket_hold_left = ts.bucket_hold_left; eng.bucket_hold_idx = ts.bucket_hold_idx;
                printf("[N3] Restored TrainingState: step=%d tokens=%lld loader_batches=%llu deficit=%zu\n",
                       global_step, tokens_trained, (unsigned long long)ts.loader_total_batches, ts.loader.deficit.size());
            }
        }
        double ref_tok_s = args.gd("ref_tok_s", 0.0); // from sweep; if >0 alert when < 0.5*ref
        std::ofstream speed_alert_f(out_dir + "/speed_alerts.log", std::ios::app);

        // Rolling window step timing
        std::vector<double> win_tok_s, win_lm;
        auto t_run0 = std::chrono::steady_clock::now();
        auto t_last_win = t_run0;
        long long tok_last_win = 0;

        auto run_val = [&](int step) {
            if (!has_val) return;
            LossWeights vlw = stage_warmup();
            double lm_sum = 0, top1_sum = 0; int cnt = 0;
            double lang_lm[3] = {0, 0, 0}; int lang_cnt[3] = {0, 0, 0};
            double w_lm_sum = 0.0, w_sum = 0.0;
            double ast_lm_sum = 0, ast_top1_sum = 0, ast_bal_sum = 0, ast_maj_sum = 0; int ast_cnt = 0;
            int64_t ast_conf_all[49] = {0};
            for (int vb = 0; vb < val_batches; ++vb) {
                size_t ei = vb % val_loader.entries.size();
                // round-robin across distinct buckets for deterministic coverage each val call
                val_loader.fixed_entry_idx = (int)ei;
                val_loader.rng.seed(train_seed + (uint64_t)vb * 7919ULL); // same val examples at every checkpoint!
                auto ms = eng.micro_step(val_loader, "warmup", std::min(B, 16), n_chunks, seg_chunks, pmask, false, 1.0f, false, true, true);
                if (ms.finite) {
                    lm_sum += ms.loss_lm; top1_sum += ms.top1; ++cnt;
                    int l_id = val_loader.entries[ei].l;
                    if (l_id >= 0 && l_id < 3) { lang_lm[l_id] += ms.loss_lm; lang_cnt[l_id] += 1; }
                    double ep = val_loader.entries[ei].p;
                    if (ep > 0.0) { w_lm_sum += ep * ms.loss_lm; w_sum += ep; }
                }
            }
            // AST accuracy on structured val bucket if present
            for (size_t ei = 0; ei < val_loader.entries.size(); ++ei) {
                if (val_loader.entries[ei].c != 6) continue;
                val_loader.fixed_entry_idx = (int)ei;
                val_loader.rng.seed(train_seed + 4242ULL);
                if (!eng.is_base) {
                    eng.db.ensure(eng.b, 16, n_chunks, eng.mcfg.chunk_size);
                    int S = eng.mcfg.chunk_size, nch = n_chunks;
                    size_t tot = (size_t)nch * 16 * S;
                    std::vector<int32_t> t(tot), l(tot, -1), r(tot, -1), a(tot, -1);
                    const auto& pb = *val_loader.entries[ei].pb;
                    int64_t maxs = std::max<int64_t>(1, pb.n_tokens - (int64_t)nch * S - 1);
                    for (int br = 0; br < 16; ++br) {
                        int64_t st0 = (int64_t)(val_loader.rng() % (uint64_t)maxs);
                        for (int cc = 0; cc < nch; ++cc)
                            for (int s = 0; s < S; ++s) {
                                size_t pos = (size_t)cc * S + s;
                                size_t dst = ((size_t)cc * 16 + br) * S + s;
                                t[dst] = pb.tok[st0 + pos]; l[dst] = pb.tok[st0 + pos + 1];
                                if (pb.ast) { uint8_t av = pb.ast[st0 + pos]; a[dst] = (av == 255) ? -1 : (int32_t)av; }
                            }
                    }
                    eng.db.upload(eng.b, t, l, r, a);
                    eng.db.in.has_cons_pairs = false;
                    int64_t rcnt = 0;
                    double rbal = 0, rmaj = 0; std::vector<int64_t> rconf;
                    double rtop = eng.sx->eval_relation_top1(eng.db.in, a, &rcnt, &rbal, &rmaj, &rconf);
                    if (rcnt > 0) {
                        auto eo = eng.sx->eval_loss(eng.db.in, vlw);
                        ast_lm_sum += eo.loss_lm; ast_top1_sum += rtop; ++ast_cnt;
                        ast_bal_sum += rbal; ast_maj_sum += rmaj;
                        if (rconf.size() == 49) for (int ci = 0; ci < 49; ++ci) ast_conf_all[ci] += rconf[ci];
                    }
                }
                break;
            }
            val_loader.fixed_entry_idx = -1;
            double vlm = cnt > 0 ? lm_sum / cnt : 0.0, vtop = cnt > 0 ? top1_sum / cnt : 0.0;
            double vppl = vlm < 50.0 ? std::exp(vlm) : 1e21;
            double tsec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count() / 1000.0;
            valf << "{\"run\":\"" << jesc(run_tag) << "\",\"step\":" << step << ",\"tokens_trained\":" << tokens_trained
                 << ",\"val_lm_ce\":" << vlm << ",\"val_ppl\":" << vppl << ",\"val_top1\":" << vtop
                 << ",\"struct_val_ast_top1\":" << (ast_cnt > 0 ? ast_top1_sum / ast_cnt : -1.0)
                 << ",\"struct_val_ast_bal\":" << (ast_cnt > 0 ? ast_bal_sum / ast_cnt : -1.0)
                 << ",\"struct_val_ast_major\":" << (ast_cnt > 0 ? ast_maj_sum / ast_cnt : -1.0)
                 << ",\"struct_val_ast_conf\":[";
            for (int ci = 0; ci < 49; ++ci) { if (ci) valf << ","; valf << ast_conf_all[ci]; }
            valf << "]"
                 << ",\"val_ce_zh\":" << (lang_cnt[0] > 0 ? lang_lm[0] / lang_cnt[0] : -1.0)
                 << ",\"val_ce_en\":" << (lang_cnt[1] > 0 ? lang_lm[1] / lang_cnt[1] : -1.0)
                 << ",\"val_ce_other\":" << (lang_cnt[2] > 0 ? lang_lm[2] / lang_cnt[2] : -1.0)
                 << ",\"val_lm_ce_w\":" << (w_sum > 0.0 ? w_lm_sum / w_sum : vlm)
                 << ",\"elapsed_s\":" << tsec << "}\n";
            valf.flush();
            printf("[VAL] step=%d tokens=%lld val_lm_ce=%.4f val_lm_ce_w=%.4f val_ppl=%.2f val_top1=%.4f zh=%.4f en=%.4f oth=%.4f struct_ast_top1=%.4f ast_bal=%.4f ast_major=%.4f\n",
                   step, tokens_trained, vlm, (w_sum > 0.0 ? w_lm_sum / w_sum : vlm), vppl, vtop,
                   (lang_cnt[0] > 0 ? lang_lm[0] / lang_cnt[0] : -1.0), (lang_cnt[1] > 0 ? lang_lm[1] / lang_cnt[1] : -1.0), (lang_cnt[2] > 0 ? lang_lm[2] / lang_cnt[2] : -1.0),
                   ast_cnt > 0 ? ast_top1_sum / ast_cnt : -1.0,
                   ast_cnt > 0 ? ast_bal_sum / ast_cnt : -1.0, ast_cnt > 0 ? ast_maj_sum / ast_cnt : -1.0);
            eng.pool->zero_grads(eng.b);
        };

        double lm_win_sum = 0, top_win_sum = 0; int win_cnt = 0;
        // v0.2 independent structure-task scheduler: if ast_every > 0, every ast_every-th optimizer step forces a
        // structured (c==6) bucket (rotating over all c==6 entries) so AST supervision is not left to sparse random draws.
        int ast_every = args.gi("ast_every", 0);
        std::vector<int> c6_entry_idx;
        for (size_t i = 0; i < loader.entries.size(); ++i) if (loader.entries[i].c == 6) c6_entry_idx.push_back((int)i);
        int c6_rot = 0;
        int base_fix_bucket = args.gi("fix_bucket", -1);
        if (ast_every > 0) printf("[train] ast_every=%d forced structured-task steps (c6 buckets available=%zu)\n", ast_every, c6_entry_idx.size());
        for (int st = start_step; st <= max_steps; ++st) {
            if (ast_every > 0 && !c6_entry_idx.empty() && ((st - start_step) % ast_every) == 0) {
                eng.fix_bucket_idx = c6_entry_idx[(size_t)(c6_rot % (int)c6_entry_idx.size())];
                ++c6_rot;
            } else {
                eng.fix_bucket_idx = base_fix_bucket;
            }
            bool log_now = (((st - start_step) % log_every) == 0) || st == start_step || st == max_steps;
            double ls = lr_scale_at(st);
            auto lrs = make_lr_vec(base_lr, lr_emb, lr_prop, lr_mat, lr_ro, lr_norm, lr_ast, (float)ls);
            eng.pool->zero_grads(eng.b); // zero once per optimizer step (accumulation-safe!)
            double acc_lm = 0, acc_ast = 0, acc_rec = 0, acc_cons = 0, acc_stab = 0, acc_route = 0, acc_cfd = 0, acc_top1 = 0, acc_tot = 0;
            double acc_ms = 0, acc_fwd = 0, acc_bwd = 0, acc_min_den = 1e9;
            long long acc_cnt_lm = 0, acc_cnt_ast = 0, acc_cnt_rec = 0; int acc_cons_pairs = 0;
            bool bad = false;
            try {
                for (int m = 0; m < a_accum; ++m) {
                    auto ms = eng.micro_step(loader, stage_lw, B, n_chunks, seg_chunks, pmask, allow_cons, (float)(1.0 / a_accum), false, log_now);
                    if (!ms.finite) { bad = true; break; }
                    acc_lm += ms.loss_lm / a_accum; acc_ast += ms.loss_ast / a_accum;
                    acc_rec += ms.loss_recover / a_accum; acc_cons += ms.loss_cons / a_accum;
                    acc_stab += ms.loss_stable / a_accum; acc_route += ms.loss_route / a_accum; acc_cfd += ms.loss_cfd / a_accum; acc_top1 += ms.top1 / a_accum;
                    acc_tot += ms.loss_total / a_accum;
                    acc_cnt_lm += ms.cnt_lm; acc_cnt_ast += ms.cnt_ast; acc_cnt_rec += ms.cnt_rec;
                    acc_cons_pairs += ms.cons_pairs_used;
                    acc_ms += ms.step_ms / a_accum; acc_fwd += ms.fwd_ms / a_accum; acc_bwd += ms.bwd_ms / a_accum;
                    acc_min_den = std::min(acc_min_den, ms.min_den);
                }
            } catch (const std::exception& ex) {
                printf("[FATAL-EXC] caught exception during micro_step at step %d: %s\n", st, ex.what());
                fflush(stdout);
                throw;
            }
            if (log_now) { lm_win_sum += acc_lm; top_win_sum += acc_top1; ++win_cnt; }
            if (bad) {
                ++nan_skips;
                eng.pool->zero_grads(eng.b);
                printf("[WARN] Non-finite/abnormal loss at optimizer step %d — SKIPPED BLAPO update (weights protected). nan_skips=%d\n", st, nan_skips);
                continue;
            }
            static const int grad_audit_steps = std::getenv("SXPL_GRAD_AUDIT") ? std::atoi(std::getenv("SXPL_GRAD_AUDIT")) : 0;
            if (grad_audit_steps > 0 && st <= grad_audit_steps) {
                double cs = 0, ue = 0; int nc = 0;
                // re-run a micro step metric probe is unnecessary; print grad norms directly
                (void)cs; (void)ue; (void)nc;
                for (auto* p : eng.pool->params()) {
                    Tensor gt(p->dw_f32, DType::F32, {p->numel});
                    auto gh = eng.b->to_host_vec<float>(gt);
                    Tensor wt(p->w_f32, DType::F32, {p->numel});
                    auto wh = eng.b->to_host_vec<float>(wt);
                    double gs = 0, ws = 0;
                    for (float x : gh) gs += (double)x * x;
                    for (float x : wh) ws += (double)x * x;
                    double grms = std::sqrt(gs / p->numel), wrms = std::sqrt(ws / p->numel);
                    printf("[GA st=%d] gid=%d %-26s n=%-8lld grms=%.3e wrms=%.4e ratio_w_over_g=%.2f\n",
                           st, p->gid, p->name.c_str(), (long long)p->numel, grms, wrms, (grms > 0 ? wrms / grms : 0.0));
                }
                fflush(stdout);
            }
            // R7-STAGE1: optional row allowlist for w_lm_adapt_b (format-protocol tokens only).
            // Zeroes both incoming gradients and updated weights outside the allowlist so BLAPO's
            // internal state cannot leak format updates into unrelated vocab rows.
            static const std::vector<int> adapter_rows = []() {
                std::vector<int> r;
                const char* e = std::getenv("SXPL_ADAPTER_ROWS");
                if (!e) return r;
                std::stringstream ss(e); std::string item;
                while (std::getline(ss, item, ',')) if (!item.empty()) r.push_back(std::atoi(item.c_str()));
                return r;
            }();
            auto mask_adapter_rows = [&](bool grad_only) {
                if (adapter_rows.empty()) return;
                ParamTensor* p = eng.pool->find("w_lm_adapt_b");
                if (!p || p->shape.size() < 2) return;
                const int V = (int)p->shape[0], R = (int)p->shape[1];
                std::vector<bool> allow((size_t)V, false);
                for (int id : adapter_rows) if (id >= 0 && id < V) allow[(size_t)id] = true;
                float* dst = grad_only ? p->dw_f32 : p->w_f32;
                int start = 0;
                for (int i = 0; i <= V; ++i) {
                    bool keep = (i < V) ? allow[(size_t)i] : true;
                    if (keep) {
                        if (i > start) hipMemsetAsync(dst + (size_t)start * R, 0, (size_t)(i - start) * R * sizeof(float), 0);
                        start = i + 1;
                    }
                }
            };
            static const bool dbg_sync = (std::getenv("SXPL_DEBUG_SYNC") != nullptr);
            if (dbg_sync) {
                eng.b->synchronize();
                printf("[DBG-SYNC] step=%d microbatches done (lm=%.4f min_den=%.4f), entering BLAPO step\n", st, acc_lm, acc_min_den);
                fflush(stdout);
            }
            double blapo_ms = 0;
            {
                auto tb0 = std::chrono::steady_clock::now();
                mask_adapter_rows(true);
                eng.opt->set_lr(lrs);
                eng.opt->step();
                mask_adapter_rows(false);
                eng.b->synchronize();
                if (dbg_sync) {
                    printf("[DBG-SYNC] step=%d BLAPO step kernel DONE, entering refresh_bf16_shadows\n", st);
                    fflush(stdout);
                }
                eng.pool->refresh_bf16_shadows(eng.b);
                eng.b->synchronize();
                auto tb1 = std::chrono::steady_clock::now();
                blapo_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            }
            ++global_step;
            tokens_trained += tokens_per_opt_step;
            run_tokens += tokens_per_opt_step;
            tok_last_win += tokens_per_opt_step;

            double wall_since_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_last_win).count() / 1000.0;
            if (log_now) {
                double win_tps = (wall_since_last > 0) ? ((double)tok_last_win / wall_since_last) : 0.0;
                // acc_ms is the mean per-micro-step time; a full optimizer step runs `a_accum` micro-steps plus one
                // BLAPO update. (Before v0.3 the /a normalization inflated pure_tok/s by a factor of a_accum.)
                double pure_step_s = ((double)a_accum * acc_ms + blapo_ms) / 1000.0;
                double pure_tps = pure_step_s > 0 ? ((double)tokens_per_opt_step / pure_step_s) : 0.0;
                double eff_tps = win_tps;
                size_t free_b = 0, tot_b = 0; hipMemGetInfo(&free_b, &tot_b);
                double vram_gb = (double)(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0);
                double elapsed_s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count() / 1000.0;
                double mean_win_lm = win_cnt > 0 ? lm_win_sum / win_cnt : acc_lm;

                // Speed regression check (BLAPO itself is ms; if pure step ms > 2.5x sweep reference -> alert)
                if (ref_tok_s > 0 && pure_tps < 0.5 * ref_tok_s) {
                    ++speed_alert_count;
                    std::string msg = "step=" + std::to_string(st) + " pure_tok_s=" + std::to_string(pure_tps) +
                                      " ref_tok_s=" + std::to_string(ref_tok_s) + " bwd_ms=" + std::to_string(acc_bwd) +
                                      " fwd_ms=" + std::to_string(acc_fwd) + " blapo_ms=" + std::to_string(blapo_ms) + "\n";
                    speed_alert_f << msg; speed_alert_f.flush();
                    printf("[SPEED WARNING] %s", msg.c_str());
                }

                double eta_s = (st > 0) ? (elapsed_s / st * (max_steps - st)) : 0.0;
                printf("[step %5d/%5d] tok_trained=%lld run_tok=%lld (%.2fM) | lm=%.4f ast=%.4f rec=%.4f cons=%.4f stab=%.4f top1=%.4f n_ast=%lld cp=%d | lr=%.5f | pure_tok/s=%.0f wall_tok/s=%.0f | fwd=%.1fms bwd=%.1fms blapo=%.2fms step=%.1fms | VRAM=%.2fGB | min_den=%.3f | elapsed=%.0fs eta=%.0fs\n",
                       st, max_steps, tokens_trained, run_tokens, run_tokens / 1e6,
                       mean_win_lm, acc_ast, acc_rec, acc_cons, acc_stab, acc_top1, acc_cnt_ast, acc_cons_pairs, lrs[1],
                       pure_tps, eff_tps, acc_fwd, acc_bwd, blapo_ms, acc_ms, vram_gb, acc_min_den, elapsed_s, eta_s);

                logf << "{\"run\":\"" << jesc(run_tag) << "\",\"step\":" << st << ",\"tokens_trained\":" << tokens_trained
                     << ",\"run_tokens\":" << run_tokens
                     << ",\"loss_lm_win\":" << mean_win_lm << ",\"loss_ast\":" << acc_ast << ",\"loss_recover\":" << acc_rec
                     << ",\"loss_cons\":" << acc_cons << ",\"loss_stable\":" << acc_stab << ",\"loss_route\":" << acc_route
                     << ",\"loss_cfd\":" << acc_cfd << ",\"top1_lm\":" << acc_top1
                     << ",\"cnt_lm\":" << acc_cnt_lm << ",\"cnt_ast\":" << acc_cnt_ast << ",\"cnt_rec\":" << acc_cnt_rec
                     << ",\"cons_pairs\":" << acc_cons_pairs
                     << ",\"lr_scale\":" << ls << ",\"lr0\":" << lrs[0] << ",\"lr1\":" << lrs[1] << ",\"lr_ast\":" << lrs[5]
                     << ",\"pure_tokens_per_s\":" << pure_tps << ",\"wall_tokens_per_s\":" << eff_tps
                     << ",\"fwd_ms\":" << acc_fwd << ",\"bwd_ms\":" << acc_bwd << ",\"blapo_ms\":" << blapo_ms
                     << ",\"step_ms\":" << acc_ms << ",\"vram_used_gb\":" << vram_gb
                     << ",\"min_den\":" << acc_min_den << ",\"nan_skips\":" << nan_skips
                     << ",\"speed_alert_count\":" << speed_alert_count
                     << ",\"elapsed_s\":" << elapsed_s << ",\"eta_s\":" << eta_s << "}\n";
                logf.flush();

                // Atomic live status file for progress sub-agent / supervisor
                std::string st_tmp = out_dir + "/train_status.json.tmp";
                {
                    std::ofstream sf(st_tmp, std::ios::trunc);
                    sf << "{\"run\":\"" << jesc(run_tag) << "\",\"alive\":true,\"pid_note\":\"native C++ process\",\"step\":" << st
                       << ",\"max_steps\":" << max_steps << ",\"tokens_trained_total\":" << tokens_trained
                       << ",\"run_tokens\":" << run_tokens
                       << ",\"loss_lm_win\":" << mean_win_lm << ",\"loss_ast\":" << acc_ast
                       << ",\"loss_recover\":" << acc_rec << ",\"loss_cons\":" << acc_cons << ",\"top1_lm\":" << acc_top1
                       << ",\"cnt_ast\":" << acc_cnt_ast << ",\"cnt_lm\":" << acc_cnt_lm << ",\"cons_pairs\":" << acc_cons_pairs
                       << ",\"lr\":[" << lrs[0] << "," << lrs[1] << "," << lrs[2] << "," << lrs[3] << "," << lrs[4] << "," << lrs[5] << "]"
                       << ",\"pure_tokens_per_s\":" << pure_tps << ",\"fwd_ms\":" << acc_fwd << ",\"bwd_ms\":" << acc_bwd
                       << ",\"blapo_ms\":" << blapo_ms << ",\"vram_used_gb\":" << vram_gb
                       << ",\"nan_skips\":" << nan_skips << ",\"speed_alert_count\":" << speed_alert_count
                       << ",\"elapsed_s\":" << elapsed_s << ",\"eta_s\":" << eta_s << "}\n";
                }
                MoveFileExA(st_tmp.c_str(), (out_dir + "/train_status.json").c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);

                win_lm.clear();
                lm_win_sum = 0; top_win_sum = 0; win_cnt = 0;
                t_last_win = std::chrono::steady_clock::now();
                tok_last_win = 0;
            }

            if (ckpt_every > 0 && st % ckpt_every == 0) {
                TrainingState ts;
                ts.global_step = (uint64_t)st; ts.tokens_trained = (uint64_t)tokens_trained;
                ts.nan_skips = (uint64_t)nan_skips; ts.speed_alert_count = (uint64_t)speed_alert_count;
                ts.loader_total_batches = loader.total_batches_drawn;
                ts.bucket_hold_left = eng.bucket_hold_left; ts.bucket_hold_idx = eng.bucket_hold_idx;
                ts.loader = loader.export_state();
                ts.config_hash = cfg_hash; ts.schedule_hash = n4_file_hash(sched_tsv);
                commit_checkpoint(ckpt_dir, "ckpt_step" + std::to_string(st), eng, ts, sched_tsv);
                // Reset window clock to exclude checkpoint I/O from throughput average
                t_last_win = std::chrono::steady_clock::now(); tok_last_win = 0;
            }

            if (val_every > 0 && st % val_every == 0) {
                run_val(st);
                t_last_win = std::chrono::steady_clock::now(); tok_last_win = 0;
            }
        }

        run_val(max_steps);
        std::string final_sxw = args.gs("final_sxw", ckpt_dir + "/final.sxw");
        {
            TrainingState ts;
            ts.global_step = (uint64_t)global_step; ts.tokens_trained = (uint64_t)tokens_trained;
            ts.nan_skips = (uint64_t)nan_skips; ts.speed_alert_count = (uint64_t)speed_alert_count;
            ts.loader_total_batches = loader.total_batches_drawn;
            ts.bucket_hold_left = eng.bucket_hold_left; ts.bucket_hold_idx = eng.bucket_hold_idx;
            ts.loader = loader.export_state();
            ts.config_hash = cfg_hash; ts.schedule_hash = n4_file_hash(sched_tsv);
            commit_checkpoint(ckpt_dir, "final", eng, ts, sched_tsv);
            if (final_sxw != ckpt_dir + "/final.sxw") {
                std::filesystem::copy_file(ckpt_dir + "/final.sxw", final_sxw, std::filesystem::copy_options::overwrite_existing);
            }
        }
        std::ofstream donef(out_dir + "/train_done.json", std::ios::trunc);
        donef << "{\"run\":\"" << jesc(run_tag) << "\",\"done\":true,\"steps_run\":" << global_step
              << ",\"tokens_trained_total\":" << tokens_trained << ",\"run_tokens\":" << run_tokens
              << ",\"final_sxw\":\"" << jesc(final_sxw) << "\",\"nan_skips\":" << nan_skips
              << ",\"speed_alert_count\":" << speed_alert_count << "}\n";
        printf("[TRAIN DONE] run=%s steps=%d run_tokens=%lld final=%s nan_skips=%d speed_alerts=%d\n",
               run_tag.c_str(), global_step, run_tokens, final_sxw.c_str(), nan_skips, speed_alert_count);
        return 0;
    } catch (const std::exception& e) {
        printf("[FATAL] %s\n", e.what());
        fflush(stdout);
        return 2;
    }
}

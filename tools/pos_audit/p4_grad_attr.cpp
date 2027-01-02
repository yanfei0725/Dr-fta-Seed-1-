// P4-GRADIENT-ATTRIBUTION: strictly read-only training-signal attribution probe.
// Never calls BLAPO / optimizer / refresh_bf16_shadows; verifies master weights are bit-identical
// before and after. Uses SXPLModel::train_step solely to accumulate host-side dw_f32 gradients
// for a single supervised target position, then immediately zeroes gradients.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdint>
#include <set>
#include <sstream>

using namespace sxpl;

struct KV {
    std::map<std::string, std::string> m;
    KV(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string s(argv[i]);
            auto eq = s.find('=');
            if (eq != std::string::npos) m[s.substr(0, eq)] = s.substr(eq + 1);
        }
    }
    std::string gs(const std::string& k, const std::string& d = "") const {
        auto it = m.find(k); return it == m.end() ? d : it->second;
    }
    int gi(const std::string& k, int d) const {
        auto it = m.find(k); return it == m.end() ? d : std::atoi(it->second.c_str());
    }
};

static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> out;
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    return out;
}

static std::string path_of(const ParamTensor* p) {
    const std::string& n = p->name;
    const std::string& m = p->module;
    if (m == "embed") return "token_embedding";
    if (n == "node_id_emb" || n == "base_pos" || n == "init_z") return "node_state_update";
    if (n == "anchors_3d" || m == "oasp") return "anchors";
    if (n == "w_delta" || n == "b_delta" || n == "v_split" || n == "a_decay_slow" || n == "a_decay_fast") return "g2_delta_gate";
    if (m == "event_enc") return "rational_sxpl";
    if (n == "w_rel_head" || n == "b_rel_head" || n == "w_ef_rel" || n == "b_ef_rel" ||
        n == "w_ef_w" || n == "b_ef_w" || n == "d_rel" || n == "w_xq" || n == "b_xq") return "ast";
    if (m == "age_ast") return "age";
    if (n.rfind("w_sx_", 0) == 0 || n.rfind("b_sx_", 0) == 0 ||
        n.rfind("w_tr", 0) == 0 || n.rfind("b_tr", 0) == 0 || n == "w_fib" || n == "b_fib")
        return "node_state_update";
    if (m == "fcpe") return "fcpe";
    if (m == "slp") return "output_projection";
    return "other:" + m;
}

static std::string jstr(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o;
}

static void weight_checksum(Backend* b, TensorPool& pool, double& s1, double& s2, uint64_t& h) {
    s1 = 0.0; s2 = 0.0; h = 1469598103934665603ull;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (size_t i = 0; i < v.size(); ++i) {
            s1 += (double)v[i]; s2 += (double)v[i] * (double)v[i];
            uint32_t u; std::memcpy(&u, &v[i], 4);
            h ^= u; h *= 1099511628211ull;
        }
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KV args(argc, argv);
        int probe_cnt = 0, grad_cnt = 0;
        std::string mode = args.gs("mode", "attr");
        std::string ckpt = args.gs("ckpt");
        std::string out = args.gs("out");
        uint64_t seed = (uint64_t)std::strtoll(args.gs("seed", "20261214").c_str(), nullptr, 10);
        if (ckpt.empty() || out.empty()) throw std::runtime_error("ckpt and out required");

        HipBackend hip_b;
        Backend* b = &hip_b;
        ModelConfig mcfg;
        SXPLModel sx;
        sx.init(b, mcfg, seed, true);
        sx.configure_arenas(1ULL << 30, 512ULL << 20, 4ULL << 30, 1ULL << 30);
        load_sxw(ckpt, b, sx.pool);
        sx.pool.refresh_bf16_shadows(b);
        const int S = mcfg.chunk_size, V = mcfg.vocab;
        const int B = 2; // row 0 = real probe, row 1 = inert mask row (matches training batch geometry)
        double w1 = 0, w2 = 0; uint64_t wh = 0;
        weight_checksum(b, sx.pool, w1, w2, wh);
        printf("[p4] ckpt=%s params=%lld wsum=%.6e whash=%llu\n",
               ckpt.c_str(), (long long)sx.pool.total_params(), w1, (unsigned long long)wh);

        if (mode == "weights") {
            std::ofstream fo(out);
            for (auto* p : sx.pool.params()) {
                auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
                double s2 = 0;
                for (float x : v) s2 += (double)x * (double)x;
                fo << "{\"name\":\"" << jstr(p->name) << "\",\"module\":\"" << jstr(p->module)
                   << "\",\"path\":\"" << jstr(path_of(p)) << "\",\"numel\":" << p->numel
                   << ",\"w_norm\":\"" << std::sqrt(s2) << "\"}\n";
            }
        } else if (mode == "factprop") {
            std::vector<int> ta = parse_ints(args.gs("ta")), tb = parse_ints(args.gs("tb"));
            std::string ss = args.gs("ss_prefix");
            int la = (int)ta.size(), lb = (int)tb.size();
            int na = (la + S - 1) / S, nb = (lb + S - 1) / S;
            auto build_in = [&](const std::vector<int>& t, int nc) {
                StepInputs in;
                in.B = B; in.n_chunks = nc;
                std::vector<int32_t> tk((size_t)nc * B * S, 4), tg((size_t)nc * B * S, -1);
                for (int i = 0; i < (int)t.size(); ++i) {
                    int cc = i / S, s = i % S;
                    tk[((size_t)cc * B + 0) * S + s] = t[i];
                    if (i + 1 < (int)t.size()) tg[((size_t)cc * B + 0) * S + s] = t[i + 1];
                }
                in.tokens_i32 = Tensor(b->malloc_raw(tk.size() * 4), DType::I32, {nc, B, S}, false);
                in.targets_lm_i32 = Tensor(b->malloc_raw(tg.size() * 4), DType::I32, {nc, B, S}, false);
                b->copy_h2d(in.tokens_i32.ptr, tk.data(), tk.size() * 4);
                b->copy_h2d(in.targets_lm_i32.ptr, tg.data(), tg.size() * 4);
                return in;
            };
            StepInputs ia = build_in(ta, na), ib = build_in(tb, nb);
            std::vector<float> la_host((size_t)na * B * S * V), lb_host((size_t)nb * B * S * V);
            Tensor lga(nullptr, DType::BF16, {(int64_t)na * B * S, V}, false);
            Tensor lgb(nullptr, DType::BF16, {(int64_t)nb * B * S, V}, false);
            lga.ptr = b->malloc_raw(lga.nbytes()); lgb.ptr = b->malloc_raw(lgb.nbytes());
            ManifoldSnapshot snapA, snapB;
            auto snap_host = [&](const ManifoldSnapshot& sn) {
                std::vector<int32_t> act = b->to_host_vec<int32_t>(sn.act_idx);
                std::vector<int32_t> anc = b->to_host_vec<int32_t>(sn.hard_anchor);
                std::vector<float> age = b->to_host_vec<float>(sn.age_score);
                std::vector<int32_t> nbr = b->to_host_vec<int32_t>(sn.nbr_idx);
                return std::make_tuple(act, anc, age, nbr);
            };
            if (!ss.empty()) _putenv_s("SXPL_SS_DUMP_H", (ss + "_A").c_str());
            sx.forward_logits_only(ia, lga, &snapA);
            auto snapHA = snap_host(snapA);
            if (!ss.empty()) _putenv_s("SXPL_SS_DUMP_H", (ss + "_B").c_str());
            sx.forward_logits_only(ib, lgb, &snapB);
            auto snapHB = snap_host(snapB);
            _putenv_s("SXPL_SS_DUMP_H", "");
            la_host = bf16_ptr_to_host_float(b, lga.ptr, la_host.size());
            lb_host = bf16_ptr_to_host_float(b, lgb.ptr, lb_host.size());
            int pa = la - 2, pb = lb - 2; // position of <ans>; predicts first answer token
            int ca = pa / S, sa = pa % S, cb = pb / S, sb = pb % S;
            size_t oa = ((size_t)ca * B * S + sa) * V;
            size_t ob = ((size_t)cb * B * S + sb) * V;
            int id_bj = 5433, id_sh = 7020;
            double d2 = 0, dot = 0, na2 = 0, nb2 = 0;
            for (int v = 0; v < V; ++v) {
                double x = la_host[oa + v], y = lb_host[ob + v];
                d2 += (x - y) * (x - y); dot += x * y; na2 += x * x; nb2 += y * y;
            }
            // embedding distance
            ParamTensor* pe = sx.pool.find("w_emb");
            auto emb = b->to_host_vec<float>(Tensor(pe->w_f32, DType::F32, {pe->numel}));
            int edim = (int)(pe->numel / 24000);
            double ed2 = 0, edot = 0, ea2 = 0, eb2 = 0;
            for (int d = 0; d < edim; ++d) {
                double x = emb[(size_t)id_bj * edim + d], y = emb[(size_t)id_sh * edim + d];
                ed2 += (x - y) * (x - y); edot += x * y; ea2 += x * x; eb2 += y * y;
            }
            const auto& actA = std::get<0>(snapHA); const auto& actB = std::get<0>(snapHB);
            const auto& ancA = std::get<1>(snapHA); const auto& ancB = std::get<1>(snapHB);
            const auto& ageA = std::get<2>(snapHA); const auto& ageB = std::get<2>(snapHB);
            const auto& nbrA = std::get<3>(snapHA); const auto& nbrB = std::get<3>(snapHB);
            int A = mcfg.active_nodes;
            int act_diff = 0, anc_diff = 0, nbr_diff = 0;
            for (int i = 0; i < (int)actA.size() && i < (int)actB.size(); ++i) act_diff += (actA[i] != actB[i]);
            for (int i = 0; i < A && i < (int)ancA.size() && i < (int)ancB.size(); ++i) anc_diff += (ancA[i] != ancB[i]);
            for (int i = 0; i < (int)nbrA.size() && i < (int)nbrB.size(); ++i) nbr_diff += (nbrA[i] != nbrB[i]);
            double age_d2 = 0, age_dot = 0, age_na = 0, age_nb = 0;
            for (size_t i = 0; i < ageA.size() && i < ageB.size(); ++i) {
                double x = ageA[i], y = ageB[i];
                age_d2 += (x - y) * (x - y); age_dot += x * y; age_na += x * x; age_nb += y * y;
            }
            std::ofstream f(out);
            f << "{\"ckpt\":\"" << jstr(ckpt) << "\",\"len_A\":" << la << ",\"len_B\":" << lb
              << ",\"target_pos_A\":" << pa << ",\"target_pos_B\":" << pb
              << ",\"logit_A_beijing\":\"" << la_host[oa + id_bj] << "\",\"logit_A_shanghai\":\"" << la_host[oa + id_sh]
              << "\",\"logit_B_beijing\":\"" << lb_host[ob + id_bj] << "\",\"logit_B_shanghai\":\"" << lb_host[ob + id_sh]
              << "\",\"delta_correct_A\":\"" << (la_host[oa + id_bj] - la_host[oa + id_sh])
              << "\",\"delta_correct_B\":\"" << (lb_host[ob + id_sh] - lb_host[ob + id_bj])
              << "\",\"logits_l2\":\"" << std::sqrt(d2) << "\",\"logits_cos\":\"" << (dot / (std::sqrt(na2 * nb2) + 1e-12))
              << "\",\"emb_l2\":\"" << std::sqrt(ed2) << "\",\"emb_cos\":\"" << (edot / (std::sqrt(ea2 * eb2) + 1e-12))
              << "\",\"act_diff\":\"" << act_diff << "\",\"act_size\":\"" << actA.size()
              << "\",\"anchor_diff\":\"" << anc_diff << "\",\"anchor_size\":\"" << A
              << "\",\"nbr_diff\":\"" << nbr_diff << "\",\"nbr_size\":\"" << nbrA.size()
              << "\",\"age_l2\":\"" << std::sqrt(age_d2) << "\",\"age_cos\":\"" << (age_dot / (std::sqrt(age_na * age_nb) + 1e-12))
              << "\"}\n";
            b->free_raw(lga.ptr); b->free_raw(lgb.ptr);
            b->free_raw(ia.tokens_i32.ptr); b->free_raw(ia.targets_lm_i32.ptr);
            b->free_raw(ib.tokens_i32.ptr); b->free_raw(ib.targets_lm_i32.ptr);
            probe_cnt = 2; grad_cnt = 0;
        } else {
            std::string probe_file = args.gs("probes");
            std::string vec_dir = args.gs("vec_dir");
            std::ifstream pf(probe_file);
            if (!pf) throw std::runtime_error("cannot open probes: " + probe_file);
            std::vector<ParamTensor*> params = sx.pool.params();
            std::vector<std::string> pname, ppath;
            std::vector<int> pstride;
            for (auto* p : params) {
                pname.push_back(p->name);
                ppath.push_back(path_of(p));
                pstride.push_back(std::max<int64_t>(1, p->numel / 64));
            }
            std::ofstream fo(out);
            std::string line;
            while (std::getline(pf, line)) {
                if (line.empty()) continue;
                std::vector<std::string> parts;
                {
                    std::stringstream ss(line); std::string q;
                    while (std::getline(ss, q, '|')) parts.push_back(q);
                }
                if (parts.size() < 5) continue;
                std::string id = parts[0], tag = parts[1];
                printf("[p4] probe %s L=%zu\n", id.c_str(), parse_ints(parts[2]).size());
                fflush(stdout);
                std::vector<int> toks = parse_ints(parts[2]);
                std::vector<int> gpos = parse_ints(parts[3]);
                std::vector<int> cates = parse_ints(parts[4]); // category id per token position
                int L = (int)toks.size();
                int nc = (L + S - 1) / S;
                int nc_a = nc;
                std::vector<int32_t> tk((size_t)nc_a * B * S, 4), tg((size_t)nc_a * B * S, -1);
                std::vector<int32_t> tneg((size_t)nc * B * S, -1);
                for (int i = 0; i < L; ++i) {
                    int cc = i / S, s = i % S;
                    tk[((size_t)cc * B + 0) * S + s] = toks[i];
                    if (i + 1 < L) tg[((size_t)cc * B + 0) * S + s] = toks[i + 1];
                }
                StepInputs in;
                in.B = B; in.n_chunks = nc_a;
                in.tokens_i32 = Tensor(b->malloc_raw(tk.size() * 4), DType::I32, {nc_a, B, S}, false);
                in.targets_lm_i32 = Tensor(b->malloc_raw(tg.size() * 4), DType::I32, {nc_a, B, S}, false);
                in.targets_ast_i32 = Tensor(b->malloc_raw(tneg.size() * 4), DType::I32, {nc_a, B, S}, false);
                in.targets_rec_i32 = Tensor(b->malloc_raw(tneg.size() * 4), DType::I32, {nc_a, B, S}, false);
                b->copy_h2d(in.tokens_i32.ptr, tk.data(), tk.size() * 4);
                b->copy_h2d(in.targets_lm_i32.ptr, tg.data(), tg.size() * 4);
                b->copy_h2d(in.targets_ast_i32.ptr, tneg.data(), tneg.size() * 4);
                b->copy_h2d(in.targets_rec_i32.ptr, tneg.data(), tneg.size() * 4);
                Tensor lg(nullptr, DType::BF16, {(int64_t)nc_a * B * S, V}, false);
                lg.ptr = b->malloc_raw(lg.nbytes());
                printf("[p4]   fwd nc=%d\n", nc); fflush(stdout);
                sx.forward_logits_only(in, lg, nullptr);
                printf("[p4]   fwd ok\n"); fflush(stdout);
                auto lgh = bf16_ptr_to_host_float(b, lg.ptr, lg.nbytes() / 2);
                // per-position forward CE / top1 / p_gold / entropy / ce_grad_proxy
                std::vector<double> pos_ce(L, -1.0), pos_pt(L, 0.0), pos_ent(L, 0.0), pos_gp(L, 0.0);
                std::vector<int> pos_pred(L, -1);
                for (int i = 0; i + 1 < L; ++i) {
                    if (tg[i] < 0 || tg[i] >= V) continue;
                    int cc = i / S, s = i % S;
                    size_t o = ((size_t)cc * B * S + s) * V;
                    const float* lp = lgh.data() + o;
                    double mx = -1e30;
                    for (int v = 0; v < V; ++v) if ((double)lp[v] > mx) mx = lp[v];
                    double z = 0.0; int pred = 0; double pmx = -1e30;
                    for (int v = 0; v < V; ++v) {
                        double e = std::exp((double)lp[v] - mx);
                        z += e;
                        if (e > pmx) { pmx = e; pred = v; }
                    }
                    int gold = tg[i];
                    double pg = std::exp((double)lp[gold] - mx) / z;
                    double ent = 0.0, gp2 = 0.0;
                    for (int v = 0; v < V; ++v) {
                        double pv = std::exp((double)lp[v] - mx) / z;
                        ent -= pv * std::log(std::max(1e-30, pv));
                        double d = pv - (v == gold ? 1.0 : 0.0);
                        gp2 += d * d;
                    }
                    pos_ce[i] = -std::log(std::max(1e-30, pg));
                    pos_pt[i] = pg; pos_ent[i] = ent; pos_pred[i] = pred; pos_gp[i] = std::sqrt(gp2);
                }
                // single-target gradient records
                for (int gp : gpos) {
                    if (gp < 0 || gp + 1 >= L || tg[gp] < 0) continue;
                    std::vector<int32_t> t1 = tg;
                    std::fill(t1.begin(), t1.end(), -1);
                    t1[gp] = tg[gp];
                    b->copy_h2d(in.targets_lm_i32.ptr, t1.data(), t1.size() * 4);
                    sx.pool.zero_grads(b);
                    printf("[p4]   grad pos=%d\n", gp); fflush(stdout);
                    LossWeights lw{1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    StepOutput so = sx.train_step(in, lw, 4, true, false);
                    b->synchronize();
                    std::map<std::string, double> path2, path_zero, path_nan, path_nel;
                    double tot = 0, out_head = 0, emb_g = 0, zero_el = 0, nan_el = 0;
                    int64_t nel = 0;
                    std::vector<float> gvec;
                    gvec.reserve(8192);
                    for (size_t pi = 0; pi < params.size(); ++pi) {
                        auto* p = params[pi];
                        auto g = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}));
                        double s2 = 0; int64_t zc = 0, nc2 = 0;
                        for (size_t i = 0; i < g.size(); ++i) {
                            double v = g[i];
                            if (!std::isfinite(v)) { ++nc2; continue; }
                            s2 += v * v;
                            if (v == 0.0) ++zc;
                        }
                        const std::string& pn = ppath[pi];
                        path2[pn] += s2; path_zero[pn] += (double)zc; path_nan[pn] += (double)nc2;
                        path_nel[pn] += (double)g.size();
                        tot += s2; nel += (int64_t)g.size(); zero_el += (double)zc; nan_el += (double)nc2;
                        if (pn == "output_projection") out_head += s2;
                        if (pn == "token_embedding") emb_g += s2;
                        int st = pstride[pi];
                        for (int64_t i = 0; i < (int64_t)g.size(); i += st) gvec.push_back((float)g[i]);
                    }
                    // restore full targets for next position
                    b->copy_h2d(in.targets_lm_i32.ptr, tg.data(), tg.size() * 4);
                    std::string vp = vec_dir + "/" + id + "_p" + std::to_string(gp) + ".f32";
                    if (!vec_dir.empty()) {
                        std::ofstream vf(vp, std::ios::binary);
                        vf.write(reinterpret_cast<const char*>(gvec.data()), (std::streamsize)(gvec.size() * 4));
                    }
                    fo << "{\"rec\":\"grad\",\"ckpt\":\"" << jstr(ckpt) << "\",\"id\":\"" << jstr(id)
                       << "\",\"tag\":\"" << jstr(tag) << "\",\"pos\":" << gp
                       << ",\"cat\":" << (gp < (int)cates.size() ? cates[gp] : -1)
                       << ",\"gold\":" << tg[gp] << ",\"pred\":" << pos_pred[gp]
                       << ",\"ce\":\"" << pos_ce[gp] << "\",\"p_gold\":\"" << pos_pt[gp]
                       << "\",\"entropy\":\"" << pos_ent[gp] << "\",\"grad_proxy\":\"" << pos_gp[gp]
                       << "\",\"total_grad_norm\":\"" << std::sqrt(tot)
                       << "\",\"output_head_grad_norm\":\"" << std::sqrt(out_head)
                       << "\",\"embedding_grad_norm\":\"" << std::sqrt(emb_g)
                       << "\",\"zero_frac\":\"" << (zero_el / std::max<int64_t>(1, nel))
                       << "\",\"nan_inf_count\":\"" << (int64_t)nan_el
                       << "\",\"loss_lm\":\"" << so.loss_lm
                       << "\",\"vec_file\":\"" << jstr(vp) << "\",\"paths\":{";
                    bool firstp = true;
                    for (auto& kv : path2) {
                        if (!firstp) fo << ',';
                        firstp = false;
                        fo << "\"" << kv.first << "\":{\"norm\":\"" << std::sqrt(kv.second)
                           << "\",\"zero_frac\":\"" << (path_zero[kv.first] / std::max(1.0, path_nel[kv.first]))
                           << "\",\"nan_inf\":\"" << (int64_t)path_nan[kv.first] << "\"}";
                    }
                    fo << "}}\n";
                    fo.flush();
                    ++grad_cnt;
                }
                // full-position forward summary (one record per probe, compact arrays)
                fo << "{\"rec\":\"forward\",\"ckpt\":\"" << jstr(ckpt) << "\",\"id\":\"" << jstr(id)
                   << "\",\"tag\":\"" << jstr(tag) << "\",\"L\":" << L << ",\"cats\":\"";
                for (int c : cates) fo << c << ',';
                fo << "\",\"ce\":\"";
                for (double x : pos_ce) fo << x << ',';
                fo << "\",\"p_gold\":\"";
                for (double x : pos_pt) fo << x << ',';
                fo << "\",\"ent\":\"";
                for (double x : pos_ent) fo << x << ',';
                fo << "\",\"gp\":\"";
                for (double x : pos_gp) fo << x << ',';
                fo << "\"}\n";
                b->free_raw(lg.ptr); b->free_raw(in.tokens_i32.ptr); b->free_raw(in.targets_lm_i32.ptr);
                b->free_raw(in.targets_ast_i32.ptr); b->free_raw(in.targets_rec_i32.ptr);
                ++probe_cnt;
            }
        }
        double w1b = 0, w2b = 0; uint64_t whb = 0;
        weight_checksum(b, sx.pool, w1b, w2b, whb);
        if (whb != wh || std::abs(w1b - w1) > 1e-4 || std::abs(w2b - w2) > 1e-4)
            throw std::runtime_error("READONLY VIOLATION: master weights changed");
        printf("[p4] READONLY_OK whash=%llu wsum=%.6e probes=%d grads=%d\n",
               (unsigned long long)whb, w1b, probe_cnt, grad_cnt);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[p4] ERROR: %s\n", ex.what());
        return 1;
    }
}

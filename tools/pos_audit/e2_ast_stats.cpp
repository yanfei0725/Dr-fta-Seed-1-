// E2 D-AST counterfactual edge test (strictly read-only): AST topology sensitivity to fact A/B and
// edge intervention (normal / remove-top-edge / inject-alternative-edge) at the answer chunk.
// Uses public SXPLModel::infer_chunk optional override hooks; default inference path is untouched.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <fstream>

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
};

static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> o; if (s.empty()) return o;
    std::stringstream ss(s); std::string q;
    while (std::getline(ss, q, ',')) if (!q.empty()) o.push_back(std::atoi(q.c_str()));
    return o;
}
static uint64_t weight_hash(Backend* b, TensorPool& pool) {
    uint64_t h = 1469598103934665603ull;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) { uint32_t u; std::memcpy(&u, &x, 4); h ^= u; h *= 1099511628211ull; }
    }
    return h;
}
static float bf16u(uint16_t u) { uint32_t v = ((uint32_t)u) << 16; float f; std::memcpy(&f, &v, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static std::string jstr(const std::string& s) {
    std::string o; for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; }
        else o += (char)c;
    }
    return o;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KV args(argc, argv);
        std::string ckpt = args.gs("ckpt"), out = args.gs("out"), pa = args.gs("pa"), pb = args.gs("pb");
        if (ckpt.empty() || out.empty() || pa.empty() || pb.empty()) throw std::runtime_error("ckpt/out/pa/pb required");
        std::vector<int> ta = parse_ints(pa), tb = parse_ints(pb);
        if (ta.size() != tb.size()) throw std::runtime_error("probe lengths differ");
        int L = (int)ta.size(), id_bj = 5433, id_sh = 7020;
        uint64_t seed = 20261214;

        HipBackend hip_b; Backend* b = &hip_b;
        ModelConfig mcfg;
        SXPLModel sx; sx.init(b, mcfg, seed, true);
        sx.configure_arenas(512ULL << 20, 128ULL << 20, 2ULL << 30, 256ULL << 20);
        load_sxw(ckpt, b, sx.pool);
        sx.pool.refresh_bf16_shadows(b);
        NativeGenerator gen; gen.init(b, sx);
        uint64_t wh0 = weight_hash(b, sx.pool);

        const int S = mcfg.chunk_size, V = mcfg.vocab, N = sx.cur_N, A = mcfg.active_nodes, K = mcfg.k_neigh();
        const int Ds = mcfg.state_width, fd = mcfg.fiber_dim;
        int nch = (L + S - 1) / S, ans_pos = L - 2, ans_chunk = ans_pos / S, ans_slot = ans_pos % S;

        auto chunk_buf = [&](const std::vector<int>& seq, int cc) {
            std::vector<int32_t> buf(S, 4);
            for (int s = 0; s < S; ++s) { int i = cc * S + s; if (i < L) buf[s] = seq[i]; }
            return buf;
        };

        // Run chunks [0, ans_chunk] with optional AST edge override at iv_chunk (committed so the
        // intervention propagates through state to the answer position). Returns logits at ans_slot+1
        // plus nbr_idx/w_edge snapshots captured at iv_chunk.
        auto run_ans = [&](const std::vector<int>& seq, const std::vector<int32_t>* nbr_override, int iv_chunk,
                           std::vector<float>& lg, std::vector<int32_t>& nbr, std::vector<float>& we) {
            gen.reset_state(b, sx);
            Tensor ids(nullptr, DType::I32, {1, S}, false);
            ids.ptr = b->malloc_raw(ids.nbytes());
            Tensor logits(nullptr, DType::BF16, {1, S, V}, false);
            logits.ptr = b->malloc_raw(logits.nbytes());
            Tensor nbr_t(nullptr, DType::I32, {1, A, K}, false);
            nbr_t.ptr = b->malloc_raw(nbr_t.nbytes());
            Tensor we_t(nullptr, DType::BF16, {1, A, K}, false);
            we_t.ptr = b->malloc_raw(we_t.nbytes());
            Tensor nb_ov;
            if (nbr_override) {
                nb_ov = Tensor(nullptr, DType::I32, {1, A, K}, false);
                nb_ov.ptr = b->malloc_raw(nb_ov.nbytes());
                b->copy_h2d(nb_ov.ptr, nbr_override->data(), nb_ov.nbytes());
            }
            for (int c = 0; c <= ans_chunk; ++c) {
                auto buf = chunk_buf(seq, c);
                if (c == ans_chunk) for (int s = ans_slot + 2; s < S; ++s) buf[s] = 4;
                b->copy_h2d(ids.ptr, buf.data(), ids.nbytes());
                bool cap = (c == ans_chunk); // capture AST topology on the fact-present answer chunk
                bool do_ov = (nbr_override && c == iv_chunk);
                sx.infer_chunk(ids, gen.H_s, gen.pos_s, gen.z_s, gen.act_s, gen.F_s, logits, *gen.scratch_arena,
                               c < ans_chunk, do_ov ? nb_ov : Tensor(),
                               cap ? &we_t : nullptr, cap ? &nbr_t : nullptr);
                if (cap) {
                    nbr = b->to_host_vec<int32_t>(nbr_t);
                    auto web = b->to_host_vec<uint16_t>(we_t);
                    we.resize(web.size()); for (size_t i = 0; i < web.size(); ++i) we[i] = bf16u(web[i]);
                }
            }
            auto lgb = b->to_host_vec<uint16_t>(logits);
            int off = (ans_slot + 1) * V;
            lg.assign(V, 0.f);
            for (int v = 0; v < V; ++v) lg[v] = bf16u(lgb[off + v]);
            if (nb_ov.ptr) b->free_raw(nb_ov.ptr);
            b->free_raw(nbr_t.ptr); b->free_raw(we_t.ptr); b->free_raw(logits.ptr); b->free_raw(ids.ptr);
        };
        auto l2 = [&](const std::vector<float>& a, const std::vector<float>& c) {
            double d2 = 0; for (size_t i = 0; i < a.size(); ++i) { double x = a[i] - c[i]; d2 += x * x; }
            return std::sqrt(d2);
        };
        auto ldelta = [&](const std::vector<float>& lg) { return (double)lg[id_bj] - (double)lg[id_sh]; };

        int iv_chunk = std::max(0, ans_chunk - 1);
        std::vector<float> lgA, lgB, weA, weB;
        std::vector<int32_t> nbrA, nbrB;
        run_ans(ta, nullptr, iv_chunk, lgA, nbrA, weA);
        auto actA = b->to_host_vec<int32_t>(gen.act_s);
        run_ans(tb, nullptr, iv_chunk, lgB, nbrB, weB);
        int edge_diff = 0; double we_l2 = 0;
        for (size_t i = 0; i < nbrA.size(); ++i) if (nbrA[i] != nbrB[i]) ++edge_diff;
        for (size_t i = 0; i < weA.size(); ++i) we_l2 += (weA[i] - weB[i]) * (weA[i] - weB[i]);

        // Counterfactual edge intervention on probe A: remove max-weight edge per active row,
        // replace with a deterministic alternative node (excluding active source and self).
        auto& act = actA;
        std::vector<int32_t> nbr_rm = nbrA, nbr_inj = nbrA;
        for (int a = 0; a < A; ++a) {
            int best = 0; float bv = weA[a * K];
            for (int k = 1; k < K; ++k) if (weA[a * K + k] > bv) { bv = weA[a * K + k]; best = k; }
            int gi = act[a];
            int alt = (gi * 7 + 13) % N; if (alt == gi) alt = (alt + 1) % N;
            nbr_rm[a * K + best] = alt;
            int alt2 = (gi * 11 + 29) % N; if (alt2 == gi || alt2 == alt) alt2 = (alt2 + 3) % N;
            nbr_inj[a * K + best] = alt2;
        }
        std::vector<float> lg_rm, lg_inj, we_tmp;
        std::vector<int32_t> nbr_tmp;
        run_ans(ta, &nbr_rm, iv_chunk, lg_rm, nbr_tmp, we_tmp);
        run_ans(ta, &nbr_inj, iv_chunk, lg_inj, nbr_tmp, we_tmp);
        double rm_l2 = l2(lgA, lg_rm), inj_l2 = l2(lgA, lg_inj);
        uint64_t wh1 = weight_hash(b, sx.pool);

        std::ofstream fo(out);
        fo << "{\"ckpt\":\"" << jstr(ckpt) << "\",\"params\":" << sx.pool.total_params()
           << "\"whash\":\"" << std::hex << wh0 << "\",\"readonly_ok\":" << (wh0 == wh1 ? "true" : "false") << std::dec
           << ",\"A\":" << A << ",\"K\":" << K << ",\"ans_chunk\":" << ans_chunk << ",\"iv_chunk\":" << iv_chunk
           << ",\"fact_AB_edge_diff\":" << edge_diff
           << ",\"fact_AB_edge_diff_frac\":" << (double)edge_diff / (double)nbrA.size()
           << ",\"fact_AB_wedge_l2\":" << std::sqrt(we_l2)
           << ",\"delta_A\":" << ldelta(lgA) << ",\"delta_B\":" << ldelta(lgB)
           << ",\"cf_remove_top_l2\":" << rm_l2 << ",\"cf_remove_top_delta\":" << ldelta(lg_rm)
           << ",\"cf_inject_alt_l2\":" << inj_l2 << ",\"cf_inject_alt_delta\":" << ldelta(lg_inj)
           << "}\n";
        printf("[e2-ast] READONLY=%s edge_diff=%d/%zu wedge_l2=%.4f delta_A=%.4f delta_B=%.4f cf_rm_l2=%.3f cf_inj_l2=%.3f\n",
               wh0 == wh1 ? "OK" : "FAIL", edge_diff, nbrA.size(), std::sqrt(we_l2),
               ldelta(lgA), ldelta(lgB), rm_l2, inj_l2);
        gen.release(b);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[e2-ast] ERROR: %s\n", e.what());
        return 1;
    }
}

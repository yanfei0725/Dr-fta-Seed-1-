// P5-CAUSAL-ROUTING: strictly read-only causal intervention on fact-conditioned routing.
// Uses public NativeGenerator / SXPLModel::infer_chunk only; never updates weights or architecture.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <algorithm>
#include <tuple>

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

struct StateSnap {
    std::vector<uint16_t> H, P, Z, F;   // BF16 raw bits
    std::vector<int32_t> act;
};

static void weight_hash(Backend* b, TensorPool& pool, uint64_t& h, double& s1) {
    h = 1469598103934665603ull; s1 = 0.0;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) {
            s1 += (double)x;
            uint32_t u; std::memcpy(&u, &x, 4);
            h ^= u; h *= 1099511628211ull;
        }
    }
}

static float bf16u(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16; float f; std::memcpy(&f, &v, 4); return f;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KV args(argc, argv);
        std::string ckpt = args.gs("ckpt"), out = args.gs("out");
        std::string pa = args.gs("pa"), pb = args.gs("pb");
        if (ckpt.empty() || out.empty() || pa.empty() || pb.empty())
            throw std::runtime_error("ckpt/out/pa/pb required");
        std::vector<int> ta = parse_ints(pa), tb = parse_ints(pb);
        if (ta.size() != tb.size()) throw std::runtime_error("probe lengths differ");
        int L = (int)ta.size();
        uint64_t seed = 20261214;

        HipBackend hip_b; Backend* b = &hip_b;
        ModelConfig mcfg;
        SXPLModel sx; sx.init(b, mcfg, seed, true);
        sx.configure_arenas(512ULL << 20, 128ULL << 20, 2ULL << 30, 256ULL << 20);
        load_sxw(ckpt, b, sx.pool);
        sx.pool.refresh_bf16_shadows(b);
        NativeGenerator gen; gen.init(b, sx);
        Tokenizer tok; tok.load("K:/SXPL4D/tokenizer/sxpl_bpe.txt");
        uint64_t wh0 = 0; double ws0 = 0;
        weight_hash(b, sx.pool, wh0, ws0);

        const int S = mcfg.chunk_size, V = mcfg.vocab, N = sx.cur_N, A = mcfg.active_nodes;
        const int Ds = mcfg.state_width, fd = mcfg.fiber_dim;
        int nch = (L + S - 1) / S;
        int ans_pos = L - 2; // position of <ans>
        int ans_chunk = ans_pos / S, ans_slot = ans_pos % S;
        int id_bj = 5433, id_sh = 7020;

        auto get_state = [&]() {
            StateSnap st;
            st.H = b->to_host_vec<uint16_t>(gen.H_s);
            st.P = b->to_host_vec<uint16_t>(gen.pos_s);
            st.Z = b->to_host_vec<uint16_t>(gen.z_s);
            st.F = b->to_host_vec<uint16_t>(gen.F_s);
            st.act = b->to_host_vec<int32_t>(gen.act_s);
            return st;
        };
        auto set_state = [&](const StateSnap& st) {
            b->copy_h2d(gen.H_s.ptr, st.H.data(), st.H.size() * 2);
            b->copy_h2d(gen.pos_s.ptr, st.P.data(), st.P.size() * 2);
            b->copy_h2d(gen.z_s.ptr, st.Z.data(), st.Z.size() * 2);
            b->copy_h2d(gen.F_s.ptr, st.F.data(), st.F.size() * 2);
            b->copy_h2d(gen.act_s.ptr, st.act.data(), st.act.size() * 4);
        };
        auto chunk_buf = [&](const std::vector<int>& seq, int cc) {
            std::vector<int32_t> buf(S, 4);
            for (int s = 0; s < S; ++s) {
                int i = cc * S + s;
                if (i < L) buf[s] = seq[i];
            }
            return buf;
        };
        auto run_to_chunk = [&](const std::vector<int>& seq, int cc) {
            gen.reset_state(b, sx);
            for (int c = 0; c < cc; ++c) gen.commit_chunk(b, sx, chunk_buf(seq, c));
            return get_state();
        };
        auto answer_logits = [&](const std::vector<int>& seq, int cc, const StateSnap* st, int fill_pos) {
            gen.reset_state(b, sx);
            for (int c = 0; c < cc; ++c) gen.commit_chunk(b, sx, chunk_buf(seq, c));
            if (st) set_state(*st);
            auto buf = chunk_buf(seq, cc);
            for (int s = fill_pos; s < S; ++s) buf[s] = 4;
            return gen.partial_chunk_logits(b, sx, buf, fill_pos);
        };
        auto diff_bf16 = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& c) {
            double d2 = 0, na = 0; int64_t nz = 0, maxu = 0;
            for (size_t i = 0; i < a.size() && i < c.size(); ++i) {
                int du = (int)a[i] - (int)c[i];
                if (du != 0) { ++nz; maxu = std::max<int64_t>(maxu, (int64_t)std::abs(du)); }
                double x = bf16u(a[i]), y = bf16u(c[i]);
                d2 += (x - y) * (x - y); na += x * x;
            }
            return std::make_tuple(std::sqrt(d2), std::sqrt(d2) / (std::sqrt(na) + 1e-12), nz, maxu);
        };
        auto ldelta = [&](const std::vector<float>& lg) { return (double)lg[id_bj] - (double)lg[id_sh]; };
        auto l2 = [&](const std::vector<float>& a, const std::vector<float>& c) {
            double d2 = 0, dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size() && i < c.size(); ++i) {
                double x = a[i], y = c[i];
                d2 += (x - y) * (x - y); dot += x * y; na += x * x; nb += y * y;
            }
            return std::make_tuple(std::sqrt(d2), dot / (std::sqrt(na * nb) + 1e-12));
        };

        std::ofstream fo(out);
        fo << "{\"ckpt\":\"" << jesc(ckpt) << "\",\"params\":" << sx.pool.total_params()
           << ",\"L\":" << L << ",\"n_chunks\":" << nch << ",\"ans_pos\":" << ans_pos
           << ",\"ans_chunk\":" << ans_chunk << ",\"ans_slot\":" << ans_slot << ",\"whash\":\"" << wh0 << "\"";

        // E1: per-chunk divergence (which chunk first carries the fact difference)
        fo << ",\"E1_per_chunk\":[";
        for (int c = 0; c <= ans_chunk; ++c) {
            auto sa = run_to_chunk(ta, c + 1), sb = run_to_chunk(tb, c + 1);
            auto dh = diff_bf16(sa.H, sb.H), dz = diff_bf16(sa.Z, sb.Z), df = diff_bf16(sa.F, sb.F);
            int actd = 0; for (size_t i = 0; i < sa.act.size() && i < sb.act.size(); ++i) actd += (sa.act[i] != sb.act[i]);
            if (c) fo << ',';
            fo << "{\"chunk\":" << c + 1 << ",\"H_l2\":\"" << std::get<0>(dh)
               << "\",\"H_rel\":\"" << std::get<1>(dh) << "\",\"H_nz\":" << std::get<2>(dh)
               << ",\"Z_rel\":\"" << std::get<1>(dz) << "\",\"F_rel\":\"" << std::get<1>(df)
               << "\",\"act_diff\":" << actd;
            if (c < ans_chunk) {
                int fl = std::min(S, L - (c + 1) * S);
                auto la = answer_logits(ta, c + 1, &sa, fl), lb = answer_logits(tb, c + 1, &sb, fl);
                auto dl = l2(la, lb);
                fo << ",\"logits_l2\":\"" << std::get<0>(dl)
                   << "\",\"logits_cos\":\"" << std::get<1>(dl)
                   << "\",\"delta_A\":\"" << ldelta(la) << "\",\"delta_B\":\"" << ldelta(lb) << "\"}";
            } else {
                fo << ",\"state_only\":true}";
            }
        }
        fo << ']';

        // state at chunk boundary just before answer chunk
        StateSnap sA = run_to_chunk(ta, ans_chunk), sB = run_to_chunk(tb, ans_chunk);
        auto lgA = answer_logits(ta, ans_chunk, &sA, ans_slot + 1);
        auto lgB = answer_logits(tb, ans_chunk, &sB, ans_slot + 1);
        fo << ",\"baseline\":{\"delta_A\":\"" << ldelta(lgA) << "\",\"delta_B\":\"" << ldelta(lgB)
           << "\",\"logitA_bj\":\"" << lgA[id_bj] << "\",\"logitA_sh\":\"" << lgA[id_sh]
           << "\",\"logitB_bj\":\"" << lgB[id_bj] << "\",\"logitB_sh\":\"" << lgB[id_sh] << "\"}";

        // E2: AGE / active-node routing causal test
        auto alt_act = sA.act;
        for (int i = 0; i < (int)alt_act.size(); ++i) alt_act[i] = (i < A) ? (A - 1 - i) : alt_act[i];
        StateSnap sAlt = sA; sAlt.act = alt_act;
        auto lgAlt = answer_logits(ta, ans_chunk, &sAlt, ans_slot + 1);
        auto dAlt = l2(lgA, lgAlt);
        // swap A's act into B (cross-condition routing only)
        StateSnap sBact = sB; sBact.act = sA.act;
        auto lgBact = answer_logits(tb, ans_chunk, &sBact, ans_slot + 1);
        auto dBact = l2(lgB, lgBact);
        fo << ",\"E2_routing\":{\"alt_act_logits_l2\":\"" << std::get<0>(dAlt)
           << "\",\"alt_act_logits_cos\":\"" << std::get<1>(dAlt)
           << "\",\"alt_act_delta\":\"" << ldelta(lgAlt)
           << "\",\"cross_act_logits_l2\":\"" << std::get<0>(dBact) << "\"}";

        // E3: state patching (full H, node subsets, dimension subsets)
        auto patch_H = [&](const StateSnap& base, const StateSnap& donor, int node_lo, int node_hi, int d_lo, int d_hi) {
            StateSnap r = base;
            for (int n = node_lo; n < node_hi && n < N; ++n) {
                for (int d = d_lo; d < d_hi && d < Ds; ++d) {
                    size_t idx = ((size_t)n * Ds + d);
                    r.H[idx] = donor.H[idx];
                }
            }
            return r;
        };
        auto do_patch = [&](const StateSnap& base, const StateSnap& donor, int nlo, int nhi, int dlo, int dhi) {
            StateSnap p = patch_H(base, donor, nlo, nhi, dlo, dhi);
            auto lg = answer_logits(ta, ans_chunk, &p, ans_slot + 1); // base is A input
            return std::make_tuple(ldelta(lg), std::get<0>(l2(lgA, lg)), lg);
        };
        std::vector<float> lgFullB, lgActiveB, lgInactiveB, lgLoB, lgHiB;
        double dFullB, dActiveB, dInactiveB, dLoB, dHiB;
        // donor B into A
        std::tie(dFullB, std::ignore, lgFullB) = do_patch(sA, sB, 0, N, 0, Ds);
        std::vector<int32_t> actset(A, 0);
        for (int i = 0; i < A; ++i) actset[i] = sA.act[i];
        StateSnap pAct = sA;
        for (int n = 0; n < N; ++n) {
            bool isact = std::find(actset.begin(), actset.end(), n) != actset.end();
            for (int d = 0; d < Ds; ++d) {
                size_t idx = (size_t)n * Ds + d;
                if (isact) pAct.H[idx] = sB.H[idx];
            }
        }
        auto lgActB = answer_logits(ta, ans_chunk, &pAct, ans_slot + 1);
        dActiveB = std::get<0>(l2(lgA, lgActB));
        StateSnap pInact = sA;
        for (int n = 0; n < N; ++n) {
            bool isact = std::find(actset.begin(), actset.end(), n) != actset.end();
            for (int d = 0; d < Ds; ++d) {
                size_t idx = (size_t)n * Ds + d;
                if (!isact) pInact.H[idx] = sB.H[idx];
            }
        }
        auto lgInactB = answer_logits(ta, ans_chunk, &pInact, ans_slot + 1);
        dInactiveB = std::get<0>(l2(lgA, lgInactB));
        std::tie(dLoB, std::ignore, lgLoB) = do_patch(sA, sB, 0, N, 0, Ds / 2);
        std::tie(dHiB, std::ignore, lgHiB) = do_patch(sA, sB, 0, N, Ds / 2, Ds);
        fo << ",\"E3_patch_B_into_A\":{\"full_delta\":\"" << dFullB
           << "\",\"full_logits_l2\":\"" << std::get<0>(l2(lgA, lgFullB))
           << "\",\"active_nodes_delta\":\"" << ldelta(lgActB) << "\",\"active_nodes_logits_l2\":\"" << dActiveB
           << "\",\"inactive_nodes_delta\":\"" << ldelta(lgInactB) << "\",\"inactive_nodes_logits_l2\":\"" << dInactiveB
           << "\",\"dim_lo_delta\":\"" << dLoB << "\",\"dim_hi_delta\":\"" << dHiB << "\"}";

        // reverse: donor A into B
        StateSnap pFullA = sB; pFullA.H = sA.H;
        auto lgFullA = answer_logits(tb, ans_chunk, &pFullA, ans_slot + 1);
        fo << ",\"E3_patch_A_into_B\":{\"full_delta\":\"" << ldelta(lgFullA)
           << "\",\"full_logits_l2\":\"" << std::get<0>(l2(lgB, lgFullA)) << "\"}";

        // E4: top differing tokens at <ans> position
        auto jesc_bytes = [](const std::string& s) {
            std::string o; char buf[8];
            for (unsigned char c : s) {
                if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') o += (char)c;
                else { std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c); o += buf; }
            }
            return o;
        };
        std::vector<std::pair<double, int>> df;
        for (int v = 0; v < V; ++v) df.push_back({std::abs((double)lgA[v] - (double)lgB[v]), v});
        std::sort(df.begin(), df.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        fo << ",\"E4_top_diff_tokens\":[";
        for (int i = 0; i < 10; ++i) {
            if (i) fo << ',';
            int id = df[i].second;
            std::string txt = tok.decode(std::vector<int32_t>{id}, true);
            fo << "{\"id\":" << id << ",\"absdiff\":\"" << df[i].first
               << "\",\"A\":\"" << lgA[id] << "\",\"B\":\"" << lgB[id]
               << "\",\"text\":\"" << jesc_bytes(txt) << "\"}";
        }
        fo << ']';

        uint64_t wh1 = 0; double ws1 = 0;
        weight_hash(b, sx.pool, wh1, ws1);
        if (wh1 != wh0 || std::abs(ws1 - ws0) > 1e-4) throw std::runtime_error("READONLY VIOLATION");
        fo << ",\"readonly_ok\":true}\n";
        printf("[p5] READONLY_OK whash=%llu L=%d nch=%d ans_chunk=%d\n",
               (unsigned long long)wh1, L, nch, ans_chunk);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[p5] ERROR: %s\n", ex.what());
        return 1;
    }
}

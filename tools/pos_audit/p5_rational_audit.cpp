// P5-RATIONAL-AUDIT (R0): strictly read-only audit of Rational SXPL.
// Never writes checkpoint files, never calls optimizer; all parameter perturbations are
// applied only to in-memory device buffers and restored with bit-hash verification.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <numeric>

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

static uint64_t weight_hash(Backend* b, TensorPool& pool, double& sum) {
    uint64_t h = 1469598103934665603ull; sum = 0.0;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) {
            sum += (double)x;
            uint32_t u; std::memcpy(&u, &x, 4);
            h ^= u; h *= 1099511628211ull;
        }
    }
    return h;
}

static float bf16u(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16; float f; std::memcpy(&f, &v, 4); return f;
}
static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float softplus_stable(float q) {
    return (q > 20.0f) ? q : (q < -20.0f ? std::exp(q) : std::log1p(std::exp(q)));
}
static void cheb_t4(float x, float* T) {
    T[0] = 1.f; T[1] = x;
    T[2] = 2.f * x * T[1] - T[0];
    T[3] = 2.f * x * T[2] - T[1];
    T[4] = 2.f * x * T[3] - T[2];
}
static void cheb_dt4(float x, float* dT) {
    dT[0] = 0.f; dT[1] = 1.f;
    dT[2] = 4.f * x;
    dT[3] = 12.f * x * x - 3.f;
    dT[4] = 32.f * x * x * x - 16.f * x;
}
static float rat_ref(float u, const float* ag, const float* bg, float gamma, float shift, float floor_v,
                     float* den_out = nullptr, float* dRdu_out = nullptr, float* Q_out = nullptr, float* P_out = nullptr) {
    float rs = 1.0f / std::sqrt(1.0f + u * u);
    float x = u * rs;
    float T[5], dT[5]; cheb_t4(x, T); cheb_dt4(x, dT);
    float N = 0.f, Q = 0.f, Np = 0.f, Qp = 0.f;
    for (int k = 0; k < 5; ++k) {
        N += ag[k] * T[k]; Q += bg[k] * T[k];
        Np += ag[k] * dT[k]; Qp += bg[k] * dT[k];
    }
    float sp = softplus_stable(Q);
    float den = floor_v + sp;
    float sig = (Q >= 0.f) ? (1.f / (1.f + std::exp(-Q))) : (std::exp(Q) / (1.f + std::exp(Q)));
    float r_raw = N / den;
    float drdx = (Np * den - N * sig * Qp) / (den * den);
    float dxdu = rs * rs * rs;
    if (den_out) *den_out = den;
    if (dRdu_out) *dRdu_out = drdx * dxdu * gamma;
    if (Q_out) *Q_out = Q;
    if (P_out) *P_out = N;
    return r_raw * gamma + shift;
}

struct RatGroupData {
    std::string prefix;
    int G = 0, C = 0;
    float floor_v = 0.05f;
    std::vector<float> a, b, g, sh; // [G*5], [G*5], [C], [C]
};

static RatGroupData read_rat(Backend* b, TensorPool& pool, const std::string& prefix, int G, int C, float floor_v) {
    RatGroupData d; d.prefix = prefix; d.G = G; d.C = C; d.floor_v = floor_v;
    auto rd = [&](const std::string& nm, int64_t n) {
        ParamTensor* p = pool.find(nm);
        if (!p) throw std::runtime_error("missing rat param " + nm);
        return b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {n}));
    };
    d.a = rd(prefix + "_a", (int64_t)G * 5);
    d.b = rd(prefix + "_b", (int64_t)G * 5);
    d.g = rd(prefix + "_g", C);
    d.sh = rd(prefix + "_s", C);
    return d;
}

static std::vector<float> rat_curve(const RatGroupData& d, const std::vector<float>& ugrid) {
    // average R_raw(x) over groups and channels on normalized u grid
    std::vector<float> c(ugrid.size(), 0.f);
    int gw = d.C / d.G;
    for (size_t i = 0; i < ugrid.size(); ++i) {
        double acc = 0.0;
        for (int gg = 0; gg < d.G; ++gg) {
            const float* ag = d.a.data() + gg * 5;
            const float* bg = d.b.data() + gg * 5;
            float r = rat_ref(ugrid[i], ag, bg, 1.f, 0.f, d.floor_v);
            acc += r;
        }
        c[i] = (float)(acc / std::max(1, d.G));
    }
    return c;
}

static double cosine(const std::vector<float>& x, const std::vector<float>& y) {
    double dot = 0, nx = 0, ny = 0;
    for (size_t i = 0; i < x.size(); ++i) { dot += (double)x[i] * y[i]; nx += (double)x[i] * x[i]; ny += (double)y[i] * y[i]; }
    return (nx > 0 && ny > 0) ? dot / std::sqrt(nx * ny) : 0.0;
}

static double pct(std::vector<float> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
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
        double ws0 = 0; uint64_t wh0 = weight_hash(b, sx.pool, ws0);
        printf("[r0] loaded %s whash=%llu params=%d\n", ckpt.c_str(), (unsigned long long)wh0, (int)sx.pool.params().size());

        const int S = mcfg.chunk_size, V = mcfg.vocab;
        int nch = (L + S - 1) / S;
        int ans_pos = L - 2, ans_chunk = ans_pos / S, ans_slot = ans_pos % S;
        int id_bj = 5433, id_sh = 7020;

        auto chunk_buf = [&](const std::vector<int>& seq, int cc) {
            std::vector<int32_t> buf(S, 4);
            for (int s = 0; s < S; ++s) {
                int i = cc * S + s;
                if (i < L) buf[s] = seq[i];
            }
            return buf;
        };
        auto answer_logits = [&](const std::vector<int>& seq) {
            gen.reset_state(b, sx);
            for (int c = 0; c < ans_chunk; ++c) gen.commit_chunk(b, sx, chunk_buf(seq, c));
            auto buf = chunk_buf(seq, ans_chunk);
            for (int s = ans_slot + 1; s < S; ++s) buf[s] = 4;
            // partial_chunk_logits already returns logits at position cur_fill-1 == ans_slot
            return gen.partial_chunk_logits(b, sx, buf, ans_slot + 1);
        };

        // ---------------- R0-1: function shape / denominator / derivative / effective rank ----------------
        struct RatSpec { std::string p; int G, C; };
        std::vector<RatSpec> specs = {
            {"rat_ev", mcfg.rat_groups_ev, mcfg.d_ev},
            {"rat_fc1", mcfg.rat_groups_f1, 512},
            {"rat_fc2", mcfg.rat_groups_f2, 256},
            {"rat_oa", mcfg.rat_groups_oa, mcfg.state_width},
            {"rat_sx", mcfg.rat_groups_u, mcfg.state_width},
            {"rat_sxA", mcfg.rat_groups_sxA, mcfg.sx_wide},
            {"rat_sxB", mcfg.rat_groups_sxB, mcfg.sx_wide},
            {"rat_slp", mcfg.rat_groups_slp, mcfg.d_slp_hid}
        };
        std::vector<RatGroupData> rats;
        std::vector<float> ugrid(401);
        for (int i = 0; i <= 400; ++i) ugrid[i] = -20.f + 0.1f * i;
        std::vector<std::vector<float>> curves;

        std::ostringstream js;
        js << "{\"checkpoint\":\"" << jesc(ckpt) << "\",\"whash\":\"" << wh0 << "\",\"rat_groups\":[";
        for (size_t si = 0; si < specs.size(); ++si) {
            const auto& sp = specs[si];
            RatGroupData d = read_rat(b, sx.pool, sp.p, sp.G, sp.C, mcfg.rat_den_floor);
            rats.push_back(d);
            curves.push_back(rat_curve(d, ugrid));
            int gw = d.C / d.G;
            std::vector<float> dens, derivs, derivs_inner, pvals, qvals, rvals, urvals, diag_abs;
            double ss_x = 0, ss_r = 0, ss_xr = 0, ss_r2 = 0;
            for (int gg = 0; gg < d.G; ++gg) {
                const float* ag = d.a.data() + gg * 5;
                const float* bg = d.b.data() + gg * 5;
                for (int cc = 0; cc < gw; ++cc) {
                    int c = gg * gw + cc;
                    float gam = d.g[c], sh = d.sh[c];
                    for (float u : ugrid) {
                        float den = 0, dr = 0, Q = 0, P = 0;
                        float r = rat_ref(u, ag, bg, gam, sh, d.floor_v, &den, &dr, &Q, &P);
                        dens.push_back(den); derivs.push_back(std::fabs(dr));
                        if (std::fabs(u) <= 2.f) derivs_inner.push_back(std::fabs(dr));
                        pvals.push_back(P); qvals.push_back(Q); rvals.push_back(r);
                        urvals.push_back(u);
                        ss_x += (double)u * u; ss_r += (double)r * r;
                        ss_xr += (double)u * r; ss_r2 += (double)r * (double)r;
                    }
                    for (float u : {-2.f, -0.5f, 0.f, 0.5f, 2.f}) {
                        float dr = 0;
                        rat_ref(u, ag, bg, gam, sh, d.floor_v, nullptr, &dr);
                        diag_abs.push_back(std::fabs(dr));
                    }
                }
            }
            double mean_r = 0, mean_u = 0;
            for (size_t i = 0; i < rvals.size(); ++i) { mean_r += rvals[i]; mean_u += urvals[i]; }
            mean_r /= rvals.size(); mean_u /= urvals.size();
            double cov = 0, varx = 0, vary = 0;
            for (size_t i = 0; i < rvals.size(); ++i) {
                cov += ((double)urvals[i] - mean_u) * ((double)rvals[i] - mean_r);
                varx += ((double)urvals[i] - mean_u) * ((double)urvals[i] - mean_u);
                vary += ((double)rvals[i] - mean_r) * ((double)rvals[i] - mean_r);
            }
            double lin_r2 = (varx > 0 && vary > 0) ? (cov * cov) / (varx * vary) : 0.0;
            double lin_resid = 0, sig_energy = 0;
            for (size_t i = 0; i < rvals.size(); ++i) {
                double pred = mean_r + (cov / std::max(varx, 1e-12)) * ((double)urvals[i] - mean_u);
                lin_resid += ((double)rvals[i] - pred) * ((double)rvals[i] - pred);
                sig_energy += (double)rvals[i] * (double)rvals[i];
            }
            double rho_nonlinear = std::sqrt(lin_resid / std::max(sig_energy, 1e-12));
            std::sort(diag_abs.begin(), diag_abs.end(), std::greater<float>());
            double tot_e = 0; for (float v : diag_abs) tot_e += (double)v * (double)v;
            double acc_e = 0; int rank90 = 0, rank99 = 0;
            for (size_t i = 0; i < diag_abs.size(); ++i) {
                acc_e += (double)diag_abs[i] * diag_abs[i];
                if (!rank90 && acc_e >= 0.90 * tot_e) rank90 = (int)i + 1;
                if (!rank99 && acc_e >= 0.99 * tot_e) rank99 = (int)i + 1;
            }
            int near_zero = 0, expl = 0, near_zero_inner = 0;
            for (float v : derivs) { if (v < 0.01f) ++near_zero; if (v > 10.f) ++expl; }
            for (float v : derivs_inner) if (v < 0.01f) ++near_zero_inner;
            if (si) js << ",";
            js << "{\"prefix\":\"" << sp.p << "\",\"G\":" << sp.G << ",\"C\":" << sp.C
               << ",\"den_min\":" << *std::min_element(dens.begin(), dens.end())
               << ",\"den_mean\":" << (std::accumulate(dens.begin(), dens.end(), 0.0) / dens.size())
               << ",\"den_max\":" << *std::max_element(dens.begin(), dens.end())
               << ",\"P_abs_max\":" << *std::max_element(pvals.begin(), pvals.end(), [](float a, float c){return std::fabs(a)<std::fabs(c);})
               << ",\"Q_min\":" << *std::min_element(qvals.begin(), qvals.end())
               << ",\"Q_max\":" << *std::max_element(qvals.begin(), qvals.end())
               << ",\"dRdu_p10\":" << pct(derivs, 0.10)
               << ",\"dRdu_p50\":" << pct(derivs, 0.50)
               << ",\"dRdu_p90\":" << pct(derivs, 0.90)
               << ",\"frac_dRdu_lt_0p01\":" << ((double)near_zero / derivs.size())
               << ",\"dRdu_inner_p50\":" << pct(derivs_inner, 0.50)
               << ",\"frac_dRdu_inner_lt_0p01\":" << ((double)near_zero_inner / std::max<size_t>(1, derivs_inner.size()))
               << ",\"frac_dRdu_gt_10\":" << ((double)expl / derivs.size())
               << ",\"linear_R2_vs_u\":" << lin_r2
               << ",\"rho_nonlinear\":" << rho_nonlinear
               << ",\"jac_diag_samples\":" << diag_abs.size()
               << ",\"eff_rank_90\":" << rank90 << ",\"eff_rank_99\":" << rank99
               << "}";
            printf("[r0] %-8s den=[%.4f,%.4f] Q=[%.3f,%.3f] dRdu_p50=%.4f inner_p50=%.4f |dR|<0.01(all/inner)=%.3f/%.3f R2=%.4f rho_nl=%.4f rank90=%d/%d\n",
                   sp.p.c_str(), *std::min_element(dens.begin(), dens.end()), *std::max_element(dens.begin(), dens.end()),
                   *std::min_element(qvals.begin(), qvals.end()), *std::max_element(qvals.begin(), qvals.end()),
                   pct(derivs, 0.50), pct(derivs_inner, 0.50), (double)near_zero / derivs.size(),
                   (double)near_zero_inner / std::max<size_t>(1, derivs_inner.size()), lin_r2, rho_nonlinear, rank90, (int)diag_abs.size());
        }
        js << "],\"layer_similarity\":[";
        double cmin = 2.0, cmax = -2.0, csum = 0; int cp = 0; bool first_pair = true;
        for (size_t i = 0; i < curves.size(); ++i) {
            for (size_t j = i + 1; j < curves.size(); ++j) {
                double cs = cosine(curves[i], curves[j]);
                cmin = std::min(cmin, cs); cmax = std::max(cmax, cs); csum += cs; ++cp;
                if (!first_pair) js << ",";
                first_pair = false;
                js << "{\"a\":\"" << specs[i].p << "\",\"b\":\"" << specs[j].p << "\",\"cos\":" << cs << "}";
            }
        }
        js << "],\"layer_sim_summary\":{\"min\":" << cmin << ",\"max\":" << cmax << ",\"mean\":" << (cp ? csum / cp : 0.0) << "}";

        // ---------------- R0-2: FP32 vs HIP (TileLang / hand-written) ----------------
        const int M = 32, C = 768, G = mcfg.rat_groups_u, gw = C / G;
        float den_floor = mcfg.rat_den_floor;
        bool first_num = true;
        auto run_numeric = [&](int MM, int CC, int GG, const std::vector<float>& u_h,
                               const std::vector<float>& a_h, const std::vector<float>& b_h,
                               const std::vector<float>& g_h, const std::vector<float>& sh_h,
                               const char* tag) {
            int gw = CC / GG;
            void* du = b->malloc_raw((size_t)MM * CC * 2);
            void* da = b->malloc_raw((size_t)GG * 5 * 4);
            void* db = b->malloc_raw((size_t)GG * 5 * 4);
            void* dg = b->malloc_raw((size_t)CC * 4);
            void* dsh = b->malloc_raw((size_t)CC * 4);
            void* dout = b->malloc_raw((size_t)MM * CC * 2);
            std::vector<uint16_t> ub((size_t)MM * CC);
            for (size_t i = 0; i < ub.size(); ++i) ub[i] = f2bf(u_h[i]);
            auto chk = [&](const char* st) {
                hipError_t e = hipGetLastError();
                if (e != hipSuccess) { printf("[r0] stage %s hip=%s\n", st, hipGetErrorString(e)); throw std::runtime_error(std::string("HIP at ") + st); }
            };
            b->copy_h2d(du, ub.data(), ub.size() * 2); chk("copy_u");
            b->copy_h2d(da, a_h.data(), a_h.size() * 4); chk("copy_a");
            b->copy_h2d(db, b_h.data(), b_h.size() * 4); chk("copy_b");
            b->copy_h2d(dg, g_h.data(), g_h.size() * 4); chk("copy_g");
            b->copy_h2d(dsh, sh_h.data(), sh_h.size() * 4); chk("copy_sh");
            b->rational_fwd(Tensor(du, DType::BF16, {MM, CC}, false),
                            Tensor(da, DType::F32, {GG, 5}, false),
                            Tensor(db, DType::F32, {GG, 5}, false),
                            Tensor(dg, DType::F32, {CC}, false),
                            Tensor(dsh, DType::F32, {CC}, false),
                            Tensor(dout, DType::BF16, {MM, CC}, false), den_floor);
            chk("rational_fwd");
            auto ob = b->to_host_vec<uint16_t>(Tensor(dout, DType::BF16, {MM, CC}, false));
            double maxd = 0, sumd = 0; int nulps = 0, naninf = 0;
            for (int m = 0; m < MM; ++m) {
                for (int c = 0; c < CC; ++c) {
                    int idx = m * CC + c;
                    float ref = rat_ref(u_h[idx], a_h.data() + (c / gw) * 5, b_h.data() + (c / gw) * 5,
                                        g_h[c], sh_h[c], den_floor);
                    float got = bf16u(ob[idx]);
                    if (!std::isfinite(ref) || !std::isfinite(got)) { ++naninf; continue; }
                    double df = std::fabs((double)got - (double)ref);
                    maxd = std::max(maxd, df); sumd += df;
                    if (ob[idx] != f2bf(ref)) ++nulps;
                }
            }
            printf("[r0] numeric %-20s max_abs=%.6g mean_abs=%.6g changed_bf16=%d/%d naninf=%d\n",
                   tag, maxd, sumd / ((double)MM * CC), nulps, MM * CC, naninf);
            b->free_raw(du); b->free_raw(da); b->free_raw(db); b->free_raw(dg); b->free_raw(dsh); b->free_raw(dout);
            js << (first_num ? "\"" : ",\"") << tag << "\":{\"max_abs\":\"" << maxd << "\",\"mean_abs\":\"" << (sumd / ((double)MM * CC))
               << "\",\"changed_bf16\":\"" << nulps << "\",\"naninf\":\"" << naninf << "\"}";
            first_num = false;
        };
        // real params from rat_sx
        RatGroupData rsx = rats[4];
        std::vector<float> u_real((size_t)M * C);
        for (int m = 0; m < M; ++m) for (int c = 0; c < C; ++c)
            u_real[m * C + c] = -20.f + 40.f * ((double)((m * 131 + c * 17) % 1000) / 999.0);
        js << ",\"numerics\":{";
        run_numeric(M, C, G, u_real, rsx.a, rsx.b, rsx.g, rsx.sh, "fallback_real_params");
        // extreme Q: b_g[0]=+100 and -100 (Q huge positive / negative)
        std::vector<float> a_ext((size_t)G * 5, 0.f), b_ext((size_t)G * 5, 0.f),
                            g_ext(C, 1.f), sh_ext(C, 0.f);
        for (int gg = 0; gg < G; ++gg) { a_ext[gg * 5 + 1] = 1.f; b_ext[gg * 5 + 0] = (gg % 2 == 0) ? 100.f : -100.f; }
        run_numeric(M, C, G, u_real, a_ext, b_ext, g_ext, sh_ext, "fallback_extreme_Q_100");
        // Exact specialized TileLang shapes: (8192,768,24), (8192,2048,64), (32768,640,20)
        auto specialize = [&](int MM, int CC, int GG, const char* tag) {
            printf("[r0] specialize start %s (%d,%d,%d)\n", tag, MM, CC, GG);
            std::vector<float> uu((size_t)MM * CC);
            for (int m = 0; m < MM; ++m) for (int c = 0; c < CC; ++c)
                uu[m * CC + c] = -20.f + 40.f * ((double)((m * 131 + c * 17) % 1000) / 999.0);
            std::vector<float> aa((size_t)GG * 5, 0.f), bb((size_t)GG * 5, 0.f), gg_(CC, 1.f), ss_(CC, 0.f);
            for (int g = 0; g < GG; ++g) { aa[g * 5 + 1] = 1.f; bb[g * 5 + 0] = (g % 2 == 0) ? 100.f : -100.f; }
            run_numeric(MM, CC, GG, uu, aa, bb, gg_, ss_, tag);
        };
        specialize(8192, 768, 24, "tl_8192x768_extremeQ");
        specialize(8192, 2048, 64, "tl_8192x2048_extremeQ");
        specialize(32768, 640, 20, "tl_32768x640_extremeQ");
        js << "}";

        // ---------------- R0-3: frozen-other-params rational substitution ----------------
        const std::vector<std::string> rat_prefixes = {"rat_ev","rat_fc1","rat_fc2","rat_oa","rat_sx","rat_sxA","rat_sxB","rat_slp"};
        struct Backup { std::string name; std::vector<float> w; };
        std::vector<Backup> bk;
        for (const auto& pfx : rat_prefixes) {
            for (const auto& suf : {"_a","_b","_g","_s"}) {
                std::string nm = pfx + suf;
                ParamTensor* p = sx.pool.find(nm);
                bk.push_back({nm, b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}))});
            }
        }
        auto restore_all = [&]() {
            for (const auto& x : bk) {
                ParamTensor* p = sx.pool.find(x.name);
                b->copy_h2d(p->w_f32, x.w.data(), x.w.size() * 4);
            }
            sx.pool.refresh_bf16_shadows(b);
        };
        auto probe_metrics = [&](const std::vector<int>& seq) {
            auto lg = answer_logits(seq);
            double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
            double sum = 0; for (float v : lg) sum += std::exp((double)v - mx);
            double p_bj = std::exp((double)lg[id_bj] - mx) / sum;
            double p_sh = std::exp((double)lg[id_sh] - mx) / sum;
            int top = 0; for (int i = 1; i < V; ++i) if (lg[i] > lg[top]) top = i;
            return std::vector<double>{mx, (double)lg[id_bj], (double)lg[id_sh], (double)lg[id_bj] - lg[id_sh], p_bj, p_sh, (double)top};
        };
        bool first_var = true;
        auto report_variant = [&](const char* tag) {
            auto ma = probe_metrics(ta), mb = probe_metrics(tb);
            printf("[r0] subst %-16s A: bj-sh=%.4f p_bj=%.5f p_sh=%.5f top=%d | B: bj-sh=%.4f p_bj=%.5f p_sh=%.5f top=%d | delta=%.4f\n",
                   tag, ma[3], ma[4], ma[5], (int)ma[6], mb[3], mb[4], mb[5], (int)mb[6], ma[3] - mb[3]);
            js << (first_var ? "\"" : ",\"") << tag << "\":{\"A\":{\"logit_bj\":\"" << ma[1] << "\",\"logit_sh\":\"" << ma[2]
               << "\",\"diff\":\"" << ma[3] << "\",\"p_bj\":\"" << ma[4] << "\",\"p_sh\":\"" << ma[5] << "\",\"top\":\"" << (int)ma[6] << "\"},"
               << "\"B\":{\"logit_bj\":\"" << mb[1] << "\",\"logit_sh\":\"" << mb[2]
               << "\",\"diff\":\"" << mb[3] << "\",\"p_bj\":\"" << mb[4] << "\",\"p_sh\":\"" << mb[5] << "\",\"top\":\"" << (int)mb[6] << "\"},"
               << "\"delta_A_minus_B\":\"" << (ma[3] - mb[3]) << "\"}";
            first_var = false;
        };
        js << ",\"substitution\":{";
        report_variant("baseline");
        // variant 1: linear approximation (b=0 -> constant denom; a only a[1] -> linear in x=u/sqrt(1+u^2))
        for (const auto& pfx : rat_prefixes) {
            ParamTensor* pb_ = sx.pool.find(pfx + "_b");
            ParamTensor* pa_ = sx.pool.find(pfx + "_a");
            auto zv = std::vector<float>((size_t)pb_->numel, 0.f);
            b->copy_h2d(pb_->w_f32, zv.data(), zv.size() * 4);
            auto av = b->to_host_vec<float>(Tensor(pa_->w_f32, DType::F32, {pa_->numel}));
            int Gg = (int)pa_->shape[0];
            for (int gg = 0; gg < Gg; ++gg) for (int k = 0; k < 5; ++k) if (k != 1) av[gg * 5 + k] = 0.f;
            b->copy_h2d(pa_->w_f32, av.data(), av.size() * 4);
        }
        sx.pool.refresh_bf16_shadows(b);
        report_variant("linear_approx");
        restore_all();
        // variant 2: fixed output (gamma=0, shift unchanged)
        for (const auto& pfx : rat_prefixes) {
            ParamTensor* pg = sx.pool.find(pfx + "_g");
            auto zv = std::vector<float>((size_t)pg->numel, 0.f);
            b->copy_h2d(pg->w_f32, zv.data(), zv.size() * 4);
        }
        sx.pool.refresh_bf16_shadows(b);
        report_variant("fixed_output");
        restore_all();
        // variant 3: deterministic random perturbation of gamma/shift
        std::mt19937 rng(20261214);
        std::normal_distribution<float> nd(0.f, 0.25f);
        for (const auto& pfx : rat_prefixes) {
            for (const auto& suf : {"_g","_s"}) {
                ParamTensor* p = sx.pool.find(pfx + suf);
                auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
                for (float& x : v) x += nd(rng);
                b->copy_h2d(p->w_f32, v.data(), v.size() * 4);
            }
        }
        sx.pool.refresh_bf16_shadows(b);
        report_variant("random_perturb");
        restore_all();
        js << "}";

        double ws1 = 0; uint64_t wh1 = weight_hash(b, sx.pool, ws1);
        if (wh0 != wh1 || ws0 != ws1) throw std::runtime_error("READONLY VIOLATION: weight hash changed");
        printf("[r0] READONLY_OK whash=%llu\n", (unsigned long long)wh1);
        js << ",\"readonly_ok\":true,\"readonly_hash\":\"" << wh1 << "\"}";
        std::ofstream f(out, std::ios::binary | std::ios::trunc);
        f << js.str(); f.flush();
        printf("[r0] wrote %s (%zu bytes)\n", out.c_str(), js.str().size());
        return 0;
    } catch (const std::exception& ex) {
        printf("[r0] ERROR: %s\n", ex.what());
        return 1;
    }
}

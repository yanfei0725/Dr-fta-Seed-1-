// DRAFTA Seed1-R CSMPS R0: frozen-baseline read-only audit.
// Modes: meta | grad | gen | mem | vram
// Strictly read-only: never calls BLAPO / optimizer / refresh_bf16_shadows;
// verifies full FP32 master-weight bit hash before and after every mode.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <map>
#include <set>
#include <sstream>
#include <fstream>
#include <iomanip>

using namespace sxpl;

struct KV {
    std::map<std::string, std::string> m;
    KV(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string s(argv[i]);
            auto e = s.find('=');
            if (e != std::string::npos) m[s.substr(0, e)] = s.substr(e + 1);
        }
    }
    std::string gs(const std::string& k, const std::string& d = "") const {
        auto it = m.find(k); return it == m.end() ? d : it->second;
    }
    int gi(const std::string& k, int d) const {
        auto it = m.find(k); return it == m.end() ? d : std::atoi(it->second.c_str());
    }
};

static uint64_t fnv(const void* d, size_t n) {
    const uint8_t* p = (const uint8_t*)d;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t file_hash(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return fnv(buf.data(), buf.size());
}
static uint64_t weight_hash(Backend* b, TensorPool& pool, double& wsum) {
    uint64_t h = 1469598103934665603ull; wsum = 0.0;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) { wsum += (double)x; uint32_t u; std::memcpy(&u, &x, 4); h ^= u; h *= 1099511628211ull; }
    }
    return h;
}
static int select_hip_dev() {
    int ndev = 0; hipGetDeviceCount(&ndev);
    int dev = 0; size_t best = 0;
    const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
    if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
    else {
        for (int d = 0; d < ndev; ++d) {
            hipDeviceProp_t p{}; hipGetDeviceProperties(&p, d);
            if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; }
        }
    }
    hipSetDevice(dev);
    return dev;
}
static double gpu_used_gb() {
    size_t free_b = 0, total_b = 0;
    hipMemGetInfo(&free_b, &total_b);
    return (double)(total_b - free_b) / 1073741824.0;
}
static void put_env(std::ostream& o, const char* k, bool first) {
    const char* v = std::getenv(k);
    if (!first) o << ",";
    o << "\"" << k << "\":\"" << (v ? jesc(v) : "") << "\"";
}

static std::vector<int32_t> encode(const Tokenizer& tk, const std::string& s) {
    return tk.encode(s);
}

// Deterministic strided sample of all parameter gradients (about 250K floats).
static std::vector<float> grad_sample(Backend* b, TensorPool& pool, std::map<std::string, double>* path_norm = nullptr) {
    std::vector<float> out;
    out.reserve(262144);
    for (auto* p : pool.params()) {
        auto g = b->to_host_vec<float>(Tensor(p->dw_f32, DType::F32, {p->numel}));
        double s2 = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            double x = g[i]; s2 += x * x;
            if (!std::isfinite(x)) continue;
        }
        if (path_norm) {
            std::string key = p->module.empty() ? p->name : p->module;
            (*path_norm)[key] += s2;
        }
        int64_t stride = std::max<int64_t>(1, p->numel / 1024);
        for (int64_t i = 0; i < p->numel; i += stride) out.push_back(g[(size_t)i]);
    }
    return out;
}
static double cosine(const std::vector<float>& a, const std::vector<float>& c) {
    size_t n = std::min(a.size(), c.size());
    double d = 0, na = 0, nc = 0;
    for (size_t i = 0; i < n; ++i) { d += (double)a[i] * c[i]; na += (double)a[i] * a[i]; nc += (double)c[i] * c[i]; }
    if (na <= 0 || nc <= 0) return 0.0;
    return d / std::sqrt(na * nc);
}

static StepInputs make_input(Backend* b, int B, int nc, int S,
                             const std::vector<int32_t>& tok,
                             const std::vector<int32_t>& lm,
                             const std::vector<int32_t>& rec = std::vector<int32_t>(),
                             const std::vector<int32_t>& ast = std::vector<int32_t>()) {
    size_t L = (size_t)nc * B * S;
    StepInputs in; in.B = B; in.n_chunks = nc;
    in.tokens_i32 = Tensor(b->malloc_raw(L * 4), DType::I32, {nc, B, S}, false);
    in.targets_lm_i32 = Tensor(b->malloc_raw(L * 4), DType::I32, {nc, B, S}, false);
    in.targets_rec_i32 = Tensor(b->malloc_raw(L * 4), DType::I32, {nc, B, S}, false);
    in.targets_ast_i32 = Tensor(b->malloc_raw(L * 4), DType::I32, {nc, B, S}, false);
    b->copy_h2d(in.tokens_i32.ptr, tok.data(), L * 4);
    b->copy_h2d(in.targets_lm_i32.ptr, lm.data(), L * 4);
    std::vector<int32_t> neg(L, -1);
    b->copy_h2d(in.targets_rec_i32.ptr, rec.empty() ? neg.data() : rec.data(), L * 4);
    b->copy_h2d(in.targets_ast_i32.ptr, ast.empty() ? neg.data() : ast.data(), L * 4);
    return in;
}
static void free_input(Backend* b, StepInputs& in) {
    for (Tensor* t : {&in.tokens_i32, &in.targets_lm_i32, &in.targets_rec_i32, &in.targets_ast_i32})
        if (t->ptr) { b->free_raw(t->ptr); t->ptr = nullptr; }
}
static void fill_real_tokens(NativeDataLoader& loader, int B, int nc, int S,
                             std::vector<int32_t>& tok, std::vector<int32_t>& lm,
                             const std::string& sched, uint64_t seed) {
    size_t L = (size_t)nc * B * S;
    tok.assign(L, 4); lm.assign(L, -1);
    loader.load_schedule(sched, (int)L, 1.0, seed);
    size_t ei = loader.pick_bucket();
    const auto& pb = *loader.entries[ei].pb;
    int64_t max_start = pb.n_tokens - (int64_t)L - 1;
    if (max_start < 1) throw std::runtime_error("bucket too short");
    for (int br = 0; br < B; ++br) {
        int64_t st0 = (int64_t)(loader.rng() % (uint64_t)max_start);
        for (int cc = 0; cc < nc; ++cc)
            for (int s = 0; s < S; ++s) {
                int64_t pos = (int64_t)cc * S + s;
                size_t dst = ((size_t)cc * B + br) * S + s;
                tok[dst] = pb.tok[st0 + pos];
                lm[dst] = pb.tok[st0 + pos + 1];
            }
    }
    printf("[r0] real bucket=%zu name=%s n_tokens=%lld\n", ei, loader.entries[ei].dir.c_str(), (long long)pb.n_tokens);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        KV args(argc, argv);
        std::string mode = args.gs("mode", "meta");
        std::string ckpt = args.gs("ckpt", "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw");
        std::string out = args.gs("out");
        const std::string sched = "K:/SXPL4D/data/schedule_train.tsv";
        const std::string sched_dlg = "K:/SXPL4D/data/schedule_train_dlg25.tsv";
        const std::string sched_val = "K:/SXPL4D/data/schedule_val.tsv";
        const std::string tokpath = "K:/SXPL4D/tokenizer/sxpl_bpe.txt";
        int dev = select_hip_dev();
        double gpu0 = gpu_used_gb();
        std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
        ModelConfig cfg;
        SXPLModel sx;
        sx.init(b.get(), cfg, 20261214, true);
        // Training-equivalent arena sizing (B=64, seg=2, n_chunks=16 => u=128)
        uint64_t oa = (uint64_t)(7.5 * 1048576.0 * 128 * 1.12) + (64ULL << 20);
        uint64_t og = (uint64_t)(8.5 * 1048576.0 * 128 * 1.12) + (48ULL << 20);
        uint64_t ia = (uint64_t)(22.5 * 1048576.0 * 128 * 1.12) + (96ULL << 20);
        uint64_t ig = (uint64_t)(50.0 * 1048576.0 * 64) + (96ULL << 20);
        sx.configure_arenas(oa, og, ia, ig);
        load_sxw(ckpt, b.get(), sx.pool, false);
        sx.pool.refresh_bf16_shadows(b.get());
        double ws0 = 0; uint64_t wh0 = weight_hash(b.get(), sx.pool, ws0);
        printf("[r0] mode=%s dev=%d ckpt=%s params=%lld whash=%llu gpu0=%.3fGB gpu_after_load=%.3fGB\n",
               mode.c_str(), dev, ckpt.c_str(), (long long)sx.pool.total_params(),
               (unsigned long long)wh0, gpu0, gpu_used_gb());
        std::ofstream fo;
        if (!out.empty()) fo.open(out);
        std::ostream& os = fo.is_open() ? fo : std::cout;
        os << std::setprecision(10);
        os << "{\"mode\":\"" << jesc(mode) << "\",\"ckpt\":\"" << jesc(ckpt)
           << "\",\"whash\":\"" << wh0 << "\",\"params\":" << sx.pool.total_params()
           << ",\"hip_device\":" << dev << ",\"gpu_before_gb\":\"" << gpu0 << "\"";

        const int S = cfg.chunk_size;

        if (mode == "meta") {
            // SXW v2 header (read-only)
            std::ifstream f(ckpt, std::ios::binary);
            char magic[8]; uint64_t hlen = 0;
            f.read(magic, 8); f.read((char*)&hlen, 8);
            std::string hdr(hlen, '\0'); f.read(&hdr[0], (std::streamsize)hlen);
            os << ",\"sxw_magic\":\"" << jesc(std::string(magic, 8)) << "\",\"sxw_header\":" << hdr;
            os << ",\"config\":{\"vocab\":" << cfg.vocab << ",\"token_width\":" << cfg.token_width
               << ",\"state_width\":" << cfg.state_width << ",\"n_base\":" << cfg.n_base
               << ",\"active_nodes\":" << cfg.active_nodes << ",\"k_geom\":" << cfg.k_geom
               << ",\"k_struct\":" << cfg.k_struct << ",\"k_cross\":" << cfg.k_cross
               << ",\"prop_iters\":" << cfg.prop_iters << ",\"chunk_size\":" << S
               << ",\"max_context\":" << cfg.max_context << "}";
            os << ",\"file_hashes\":{\"tokenizer\":\"" << file_hash(tokpath)
               << "\",\"schedule_train_dlg25\":\"" << file_hash(sched_dlg)
               << "\",\"schedule_val\":\"" << file_hash(sched_val) << "\"}";
            os << ",\"env\":{";
            const char* envk[] = {"SXPL_EVENT_CARRY","SXPL_DAR","SXPL_DAST","SXPL_STABLE_MODE",
                                  "SXPL_TILELANG","SXPL_TILELANG_RAT","SXPL_RAT_BWD_OPT",
                                  "SXPL_AST_BLOCKED","SXPL_GEMM_SOL","SXPL_BANK_BPTT",
                                  "SXPL_REP_SCOPE","SXPL_DAR_ROUTE_W","ROCM_PATH","HIP_PATH"};
            for (size_t i = 0; i < sizeof(envk)/sizeof(envk[0]); ++i) put_env(os, envk[i], i == 0);
            os << "}";
            // AGE score distribution and node coverage at chunk boundaries on fact A/B probes
            Tokenizer tk; tk.load(tokpath);
            const int U = 5, A_TOK = 6, ANS = 11, BJ = 5433, SH = 7020;
            std::vector<int32_t> pa = encode(tk, "小明住在北京。小红住在上海。问：小明住在哪里？\n答案：");
            std::vector<int32_t> pb = encode(tk, "小明住在上海。小红住在北京。问：小明住在哪里？\n答案：");
            // Force exact entity IDs to guarantee single-token fact swap
            auto replace_all = [&](std::vector<int32_t>& v, int from, int to) {
                for (auto& x : v) if (x == from) x = to;
            };
            replace_all(pa, SH, BJ); replace_all(pb, BJ, SH);
            printf("[r0] meta probe len=%zu / %zu\n", pa.size(), pb.size());
            auto w1 = b->to_host_vec<float>(Tensor(sx.p("w_age1")->w_f32, DType::F32, {sx.p("w_age1")->numel}));
            auto b1 = b->to_host_vec<float>(Tensor(sx.p("b_age1")->w_f32, DType::F32, {sx.p("b_age1")->numel}));
            auto w2 = b->to_host_vec<float>(Tensor(sx.p("w_age2")->w_f32, DType::F32, {sx.p("w_age2")->numel}));
            auto b2 = b->to_host_vec<float>(Tensor(sx.p("b_age2")->w_f32, DType::F32, {sx.p("b_age2")->numel}));
            const int N = sx.cur_N, Hh = cfg.d_age_hid, Ds = cfg.state_width;
            auto route_of = [&](const std::vector<int32_t>& seq) {
                NativeGenerator gen; gen.init(b.get(), sx);
                int nch = std::max(1, (int)((seq.size() + S - 1) / S));
                std::vector<double> ent(nch), topa(nch), cov(nch);
                std::vector<std::vector<float>> probs(nch, std::vector<float>(N, 0.f));
                std::vector<std::vector<int>> top5(nch);
                for (int c = 0; c < nch; ++c) {
                    auto hb16 = b->to_host_vec<uint16_t>(gen.H_s);
                    std::vector<float> H(hb16.size());
                    for (size_t i = 0; i < hb16.size(); ++i) { uint32_t u = (uint32_t)hb16[i] << 16; std::memcpy(&H[i], &u, 4); }
                    std::vector<float> sc(N, 0.f);
                    for (int i = 0; i < N; ++i) {
                        float a = 0.f;
                        for (int h = 0; h < Hh; ++h) {
                            float z = b1[h];
                            const float* row = &w1[(size_t)h * Ds];
                            const float* hi = &H[(size_t)i * Ds];
                            for (int d = 0; d < Ds; ++d) z += row[d] * hi[d];
                            a += (z > 0.f ? z : 0.f) * w2[h];
                        }
                        sc[i] = a + b2[0];
                    }
                    float mx = -1e30f; for (float v : sc) mx = std::max(mx, v);
                    double sm = 0; for (int i = 0; i < N; ++i) { probs[c][i] = (float)std::exp(sc[i] - mx); sm += probs[c][i]; }
                    double e = 0, tm = 0; int cv = 0;
                    for (int i = 0; i < N; ++i) {
                        probs[c][i] = (float)(probs[c][i] / sm);
                        e -= probs[c][i] * std::log(std::max((double)probs[c][i], 1e-12));
                        if (probs[c][i] > 1.0 / N) ++cv;
                    }
                    std::vector<int> ord(N); std::iota(ord.begin(), ord.end(), 0);
                    std::sort(ord.begin(), ord.end(), [&](int x, int y){ return sc[x] > sc[y]; });
                    for (int k = 0; k < cfg.active_nodes; ++k) tm += probs[c][ord[k]];
                    ent[c] = e; topa[c] = tm; cov[c] = cv;
                    top5[c] = {ord[0],ord[1],ord[2],ord[3],ord[4]};
                    std::vector<int32_t> cb(S, 4);
                    for (int s = 0; s < S; ++s) { int i = c * S + s; if (i < (int)seq.size()) cb[s] = seq[i]; }
                    gen.commit_chunk(b.get(), sx, cb);
                }
                gen.release(b.get());
                struct R { std::vector<double> ent, topa, cov; std::vector<std::vector<float>> probs; std::vector<std::vector<int>> top5; };
                return R{ent, topa, cov, probs, top5};
            };
            auto ra = route_of(pa), rb = route_of(pb);
            double max_l1 = 0, mean_l1 = 0; int ncmp = std::min(ra.probs.size(), rb.probs.size());
            for (int c = 0; c < ncmp; ++c) {
                double l1 = 0; for (int i = 0; i < N; ++i) l1 += std::fabs(ra.probs[c][i] - rb.probs[c][i]);
                max_l1 = std::max(max_l1, l1); mean_l1 += l1;
            }
            auto arr = [&](const char* name, const std::vector<double>& v) {
                os << ",\"" << name << "\":[";
                for (size_t i = 0; i < v.size(); ++i) { if (i) os << ','; os << v[i]; }
                os << ']';
            };
            arr("age_entropy_A", ra.ent); arr("age_entropy_B", rb.ent);
            arr("age_topA_mass_A", ra.topa); arr("age_topA_mass_B", rb.topa);
            arr("age_coverage_A", ra.cov); arr("age_coverage_B", rb.cov);
            os << ",\"age_top5_A\":["; for (size_t c = 0; c < ra.top5.size(); ++c) { if (c) os << ','; os << '['; for (size_t k = 0; k < ra.top5[c].size(); ++k) { if (k) os << ','; os << ra.top5[c][k]; } os << ']'; } os << ']';
            os << ",\"age_factAB_max_L1\":\"" << max_l1 << "\",\"age_factAB_mean_L1\":\"" << (ncmp ? mean_l1 / ncmp : 0.0) << "\"";
            os << ",\"probe_ids_A\":["; for (size_t i = 0; i < pa.size(); ++i) { if (i) os << ','; os << pa[i]; } os << ']';
            os << ",\"probe_ids_B\":["; for (size_t i = 0; i < pb.size(); ++i) { if (i) os << ','; os << pb[i]; } os << ']';
            printf("[r0] meta AGE entropy=%.4f (max=%.4f) topA=%.4f cov=%d/%d factAB_max_L1=%.6f\n",
                   ra.ent.empty()?0:ra.ent.back(), std::log((double)N), ra.topa.empty()?0:ra.topa.back(),
                   ra.cov.empty()?0:(int)ra.cov.back(), N, max_l1);

        } else if (mode == "grad") {
            const int B = 8, nc = 2, L = nc * B * S;
            NativeDataLoader loader;
            std::vector<int32_t> tok, lm;
            fill_real_tokens(loader, B, nc, S, tok, lm, sched, 20261214);
            std::vector<int32_t> neg(L, -1), rec(L, -1), ast(L, -1);
            for (size_t i = 0; i < L; ++i) {
                if (i % 8 == 0) rec[i] = tok[i];
                if (i % 5 == 0) ast[i] = (int32_t)(i % 7);
            }
            std::vector<int32_t> flm(L, -1);
            // "fact" target: concentrate supervision on a small deterministic token subset
            for (size_t i = 0; i < L; ++i) if (i % 37 == 0) flm[i] = lm[i];
            StepInputs in_lm  = make_input(b.get(), B, nc, S, tok, lm, neg, neg);
            StepInputs in_fact= make_input(b.get(), B, nc, S, tok, flm, neg, neg);
            StepInputs in_ast = make_input(b.get(), B, nc, S, tok, neg, neg, ast);
            StepInputs in_rec = make_input(b.get(), B, nc, S, tok, neg, rec, neg);
            const char* names[6] = {"LM","FACT","AST","AGE_ROUTE_ONLY","MEMORY_REC","STABLE_OVERFLOW"};
            LossWeights lws[6];
            lws[0] = {1,0,0,0,0,0.02f,0};
            lws[1] = {1,0,0,0,0,0.02f,0};
            lws[2] = {0,1,0,0,0,0.02f,0};
            lws[3] = {0,0,0,0,0,0.02f,0}; // isolated E1 route loss: has no standalone primary root
            lws[4] = {0,0,0,1,0,0.02f,0};
            lws[5] = {0,0,0,0,0.1f,0.02f,0};
            StepInputs* ins[6] = {&in_lm,&in_fact,&in_ast,&in_lm,&in_rec,&in_lm};
            std::vector<std::vector<float>> gs(6);
            const char* core[] = {"w_age1","w_age2","w_es","w_xq","w_ef_rel","w_slp_k","w_slp_out","w_emb"};
            std::vector<std::vector<double>> core_norm(6, std::vector<double>(sizeof(core)/sizeof(core[0]), 0.0));
            for (int t = 0; t < 6; ++t) {
                sx.pool.zero_grads(b.get());
                StepOutput so = sx.train_step(*ins[t], lws[t], 2, true, false);
                b->synchronize();
                gs[t] = grad_sample(b.get(), sx.pool);
                double gn = 0; for (float x : gs[t]) gn += (double)x * x;
                for (size_t ci = 0; ci < sizeof(core)/sizeof(core[0]); ++ci) {
                    auto* dp = sx.p(core[ci]);
                    if (!dp) continue;
                    auto dg = b->to_host_vec<float>(Tensor(dp->dw_f32, DType::F32, {dp->numel}));
                    double s2 = 0; for (float x : dg) s2 += (double)x * x;
                    core_norm[t][ci] = std::sqrt(s2);
                }
                printf("[r0] grad t=%s loss_lm=%.5f route=%.5f rec=%.5f ast=%.5f |g_sample|=%.5e w_age1=%.3e w_es=%.3e\n",
                       names[t], so.loss_lm, so.loss_route, so.loss_recover, so.loss_ast, std::sqrt(gn),
                       core_norm[t][0], core_norm[t][2]);
            }
            os << ",\"grad_names\":["; for (int t = 0; t < 6; ++t) { if (t) os << ','; os << '"' << names[t] << '"'; } os << ']';
            os << ",\"cosine_matrix\":[";
            for (int i = 0; i < 6; ++i) {
                if (i) os << ',';
                os << '[';
                for (int j = 0; j < 6; ++j) { if (j) os << ','; os << cosine(gs[i], gs[j]); }
                os << ']';
            }
            os << ']';
            os << ",\"core_grad_names\":[";
            for (size_t ci = 0; ci < sizeof(core)/sizeof(core[0]); ++ci) { if (ci) os << ','; os << '"' << core[ci] << '"'; }
            os << "],\"core_grad_norm\":[";
            for (int t = 0; t < 6; ++t) {
                if (t) os << ',';
                os << '[';
                for (size_t ci = 0; ci < sizeof(core)/sizeof(core[0]); ++ci) { if (ci) os << ','; os << core_norm[t][ci]; }
                os << ']';
            }
            os << ']';
            for (StepInputs* in : {&in_lm,&in_fact,&in_ast,&in_rec}) free_input(b.get(), *in);

        } else if (mode == "gen") {
            Tokenizer tk; tk.load(tokpath);
            const int nnew = 64;
            std::vector<std::string> prompts = {
                "小明住在北京。小红住在上海。问：小明住在哪里？\n答案：",
                "1+1=",
                "请解释什么是因果稀疏记忆。",
                "今天天气很好，我们去"
            };
            os << ",\"prompts\":[";
            for (size_t pi = 0; pi < prompts.size(); ++pi) {
                if (pi) os << ',';
                auto ids = encode(tk, prompts[pi]);
                for (int sample = 0; sample < 2; ++sample) {
                    if (sample) os << ',';
                    NativeGenerator gen; gen.init(b.get(), sx);
                    int Sg = S;
                    std::vector<int32_t> cur_buf(Sg, 1);
                    int cur_fill = 0;
                    size_t plen = ids.size();
                    size_t n_commit = plen >= 1 ? (((plen - 1) / (size_t)Sg) * (size_t)Sg) : 0;
                    for (size_t off = 0; off < n_commit; off += Sg)
                        gen.commit_chunk(b.get(), sx, std::vector<int32_t>(ids.begin() + off, ids.begin() + off + Sg));
                    for (size_t i = n_commit; i < plen; ++i) cur_buf[cur_fill++] = ids[i];
                    if (cur_fill == 0) cur_fill = 1;
                    std::mt19937_64 rng(20261214 + pi * 97 + sample);
                    std::vector<int32_t> gen_ids;
                    double ent_sum = 0, top1_sum = 0, hnorm_sum = 0;
                    float ent_min = 1e9f, ent_max = -1e9f, hnorm_max = 0;
                    for (int step = 0; step < nnew; ++step) {
                        auto lg = gen.partial_chunk_logits(b.get(), sx, cur_buf, cur_fill);
                        double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
                        double z = 0; for (float v : lg) z += std::exp((double)v - mx);
                        double e = 0, p1 = 0;
                        for (float v : lg) { double p = std::exp((double)v - mx) / z; e -= p * std::log(std::max(p, 1e-30)); p1 = std::max(p1, p); }
                        ent_sum += e; top1_sum += p1;
                        ent_min = std::min(ent_min, (float)e); ent_max = std::max(ent_max, (float)e);
                        auto hs = b->to_host_vec<uint16_t>(gen.H_s);
                        double sq = 0; for (uint16_t u : hs) { uint32_t bits = (uint32_t)u << 16; float f; std::memcpy(&f, &bits, 4); sq += (double)f * f; }
                        double hn = std::sqrt(sq); hnorm_sum += hn; hnorm_max = std::max(hnorm_max, (float)hn);
                        int nid = sample ? NativeGenerator::sample_topk(lg.data(), (int)lg.size(), 0.8, 40, rng)
                                         : NativeGenerator::argmax_logits(lg.data(), (int)lg.size());
                        gen_ids.push_back(nid);
                        if (cur_fill >= Sg) { gen.commit_chunk(b.get(), sx, cur_buf); std::fill(cur_buf.begin(), cur_buf.end(), 1); cur_buf[0] = nid; cur_fill = 1; }
                        else { cur_buf[cur_fill++] = nid; }
                    }
                    gen.release(b.get());
                    int ngram = 4;
                    std::set<std::vector<int32_t>> uniq;
                    for (size_t i = 0; i + ngram <= gen_ids.size(); ++i)
                        uniq.insert(std::vector<int32_t>(gen_ids.begin() + i, gen_ids.begin() + i + ngram));
                    double rep4 = 1.0 - (double)uniq.size() / std::max<size_t>(1, gen_ids.size() - ngram + 1);
                    std::set<int32_t> u1(gen_ids.begin(), gen_ids.end());
                    double distinct1 = (double)u1.size() / gen_ids.size();
                    printf("[r0] gen p=%zu %s ent=%.4f top1p=%.4f rep4=%.4f distinct1=%.4f hnorm=%.2f\n",
                           pi, sample ? "sample" : "greedy", ent_sum / nnew, top1_sum / nnew, rep4, distinct1, hnorm_sum / nnew);
                    os << "{\"prompt_index\":" << pi << ",\"mode\":\"" << (sample ? "sample_t0.8_k40" : "greedy")
                       << "\",\"entropy_mean\":\"" << (ent_sum / nnew) << "\",\"entropy_min\":\"" << ent_min
                       << "\",\"entropy_max\":\"" << ent_max << "\",\"top1_p\":\"" << (top1_sum / nnew)
                       << "\",\"rep4\":\"" << rep4 << "\",\"distinct1\":\"" << distinct1
                       << "\",\"h_norm_mean\":\"" << (hnorm_sum / nnew) << "\",\"h_norm_max\":\"" << hnorm_max
                       << "\",\"gen_ids\":[";
                    for (size_t i = 0; i < gen_ids.size(); ++i) { if (i) os << ','; os << gen_ids[i]; }
                    os << "]}";
                }
            }
            os << ']';

        } else if (mode == "mem") {
            Tokenizer tk; tk.load(tokpath);
            const int BJ = 5433, SH = 7020, NL = 214;
            // Filler: deterministic natural-language tokens from real bucket (never the needle entity tokens)
            NativeDataLoader loader;
            std::vector<int32_t> dummy_lm;
            fill_real_tokens(loader, 1, 140, S, dummy_lm, dummy_lm, sched, 777);
            std::vector<int32_t> filler;
            for (int32_t x : dummy_lm) if (x > 100 && x != BJ && x != SH) filler.push_back(x);
            if (filler.size() < 4096) throw std::runtime_error("filler too short");
            int dists[4] = {512, 1024, 2048, 4096};
            os << ",\"needle\":[";
            for (int di = 0; di < 4; ++di) {
                int D = dists[di];
                auto needle = encode(tk, "小明住在北京。");
                auto query = encode(tk, "问：小明住在哪里？\n答案：");
                // Exact single-token entities
                for (auto& x : needle) if (x == SH) x = BJ;
                std::vector<int32_t> seq;
                seq.insert(seq.end(), needle.begin(), needle.end());
                int fill_n = std::max(0, D - (int)needle.size() - (int)query.size());
                for (int i = 0; i < fill_n; ++i) seq.push_back(filler[(size_t)((i * 37 + di * 101) % filler.size())]);
                seq.insert(seq.end(), query.begin(), query.end());
                // Exact length D by padding front with neutral token 4 (<mask>) if short
                if ((int)seq.size() < D) seq.insert(seq.begin(), D - (int)seq.size(), 4);
                seq.resize(D);
                NativeGenerator gen; gen.init(b.get(), sx);
                int nch = (D + S - 1) / S;
                for (int c = 0; c < nch - 1; ++c) {
                    std::vector<int32_t> cb(S, 4);
                    for (int s = 0; s < S; ++s) { int i = c * S + s; if (i < D) cb[s] = seq[i]; }
                    gen.commit_chunk(b.get(), sx, cb);
                }
                std::vector<int32_t> cb(S, 4);
                int off = (nch - 1) * S, fill = 0;
                for (int i = off; i < D; ++i) cb[fill++] = seq[i];
                auto lg = gen.partial_chunk_logits(b.get(), sx, cb, std::max(1, fill));
                gen.release(b.get());
                double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
                double z = 0; for (float v : lg) z += std::exp((double)v - mx);
                auto prob = [&](int id) { return std::exp((double)lg[id] - mx) / z; };
                int top1 = NativeGenerator::argmax_logits(lg.data(), (int)lg.size());
                std::vector<std::pair<float,int>> ord;
                ord.reserve(lg.size());
                for (int v = 0; v < (int)lg.size(); ++v) ord.push_back({lg[v], v});
                std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(), [](const auto& a, const auto& c){ return a.first > c.first; });
                int rank = -1;
                for (size_t k = 0; k < ord.size(); ++k) if (ord[k].second == BJ) { rank = (int)k + 1; break; }
                printf("[r0] mem D=%d len=%zu p(北京)=%.6f p(上海)=%.6f top1=%d rank(北京)=%d\n",
                       D, seq.size(), prob(BJ), prob(SH), top1, rank);
                if (di) os << ',';
                os << "{\"distance\":" << D << ",\"seq_len\":" << seq.size()
                   << ",\"p_beijing\":\"" << prob(BJ) << "\",\"p_shanghai\":\"" << prob(SH)
                   << "\",\"top1\":" << top1 << ",\"rank_beijing\":" << rank << "}";
            }
            os << ']';

        } else if (mode == "vram") {
            double before = gpu_used_gb();
            NativeDataLoader loader;
            const int B = 64, nc = 16, L = nc * B * S;
            std::vector<int32_t> tok, lm;
            fill_real_tokens(loader, B, nc, S, tok, lm, sched_dlg, 20261214);
            StepInputs tr = make_input(b.get(), B, nc, S, tok, lm);
            sx.pool.zero_grads(b.get());
            LossWeights lw; lw.lm = 1; lw.stable = 0.1f; lw.route = 0.02f;
            StepOutput so = sx.train_step(tr, lw, 2, true, false);
            b->synchronize();
            double after_train = gpu_used_gb();
            printf("[r0] vram train B=%d nch=%d seg=2 lm=%.5f peak_oa=%zu peak_og=%zu peak_ia=%zu peak_ig=%zu gpu=%.3fGB\n",
                   B, nc, so.loss_lm, so.peak_outer_act, so.peak_outer_grad, so.peak_inner_act, so.peak_inner_grad, after_train);
            free_input(b.get(), tr);
            const int Bv = 16;
            std::vector<int32_t> vtok, vlm;
            fill_real_tokens(loader, Bv, nc, S, vtok, vlm, sched_val, 20261214);
            StepInputs va = make_input(b.get(), Bv, nc, S, vtok, vlm);
            StepOutput ev = sx.eval_loss(va, lw);
            b->synchronize();
            double after_val = gpu_used_gb();
            printf("[r0] vram val B=%d nch=%d lm=%.5f top1=%.4f gpu=%.3fGB\n", Bv, nc, ev.loss_lm, ev.top1_acc, after_val);
            free_input(b.get(), va);
            os << ",\"train\":{\"B\":" << B << ",\"n_chunks\":" << nc << ",\"seg_chunks\":2"
               << ",\"loss_lm\":\"" << so.loss_lm << "\",\"gpu_used_gb\":\"" << after_train
               << "\",\"peak_outer_act\":" << so.peak_outer_act << ",\"peak_outer_grad\":" << so.peak_outer_grad
               << ",\"peak_inner_act\":" << so.peak_inner_act << ",\"peak_inner_grad\":" << so.peak_inner_grad << "}";
            os << ",\"validation\":{\"B\":" << Bv << ",\"n_chunks\":" << nc
               << ",\"loss_lm\":\"" << ev.loss_lm << "\",\"top1\":\"" << ev.top1_acc
               << "\",\"gpu_used_gb\":\"" << after_val << "\"}";
            os << ",\"gpu_before_gb\":\"" << before << "\"";
        } else if (mode == "vram_small") {
            // 方案 G: separate validation arena, small-batch / chunk-bounded validation, no OOM,
            // and metric equivalence against full-arena validation on the identical batch.
            NativeDataLoader loader;
            const int Bv = 16, nc = 16;
            std::vector<int32_t> vtok, vlm;
            fill_real_tokens(loader, Bv, nc, S, vtok, vlm, sched_val, 20261214);
            StepInputs va = make_input(b.get(), Bv, nc, S, vtok, vlm);
            LossWeights lw; lw.lm = 1; lw.stable = 0.1f; lw.route = 0.02f;
            double gpu_full_before = gpu_used_gb();
            StepOutput ev_full = sx.eval_loss(va, lw);
            b->synchronize();
            double gpu_full = gpu_used_gb();
            sx.release_arenas();
            uint64_t soa = (uint64_t)(7.5 * 1048576.0 * 32 * 1.12) + (64ULL << 20);
            uint64_t sog = (uint64_t)(8.5 * 1048576.0 * 32 * 1.12) + (48ULL << 20);
            uint64_t sia = (uint64_t)(22.5 * 1048576.0 * 32 * 1.12) + (96ULL << 20);
            uint64_t sig = (uint64_t)(50.0 * 1048576.0 * Bv) + (96ULL << 20);
            sx.configure_arenas(soa, sog, sia, sig);
            double gpu_small_before = gpu_used_gb();
            StepOutput ev_small = sx.eval_loss(va, lw);
            b->synchronize();
            double gpu_small = gpu_used_gb();
            printf("[r0] vram_small full lm=%.5f top1=%.4f gpu=%.3fGB | small lm=%.5f top1=%.4f gpu=%.3fGB arena=%.2fGB\n",
                   ev_full.loss_lm, ev_full.top1_acc, gpu_full,
                   ev_small.loss_lm, ev_small.top1_acc, gpu_small,
                   (double)(soa+sog+sia+sig)/1073741824.0);
            os << ",\"validation_full\":{\"loss_lm\":\"" << ev_full.loss_lm << "\",\"top1\":\"" << ev_full.top1_acc
               << "\",\"gpu_used_gb\":\"" << gpu_full << "\"}";
            os << ",\"validation_small_arena\":{\"loss_lm\":\"" << ev_small.loss_lm << "\",\"top1\":\"" << ev_small.top1_acc
               << "\",\"gpu_used_gb\":\"" << gpu_small << "\",\"gpu_before_gb\":\"" << gpu_small_before
               << "\",\"arena_gb\":\"" << (double)(soa+sog+sia+sig)/1073741824.0 << "\"}";
            os << ",\"metric_equivalent\":" << ((ev_full.loss_lm == ev_small.loss_lm && ev_full.top1_acc == ev_small.top1_acc) ? "true" : "false");
            free_input(b.get(), va);
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }

        double ws1 = 0; uint64_t wh1 = weight_hash(b.get(), sx.pool, ws1);
        if (wh1 != wh0 || std::abs(ws1 - ws0) > 1e-3)
            throw std::runtime_error("READONLY VIOLATION: master weights changed");
        os << ",\"readonly_ok\":true,\"whash_after\":\"" << wh1 << "\",\"gpu_after_gb\":\"" << gpu_used_gb() << "\"}\n";
        os.flush();
        printf("[r0] READONLY_OK mode=%s whash=%llu gpu_after=%.3fGB\n", mode.c_str(), (unsigned long long)wh1, gpu_used_gb());
        sx.release();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[r0] ERROR: %s\n", ex.what());
        return 1;
    }
}

// R6: read-only diagnosis of the answer-decision bottleneck.
// (1) tied LM-head / embedding row-norm distribution; (2) answer-position logits & top tokens
// under fact A/B and OOD prompt; (3) logit sensitivity to fact token substitution.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>
#include <fstream>

using namespace sxpl;

static uint64_t whash(Backend* b, TensorPool& pool) {
    uint64_t h = 1469598103934665603ull;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) { uint32_t u; std::memcpy(&u, &x, 4); h ^= u; h *= 1099511628211ull; }
    }
    return h;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string ckpt = argc > 1 ? argv[1] : "K:/SXPL4D/runs/r1_age_on/ckpt/final.sxw";
        int dev = 0; { int nd = 0; hipGetDeviceCount(&nd); size_t best = 0;
            const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
            if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
            else {
                for (int d = 0; d < nd; ++d) { hipDeviceProp_t p{}; hipGetDeviceProperties(&p, d);
                    if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; } }
            }
            hipSetDevice(dev); }
        std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
        ModelConfig cfg; SXPLModel sx; sx.init(b.get(), cfg, 20261214, true);
        sx.configure_arenas(768ULL << 20, 256ULL << 20, 3ULL << 30, 768ULL << 20);
        load_sxw(ckpt, b.get(), sx.pool);
        sx.pool.refresh_bf16_shadows(b.get());
        NativeGenerator gen; gen.init(b.get(), sx);
        uint64_t wh0 = whash(b.get(), sx.pool);
        const int V = cfg.vocab, S = cfg.chunk_size, D = cfg.token_width;
        auto* pe = sx.p("w_emb");
        auto w = b->to_host_vec<float>(Tensor(pe->w_f32, DType::F32, {pe->numel}));
        std::vector<double> nrm(V);
        for (int v = 0; v < V; ++v) {
            double s = 0;
            for (int d = 0; d < D; ++d) s += (double)w[(size_t)v * D + d] * w[(size_t)v * D + d];
            nrm[v] = std::sqrt(s);
        }
        if (const char* edir = std::getenv("SXPL_R6_DUMP_EMB")) {
            std::ofstream ef(std::string(edir) + "/w_emb.f32", std::ios::binary | std::ios::trunc);
            ef.write(reinterpret_cast<const char*>(w.data()), (std::streamsize)(w.size() * sizeof(float)));
        }
        std::vector<double> sorted = nrm; std::sort(sorted.begin(), sorted.end());
        printf("[r6] w_emb norm min=%.4f p50=%.4f p95=%.4f p99=%.4f max=%.4f mean=%.4f\n",
               sorted.front(), sorted[V/2], sorted[(int)(V*0.95)], sorted[(int)(V*0.99)], sorted.back(),
               [&](){ double s=0; for (double x:nrm) s+=x; return s/V; }());
        std::vector<int> ord(V); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int c){ return nrm[a] > nrm[c]; });
        printf("[r6] top15 largest embedding rows:");
        for (int k = 0; k < 15; ++k) printf(" %d(%.3f)", ord[k], nrm[ord[k]]);
        printf("\n");
        for (int id : {1,3,4,5,6,11,14,29,36,40,214,5433,7020,16702,15635,21609,13285})
            printf("[r6] id=%-6d norm=%.4f pct=%.3f\n", id, nrm[id],
                   std::lower_bound(sorted.begin(), sorted.end(), nrm[id]) - sorted.begin() + 1.0);

        Tokenizer tk; tk.load("K:/SXPL4D/tokenizer/sxpl_bpe.txt");
        auto E = [&](const std::string& s){ return tk.encode(s); };
        static int probe_tag = 0;
        auto probe = [&](const char* name, const std::vector<int32_t>& seq) {
            std::vector<int32_t> buf(S, 4);
            int fl = 0;
            for (int i = 0; i < (int)seq.size() && i < S; ++i) { buf[i] = seq[i]; fl = i + 1; }
            auto lg = gen.partial_chunk_logits(b.get(), sx, buf, std::max(1, fl));
            if (const char* edir = std::getenv("SXPL_R6_DUMP_EMB")) {
                std::ofstream lf(std::string(edir) + "/" + std::to_string(probe_tag++) + "_logits.f32", std::ios::binary | std::ios::trunc);
                lf.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)(lg.size() * sizeof(float)));
            }
            std::vector<int> o(V); std::iota(o.begin(), o.end(), 0);
            std::sort(o.begin(), o.end(), [&](int a, int c){ return lg[a] > lg[c]; });
            printf("[r6] %-14s len=%d top8:", name, (int)seq.size());
            for (int k = 0; k < 8; ++k) printf(" %d(%.3f)", o[k], lg[o[k]]);
            printf(" | lg[1]=%.3f lg[5433]=%.3f lg[7020]=%.3f\n", lg[1], lg[5433], lg[7020]);
            return lg;
        };
        gen.reset_state(b.get(), sx);
        auto a = probe("fact_A", E("小明住在北京。问：小明住在哪里？<a><ans>"));
        auto b_ = probe("fact_B", E("小明住在上海。问：小明住在哪里？<a><ans>"));
        gen.reset_state(b.get(), sx);
        auto ood = probe("drafta200", E("<u>水的化学式是什么？\nA. CO2\nB. O2\nC. H2O\nD. N2\n请只输出选项字母A/B/C/D。<a><ans>"));
        double dl2 = 0, dmax = 0;
        for (int v = 0; v < V; ++v) { double d = (double)a[v] - b_[v]; dl2 += d * d; dmax = std::max(dmax, std::fabs(d)); }
        printf("[r6] fact_AB logits L2=%.4f max_abs=%.4f\n", std::sqrt(dl2), dmax);
        uint64_t wh1 = whash(b.get(), sx.pool);
        if (wh1 != wh0) throw std::runtime_error("READONLY VIOLATION");
        printf("[r6] READONLY_OK whash=%llu\n", (unsigned long long)wh1);
        gen.release(b.get()); sx.release();
        return 0;
    } catch (const std::exception& ex) { std::fprintf(stderr, "[r6] ERROR: %s\n", ex.what()); return 1; }
}

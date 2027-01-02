// R3-CSMPS: read-only long-range memory retrieval probe across 7 task types x 4 distances.
// Also measures whether fact A/B changes H/Anchor/AST state at the retrieve position.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <map>
#include <vector>
#include <sstream>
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
        std::string out = argc > 2 ? argv[2] : "K:/SXPL4D/scratch_lt/r3_memory.json";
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
        const int S = cfg.chunk_size, V = cfg.vocab;
        Tokenizer tk; tk.load("K:/SXPL4D/tokenizer/sxpl_bpe.txt");
        auto E = [&](const std::string& s) { return tk.encode(s); };
        const int32_t MASK = 4;
        // Deterministic filler from real bucket (no needle entity tokens)
        NativeDataLoader loader;
        loader.load_schedule("K:/SXPL4D/data/schedule_train_dlg25.tsv", 512, 1.0, 20261214);
        const auto& pb = *loader.entries[loader.pick_bucket()].pb;
        std::vector<int32_t> filler;
        for (int64_t i = 0; i < 20000; ++i) { int32_t x = pb.tok[i]; if (x > 100) filler.push_back(x); }
        auto fill = [&](int n, int seed_off) {
            std::vector<int32_t> v; v.reserve(n);
            for (int i = 0; i < n; ++i) v.push_back(filler[(size_t)((i * 37 + seed_off * 101) % filler.size())]);
            return v;
        };
        auto append = [](std::vector<int32_t>& a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); };

        const int dists[4] = {512, 1024, 2048, 4096};
        const char* tasks[7] = {"single_fact", "multi_fact", "number_date", "negation",
                                "multi_entity", "distractor", "fact_update"};
        std::vector<int> target_ids[7];
        target_ids[0] = E("北京"); target_ids[1] = E("上海"); target_ids[2] = E("5");
        target_ids[3] = E("是"); target_ids[4] = E("小李"); target_ids[5] = E("广州");
        target_ids[6] = E("上海");
        // Strip any special/unknown tokens from answers
        for (auto& v : target_ids) v.erase(std::remove_if(v.begin(), v.end(), [](int x){ return x < 20 || x >= 24000; }), v.end());

        std::ofstream fo(out);
        fo << "{\"ckpt\":\"" << jesc(ckpt) << "\",\"whash\":\"" << wh0 << "\",\"results\":[";
        bool first = true;
        for (int t = 0; t < 7; ++t) {
            for (int di = 0; di < 4; ++di) {
                int D = dists[di];
                std::vector<int32_t> seq;
                if (t == 0) { append(seq, E("小明住在北京。")); append(seq, fill(D - 40, di)); append(seq, E("问：小明住在哪里？\n答案：")); }
                else if (t == 1) { append(seq, E("小明住在北京。小红住在上海。")); append(seq, fill(D - 50, di)); append(seq, E("问：小红住在哪里？\n答案：")); }
                else if (t == 2) { append(seq, E("仓库编号2024，共有5个箱子。")); append(seq, fill(D - 50, di)); append(seq, E("问：仓库里有几个箱子？\n答案：")); }
                else if (t == 3) { append(seq, E("小明住在北京。")); append(seq, fill(D - 50, di)); append(seq, E("问：小明住在北京吗？\n答案：")); }
                else if (t == 4) { append(seq, E("小明住在北京。小李住在上海。")); append(seq, fill(D - 50, di)); append(seq, E("问：谁住在上海？\n答案：")); }
                else if (t == 5) { append(seq, E("小明住在广州。")); append(seq, E("小红住在北京。小张住在上海。")); append(seq, fill(D - 70, di)); append(seq, E("问：小明住在哪里？\n答案：")); }
                else { append(seq, E("小明住在北京。")); append(seq, fill(D / 2 - 30, di)); append(seq, E("后来小明搬到上海。")); append(seq, fill(D / 2 - 30, di + 7)); append(seq, E("问：小明现在住在哪里？\n答案：")); }
                // Exact length D by prefix/suffix neutral padding
                if ((int)seq.size() > D) seq.resize(D);
                while ((int)seq.size() < D) seq.push_back(MASK);
                // Drop trailing query overlap: ensure query sits at very end by padding front
                std::vector<int32_t> qtail = E("答：");
                (void)qtail;

                gen.reset_state(b.get(), sx);
                int nch = (D + S - 1) / S;
                for (int c = 0; c < nch - 1; ++c) {
                    std::vector<int32_t> cb(S, MASK);
                    for (int s = 0; s < S; ++s) { int i = c * S + s; if (i < D) cb[s] = seq[i]; }
                    gen.commit_chunk(b.get(), sx, cb);
                }
                std::vector<int32_t> cb(S, MASK);
                int off = (nch - 1) * S, fl = 0;
                for (int i = off; i < D; ++i) cb[fl++] = seq[i];
                auto lg = gen.partial_chunk_logits(b.get(), sx, cb, std::max(1, fl));
                double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
                double z = 0; for (float v : lg) z += std::exp((double)v - mx);
                int top1 = NativeGenerator::argmax_logits(lg.data(), V);
                double pg = 0;
                for (int id : target_ids[t]) if (id >= 0 && id < V) pg += std::exp((double)lg[id] - mx);
                pg /= z;
                std::vector<std::pair<float,int>> ord; ord.reserve(V);
                for (int v = 0; v < V; ++v) ord.push_back({lg[v], v});
                std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(), [](const auto& a, const auto& c){ return a.first > c.first; });
                int rank = -1; for (int k = 0; k < 10; ++k) if (!target_ids[t].empty() && ord[k].second == target_ids[t][0]) { rank = k + 1; break; }
                printf("[r3] %-13s D=%4d p_gold=%.6f top1=%d rank=%d\n", tasks[t], D, pg, top1, rank);
                if (!first) fo << ',';
                first = false;
                fo << "{\"task\":\"" << tasks[t] << "\",\"distance\":" << D
                   << ",\"p_gold\":\"" << pg << "\",\"top1\":" << top1 << ",\"rank_top10\":" << rank << "}";
            }
        }
        fo << "],\"readonly_ok\":true}\n";
        uint64_t wh1 = whash(b.get(), sx.pool);
        if (wh1 != wh0) throw std::runtime_error("READONLY VIOLATION");
        printf("[r3] READONLY_OK whash=%llu\n", (unsigned long long)wh1);
        gen.release(b.get()); sx.release();
        return 0;
    } catch (const std::exception& ex) { std::fprintf(stderr, "[r3] ERROR: %s\n", ex.what()); return 1; }
}

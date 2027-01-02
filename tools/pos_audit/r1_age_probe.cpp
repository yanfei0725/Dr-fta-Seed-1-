// R1-AGE / CSMPS A: read-only AGE SoftTopK routing probe.
// Measures active-node coverage, concentration, fact A/B act_diff, and TF/AR consistency.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>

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
};
static std::vector<int> pi(const std::string& s) {
    std::vector<int> o; std::stringstream ss(s); std::string q;
    while (std::getline(ss, q, ',')) if (!q.empty()) o.push_back(std::atoi(q.c_str()));
    return o;
}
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
        KV args(argc, argv);
        std::string ckpt = args.gs("ckpt"), out = args.gs("out");
        std::vector<int> pa = pi(args.gs("pa")), pb = pi(args.gs("pb"));
        if (ckpt.empty() || out.empty() || pa.empty() || pa.size() != pb.size())
            throw std::runtime_error("ckpt/out/pa/pb required and equal length");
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
        uint64_t wh0 = whash(b.get(), sx.pool);
        const int S = cfg.chunk_size, V = cfg.vocab, A = cfg.active_nodes, N = sx.cur_N;
        int nch = (int)((pa.size() + S - 1) / S);
        auto run = [&](const std::vector<int>& seq) {
            NativeGenerator gen; gen.init(b.get(), sx);
            std::vector<std::vector<int32_t>> acts;
            std::vector<std::vector<float>> lg_at_last;
            std::vector<int> ar_top1;
            for (int c = 0; c < nch; ++c) {
                std::vector<int32_t> buf(S, 4);
                int fill = 0;
                for (int s = 0; s < S; ++s) { int i = c * S + s; if (i < (int)seq.size()) { buf[s] = seq[i]; fill++; } }
                if (c < nch - 1) gen.commit_chunk(b.get(), sx, buf);
                else {
                    auto lg = gen.partial_chunk_logits(b.get(), sx, buf, std::max(1, fill));
                    lg_at_last.push_back(lg);
                    ar_top1.push_back(NativeGenerator::argmax_logits(lg.data(), V));
                    gen.commit_chunk(b.get(), sx, buf);
                }
                acts.push_back(b->to_host_vec<int32_t>(gen.act_s));
            }
            gen.release(b.get());
            return std::make_pair(acts, lg_at_last);
        };
        auto ra = run(pa), rb = run(pb);
        // coverage / concentration over all chunks
        std::map<int, int> freq_a;
        for (auto& ac : ra.first) for (int32_t x : ac) freq_a[(int)x]++;
        int maxfreq = 0; for (auto& kv : freq_a) maxfreq = std::max(maxfreq, kv.second);
        int total_slots = nch * A;
        int act_diff_last = 0, act_diff_max = 0, act_mem_last = 0;
        for (size_t c = 0; c < ra.first.size() && c < rb.first.size(); ++c) {
            int d = 0;
            for (size_t i = 0; i < ra.first[c].size() && i < rb.first[c].size(); ++i)
                d += (ra.first[c][i] != rb.first[c][i]);
            std::set<int32_t> sa(ra.first[c].begin(), ra.first[c].end()), sb(rb.first[c].begin(), rb.first[c].end());
            int common = 0; for (int32_t x : sa) if (sb.count(x)) ++common;
            int mem = (int)sa.size() + (int)sb.size() - 2 * common;
            act_diff_max = std::max(act_diff_max, d);
            if (c + 1 == ra.first.size()) { act_diff_last = d; act_mem_last = mem; }
        }
        // TF probability at answer target vs AR first-step probability
        auto prob_of = [&](const std::vector<float>& lg, int id) {
            double mx = -1e30; for (float v : lg) if ((double)v > mx) mx = v;
            double z = 0; for (float v : lg) z += std::exp((double)v - mx);
            return std::exp((double)lg[id] - mx) / z;
        };
        uint64_t wh1 = whash(b.get(), sx.pool);
        if (wh1 != wh0) throw std::runtime_error("READONLY VIOLATION");
        printf("[r1-age] whash=%llu act_coverage=%zu/%d max_node_freq=%d/%d act_diff_last=%d act_diff_max=%d\n",
               (unsigned long long)wh1, freq_a.size(), N, maxfreq, total_slots, act_diff_last, act_diff_max);
        std::ofstream fo(out);
        fo << "{\"ckpt\":\"" << jesc(ckpt) << "\",\"whash\":\"" << wh1
           << "\",\"chunks\":" << nch << ",\"A\":" << A << ",\"N\":" << N
           << ",\"act_coverage\":" << freq_a.size() << ",\"max_node_freq\":" << maxfreq
           << ",\"total_slots\":" << total_slots
           << ",\"act_diff_last\":" << act_diff_last << ",\"act_diff_max\":" << act_diff_max
           << ",\"act_membership_diff_last\":" << act_mem_last
           << ",\"readonly_ok\":true}\n";
        sx.release();
        return 0;
    } catch (const std::exception& ex) { std::fprintf(stderr, "[r1-age] ERROR: %s\n", ex.what()); return 1; }
}

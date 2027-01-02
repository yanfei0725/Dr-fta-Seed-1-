// DRAFTA-FCR P0: dump per-sample logits (base vs DFR) for semantic decision-chain audit.
// Run twice with SXPL_DFR=0 and SXPL_DFR=1 (static env cache is process-scoped), then
// pair with scripts/fcr_p0_pair.py to produce FCR_P0_SEMANTIC_AUDIT.md.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace sxpl;

static std::vector<int32_t> parse_arr(const std::string& s, size_t l, size_t r) {
    std::vector<int32_t> v; int cur = 0; bool neg = false, in = false;
    for (size_t i = l; i < r && i < s.size(); ++i) {
        char c = s[i];
        if (c == '-') { neg = true; in = true; cur = 0; }
        else if (std::isdigit((unsigned char)c)) { in = true; cur = cur * 10 + (c - '0'); }
        else if (in) { v.push_back(neg ? -cur : cur); cur = 0; neg = false; in = false; }
    }
    if (in) v.push_back(neg ? -cur : cur);
    return v;
}
static size_t key_pos(const std::string& s, const char* k, size_t from = 0) {
    size_t p = s.find(k, from);
    if (p == std::string::npos) return std::string::npos;
    p += std::strlen(k);
    while (p < s.size() && (s[p] == ':' || s[p] == ' ')) ++p;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    return p;
}
static std::vector<int32_t> get_field(const std::string& s, const char* k) {
    size_t p = key_pos(s, k);
    if (p == std::string::npos) return {};
    size_t e = s.find(']', p);
    return parse_arr(s, p + 1, e == std::string::npos ? s.size() : e);
}
static std::string get_str(const std::string& s, const char* k) {
    size_t p = key_pos(s, k);
    if (p == std::string::npos || p >= s.size() || s[p] != '"') return "";
    size_t e = s.find('"', p + 1);
    return e == std::string::npos ? "" : s.substr(p + 1, e - p - 1);
}

int main(int argc, char** argv) {
    std::string ckpt, data, out;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i], k = a.substr(0, a.find('=')), v = a.substr(k.size() + 1);
        if (k == "ckpt") ckpt = v;
        else if (k == "data") data = v;
        else if (k == "out") out = v;
    }
    ModelConfig cfg; SXPLModel sx;
    Backend* b = BackendFactory::create(DeviceType::HIP);
    sx.init(b, cfg, 20261214, true);
    sx.configure_arenas(1024ULL << 20, 1024ULL << 20, 3ULL << 30, 768ULL << 20);
    if (!ckpt.empty()) { load_sxw(ckpt, b, sx.pool); sx.pool.refresh_bf16_shadows(b); }
    NativeGenerator gen; gen.init(b, sx);
    const int S = cfg.chunk_size, V = cfg.vocab;

    int n = 0;
    std::ofstream f(out, std::ios::binary);
    std::ifstream in(data); std::string line;
    while (std::getline(in, line)) {
        if (line.find('{') == std::string::npos) continue;
        auto ids = get_field(line, "\"a_ids\"");
        auto ans_a = get_field(line, "\"ans_a\"");
        auto ans_b = get_field(line, "\"ans_b\"");
        int ans_pos = key_pos(line, "\"ans_pos\"") == std::string::npos ? 0
            : std::atoi(line.c_str() + key_pos(line, "\"ans_pos\""));
        if (ids.empty()) continue;
        int ga = ans_a.empty() ? -1 : ans_a[0], gb = ans_b.empty() ? -1 : ans_b[0];
        gen.reset_state(b, sx);
        gen.dfr_cand_host = (ga >= 0 && gb >= 0) ? std::vector<int32_t>{ga, gb} : std::vector<int32_t>{};
        int n_chunks = ans_pos / S + 1;
        for (int c = 0; c < n_chunks - 1; ++c) {
            std::vector<int32_t> cb(S, 1);
            for (int t = 0; t < S; ++t) cb[t] = ids[(size_t)c * S + t];
            gen.commit_chunk(b, sx, cb);
        }
        int off = (n_chunks - 1) * S, fill = ans_pos - off + 1;
        std::vector<int32_t> cb(S, 1);
        for (int t = 0; t < fill && off + t < (int)ids.size(); ++t) cb[t] = ids[(size_t)off + t];
        auto lg = gen.partial_chunk_logits(b, sx, cb, fill);
        // Only dump the answer-relevant columns plus top-5 to keep output compact.
        std::vector<int> top(V); for (int v = 0; v < V; ++v) top[(size_t)v] = v;
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [&](int a, int c) { return lg[(size_t)a] > lg[(size_t)c]; });
        f << "{\"n\":" << n
          << ",\"group\":\"" << get_str(line, "\"group\"") << "\""
          << ",\"text\":\"" << get_str(line, "\"a_text\"") << "\""
          << ",\"ans_pos\":" << ans_pos << ",\"ga\":" << ga << ",\"gb\":" << gb
          << ",\"lg_gold\":" << (ga >= 0 ? lg[(size_t)ga] : 0.0f)
          << ",\"lg_wrong\":" << (gb >= 0 ? lg[(size_t)gb] : 0.0f)
          << ",\"top1\":" << top[0] << ",\"top1_v\":" << lg[(size_t)top[0]]
          << ",\"ctx_has_gold\":";
        bool has_gold = false;
        for (int t = 0; t < ans_pos && t < (int)ids.size(); ++t) if (ids[(size_t)t] == ga) has_gold = true;
        f << (has_gold ? "1" : "0") << ",\"ctx_has_wrong\":";
        bool has_wrong = false;
        for (int t = 0; t < ans_pos && t < (int)ids.size(); ++t) if (ids[(size_t)t] == gb) has_wrong = true;
        f << (has_wrong ? "1" : "0") << "}\n";
        ++n;
    }
    printf("[p0] dumped %d samples to %s (DFR=%s)\n", n, out.c_str(),
           std::getenv("SXPL_DFR") ? std::getenv("SXPL_DFR") : "default");
    return 0;
}

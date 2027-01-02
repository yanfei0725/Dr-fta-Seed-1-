#pragma once
// .sxw custom binary weight format (canonical FP32 master weights, cross-backend identical):
//   [8 bytes magic "SXPL4D1\0"]
//   [uint64 header_json_len][header_json_len bytes UTF-8 JSON: config + ordered tensor descriptors]
//   [padding to 64-byte alignment]
//   [raw FP32 tensor bytes in descriptor order, tightly packed]
#include "core/backend.hpp"
#include "core/memory.hpp"
#include "core/config.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <set>

namespace sxpl {

namespace sxw_detail {
inline std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else o.push_back(c);
    }
    return o;
}
inline uint64_t fnv1a(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t fnv1a_str(const std::string& s) { return fnv1a(s.data(), s.size()); }
inline uint64_t model_struct_hash(const TensorPool& pool) {
    std::vector<std::string> keys;
    keys.reserve(pool.params().size());
    for (auto* p : pool.params()) {
        std::ostringstream os;
        os << p->name << ":[";
        for (size_t d = 0; d < p->shape.size(); ++d) { if (d) os << ','; os << p->shape[d]; }
        os << ']';
        keys.push_back(os.str());
    }
    std::sort(keys.begin(), keys.end());
    uint64_t h = 1469598103934665603ull;
    for (auto& k : keys) { h ^= fnv1a_str(k); h *= 1099511628211ull; }
    return h;
}
inline uint64_t tokenizer_file_hash(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return fnv1a(buf.data(), buf.size());
}
} // namespace sxw_detail

// SXW v2: [8 magic "SXPL4D2\0"][uint64 hlen][header JSON][64B align][FP32 payload][uint64 payload FNV-1a checksum]
// v1 files ("SXPL4D1\0", no footer) remain readable for backward compatibility.
inline void save_sxw(const std::string& path, Backend* b, const TensorPool& pool, const ModelConfig& cfg,
                     uint64_t step = 0, const std::string& tokenizer_path = "") {
    std::vector<std::vector<float>> host_vals(pool.params().size());
    size_t total_floats = 0;
    for (size_t i = 0; i < pool.params().size(); ++i) {
        const auto* p = pool.params()[i];
        host_vals[i].resize((size_t)p->numel);
        if (b->type() == DeviceType::CPU) std::memcpy(host_vals[i].data(), p->w_f32, (size_t)p->numel * 4);
        else b->copy_d2h(host_vals[i].data(), p->w_f32, (size_t)p->numel * 4);
        total_floats += (size_t)p->numel;
    }
    uint64_t payload_hash = sxw_detail::fnv1a_str("");
    for (const auto& hv : host_vals) payload_hash = sxw_detail::fnv1a(hv.data(), hv.size() * 4) ^ (payload_hash * 1099511628211ull);
    uint64_t mhash = sxw_detail::model_struct_hash(pool);
    uint64_t thash = sxw_detail::tokenizer_file_hash(tokenizer_path.empty() ? "K:/SXPL4D/tokenizer/sxpl_bpe.txt" : tokenizer_path);

    std::ostringstream js;
    js << "{\"format\":\"sxpl4d.sxw.v2\",\"step\":" << step << ",\"param_count\":" << pool.params().size()
       << ",\"total_params\":" << pool.total_params()
       << ",\"total_bytes\":" << (total_floats * 4)
       << ",\"model_hash\":\"" << std::hex << mhash << "\",\"tokenizer_hash\":\"" << thash
       << "\",\"payload_checksum\":\"" << payload_hash << std::dec << "\""
       << ",\"config\":{\"vocab\":" << cfg.vocab << ",\"token_width\":" << cfg.token_width
       << ",\"state_width\":" << cfg.state_width << ",\"n_base\":" << cfg.n_base
       << ",\"n_max\":" << cfg.n_max << ",\"active_nodes\":" << cfg.active_nodes
       << ",\"prop_iters\":" << cfg.prop_iters << ",\"chunk_size\":" << cfg.chunk_size << "},\"tensors\":[";
    for (size_t i = 0; i < pool.params().size(); ++i) {
        const auto* p = pool.params()[i];
        if (i) js << ",";
        js << "{\"name\":\"" << sxw_detail::json_escape(p->name) << "\",\"shape\":[";
        for (size_t d = 0; d < p->shape.size(); ++d) { if (d) js << ","; js << p->shape[d]; }
        js << "],\"numel\":" << p->numel << "}";
    }
    js << "]}";
    std::string hdr = js.str();
    if (hdr.size() > (16ULL << 20)) throw std::runtime_error("SXW header too large");

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write .sxw file: " + path);
    char magic[8] = {'S','X','P','L','4','D','2','\0'};
    f.write(magic, 8);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize)hlen);
    size_t pos = 16 + hlen;
    char zeros[64] = {0};
    size_t pad = ((pos + 63) & ~size_t(63)) - pos;
    if (pad) f.write(zeros, (std::streamsize)pad);
    for (const auto& hv : host_vals) f.write(reinterpret_cast<const char*>(hv.data()), (std::streamsize)(hv.size() * 4));
    f.write(reinterpret_cast<const char*>(&payload_hash), 8);
    f.flush();
    if (!f) throw std::runtime_error("Failed writing .sxw data: " + path);
}

inline void load_sxw(const std::string& path, Backend* b, TensorPool& pool, bool allow_partial = false) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open .sxw file: " + path);
    std::streamoff file_size = f.tellg();
    if (file_size < 40) throw std::runtime_error("SXW file too short: " + path);
    f.seekg(0, std::ios::beg);
    char magic[8];
    f.read(magic, 8);
    bool is_v2 = (std::memcmp(magic, "SXPL4D2\0", 8) == 0);
    if (!is_v2 && std::memcmp(magic, "SXPL4D1\0", 8) != 0) throw std::runtime_error("Invalid .sxw magic: " + path);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (16ULL << 20)) throw std::runtime_error("Invalid .sxw header length: " + path);
    std::string hdr((size_t)hlen, '\0');
    f.read(&hdr[0], (std::streamsize)hlen);
    if (!f) throw std::runtime_error("Truncated .sxw header: " + path);
    size_t pos = 16 + hlen;
    size_t aligned = (pos + 63) & ~size_t(63);
    if ((std::streamoff)aligned > file_size) throw std::runtime_error("Truncated .sxw padding: " + path);
    f.seekg((std::streamoff)aligned, std::ios::beg);

    std::set<std::string> seen;
    std::vector<std::string> missing, unexpected, shape_mismatch;
    std::vector<char> tmp;
    uint64_t checksum = sxw_detail::fnv1a_str("");
    size_t idx = 0;
    while (idx < hdr.size()) {
        size_t npos = hdr.find("\"name\":\"", idx);
        if (npos == std::string::npos) break;
        size_t ns = npos + 8, ne = hdr.find('"', ns);
        if (ne == std::string::npos) throw std::runtime_error("Malformed .sxw name descriptor");
        std::string name = hdr.substr(ns, ne - ns);
        size_t spos = hdr.find("\"shape\":[", ne);
        if (spos == std::string::npos) throw std::runtime_error("Malformed .sxw shape descriptor");
        size_t ss = spos + 9, se = hdr.find(']', ss);
        if (se == std::string::npos) throw std::runtime_error("Malformed .sxw shape end");
        std::string shs = hdr.substr(ss, se - ss);
        std::vector<int64_t> shp;
        std::stringstream ss_st(shs);
        std::string item;
        while (std::getline(ss_st, item, ',')) {
            item = TomlConfig::trim(item);
            if (!item.empty()) shp.push_back(std::stoll(item));
        }
        if (!seen.insert(name).second) throw std::runtime_error("Duplicate parameter descriptor in .sxw: " + name);
        ParamTensor* p = pool.find(name);
        if (!p) { unexpected.push_back(name); idx = se + 1; continue; }
        if (shp != p->shape) {
            shape_mismatch.push_back(name);
            idx = se + 1;
            continue;
        }
        size_t bytes = (size_t)p->numel * 4;
        tmp.resize(bytes);
        f.read(tmp.data(), (std::streamsize)bytes);
        if (!f) throw std::runtime_error("Unexpected EOF reading .sxw param: " + name);
        checksum = sxw_detail::fnv1a(tmp.data(), bytes) ^ (checksum * 1099511628211ull);
        if (b->type() == DeviceType::CPU) std::memcpy(p->w_f32, tmp.data(), bytes);
        else b->copy_h2d(p->w_f32, tmp.data(), bytes);
        idx = se + 1;
    }
    for (auto* p : pool.params()) {
        if (!seen.count(p->name)) {
            // R7-COND: low-rank LM-head adapter is zero-initialised residual; old 113-param
            // checkpoints load compatibly with forward bitwise unchanged.
            if (p->name == "w_lm_adapt_a" || p->name == "w_lm_adapt_b" ||
                p->name.rfind("w_carm_", 0) == 0 || p->name.rfind("b_carm_", 0) == 0 ||
                p->name.rfind("w_ugd_", 0) == 0 || p->name.rfind("b_ugd_", 0) == 0 ||
                p->name.rfind("rat_ugd_", 0) == 0 || p->name == "ugd_tau" ||
                p->name.rfind("w_align_", 0) == 0 || p->name.rfind("w_dfr_", 0) == 0 ||
                p->name.rfind("rat_dfr_", 0) == 0) continue;
            missing.push_back(p->name);
        }
    }
    std::string checksum_status = "v1_unchecked";
    if (is_v2) {
        uint64_t expected = 0;
        if ((std::streamoff)(f.tellg() + (std::streamoff)8) > file_size) throw std::runtime_error("Missing .sxw v2 checksum footer");
        f.read(reinterpret_cast<char*>(&expected), 8);
        checksum_status = (checksum == expected) ? "OK" : "MISMATCH";
        if (checksum != expected) throw std::runtime_error("SXW v2 payload checksum mismatch: " + path);
    }
    printf("[sxw] file=%s format=%s expected=%zu loaded=%zu missing=%zu unexpected=%zu shape_mismatch=%zu checksum=%s\n",
           path.c_str(), is_v2 ? "v2" : "v1", pool.params().size(), pool.params().size() - missing.size() - shape_mismatch.size(),
           missing.size(), unexpected.size(), shape_mismatch.size(), checksum_status.c_str());
    if (!missing.empty()) {
        std::string msg = "SXW incomplete parameter coverage, missing=" + std::to_string(missing.size()) + ": ";
        for (size_t i = 0; i < std::min<size_t>(missing.size(), 8); ++i) msg += missing[i] + (i + 1 < missing.size() ? "," : "");
        if (!allow_partial) throw std::runtime_error(msg);
    }
    if (!unexpected.empty() && !allow_partial) {
        std::string msg = "SXW unexpected parameters, count=" + std::to_string(unexpected.size()) + ": ";
        for (size_t i = 0; i < std::min<size_t>(unexpected.size(), 8); ++i) msg += unexpected[i] + (i + 1 < unexpected.size() ? "," : "");
        throw std::runtime_error(msg);
    }
    if (!shape_mismatch.empty()) throw std::runtime_error("SXW shape_mismatch count=" + std::to_string(shape_mismatch.size()) + " first=" + shape_mismatch[0]);
    pool.refresh_bf16_shadows(b);
}

} // namespace sxpl

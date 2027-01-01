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
} // namespace sxw_detail

inline void save_sxw(const std::string& path, Backend* b, const TensorPool& pool, const ModelConfig& cfg, uint64_t step = 0) {
    std::vector<std::vector<float>> host_vals(pool.params().size());
    size_t total_floats = 0;
    for (size_t i = 0; i < pool.params().size(); ++i) {
        const auto* p = pool.params()[i];
        host_vals[i].resize((size_t)p->numel);
        if (b->type() == DeviceType::CPU) std::memcpy(host_vals[i].data(), p->w_f32, (size_t)p->numel * 4);
        else b->copy_d2h(host_vals[i].data(), p->w_f32, (size_t)p->numel * 4);
        total_floats += (size_t)p->numel;
    }

    std::ostringstream js;
    js << "{\"format\":\"sxpl4d.sxw.v1\",\"step\":" << step << ",\"param_count\":" << pool.params().size()
       << ",\"total_params\":" << pool.total_params()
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

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write .sxw file: " + path);
    char magic[8] = {'S','X','P','L','4','D','1','\0'};
    f.write(magic, 8);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize)hlen);
    size_t pos = 16 + hlen;
    char zeros[64] = {0};
    size_t pad = ((pos + 63) & ~size_t(63)) - pos;
    if (pad) f.write(zeros, (std::streamsize)pad);
    for (const auto& hv : host_vals) {
        f.write(reinterpret_cast<const char*>(hv.data()), (std::streamsize)(hv.size() * 4));
    }
    f.flush();
    if (!f) throw std::runtime_error("Failed writing .sxw data: " + path);
}

inline void load_sxw(const std::string& path, Backend* b, TensorPool& pool) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open .sxw file: " + path);
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "SXPL4D1\0", 8) != 0) throw std::runtime_error("Invalid .sxw magic: " + path);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    std::string hdr((size_t)hlen, '\0');
    f.read(&hdr[0], (std::streamsize)hlen);
    size_t pos = 16 + hlen;
    size_t aligned = (pos + 63) & ~size_t(63);
    f.seekg((std::streamoff)aligned, std::ios::beg);

    // Map names to ParamTensor* in pool (tolerant to order differences, checks shape)
    std::vector<char> tmp;
    size_t idx = 0;
    while (idx < hdr.size()) {
        size_t npos = hdr.find("\"name\":\"", idx);
        if (npos == std::string::npos) break;
        size_t ns = npos + 8, ne = hdr.find('"', ns);
        std::string name = hdr.substr(ns, ne - ns);
        size_t spos = hdr.find("\"shape\":[", ne);
        size_t ss = spos + 9, se = hdr.find(']', ss);
        std::string shs = hdr.substr(ss, se - ss);
        std::vector<int64_t> shp;
        std::stringstream ss_st(shs);
        std::string item;
        while (std::getline(ss_st, item, ',')) {
            item = TomlConfig::trim(item);
            if (!item.empty()) shp.push_back(std::stoll(item));
        }
        ParamTensor* p = pool.find(name);
        if (!p) throw std::runtime_error("Parameter missing in model when loading .sxw: " + name);
        if (shp != p->shape) throw std::runtime_error("Shape mismatch loading .sxw param: " + name);
        size_t bytes = (size_t)p->numel * 4;
        tmp.resize(bytes);
        f.read(tmp.data(), (std::streamsize)bytes);
        if (!f) throw std::runtime_error("Unexpected EOF reading .sxw param: " + name);
        if (b->type() == DeviceType::CPU) std::memcpy(p->w_f32, tmp.data(), bytes);
        else b->copy_h2d(p->w_f32, tmp.data(), bytes);
        idx = se + 1;
    }
    pool.refresh_bf16_shadows(b);
}

} // namespace sxpl

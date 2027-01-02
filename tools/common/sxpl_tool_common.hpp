#pragma once
// Shared native C++20 utilities for SXPL-4D train / infer / eval executables.
// Zero Python in training/inference loops; BLAPO-only (never Adam/AdamW/Adafactor).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "propagation/sxpl4d_model.hpp"
#include "optim/blapo.hpp"
#include "core/sxw.hpp"
#include "language/tokenizer.hpp"
#include "hip/hip_backend.hpp"
#include "core/hip_kernel_api.h"
#include <hip/hip_runtime.h>
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <sstream>
#include <fstream>
#include <memory>
#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <filesystem>

namespace sxpl {

inline float bf16_to_float_u16(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

inline std::vector<float> bf16_ptr_to_host_float(Backend* b, const void* ptr, size_t n_elems) {
    std::vector<uint16_t> raw(n_elems);
    b->copy_d2h(raw.data(), ptr, n_elems * 2);
    std::vector<float> out(n_elems);
    for (size_t i = 0; i < n_elems; ++i) out[i] = bf16_to_float_u16(raw[i]);
    return out;
}

inline void build_blapo_for_pool(BlapoOptimizer& opt, TensorPool& pool, int diag_on = 0) {
    std::vector<BlapoGroupConfig> groups = {
        BlapoGroupConfig::embedding(), BlapoGroupConfig::propagation(),
        BlapoGroupConfig::matrix(), BlapoGroupConfig::readout(), BlapoGroupConfig::norm_packed(),
        BlapoGroupConfig::ast_head()
    };
    std::vector<BlapoParamSpec> specs;
    // R7-STAGE1: optional trainable-parameter allowlist (comma-separated exact names or prefix*).
    // Frozen params are excluded from BLAPO build entirely, so their weights stay bitwise unchanged.
    std::string train_only;
    if (const char* e = std::getenv("SXPL_TRAIN_ONLY")) train_only = e;
    for (auto* p : pool.params()) {
        bool is2d = (p->is_2d && p->shape.size() == 2 && p->shape[0] >= 32 && p->shape[1] >= 32);
        BlapoParamSpec s{};
        s.name = p->name;
        s.gid = p->gid;
        s.d_weight = p->w_f32;
        s.d_grad = p->dw_f32;
        s.numel = (int)p->numel;
        s.rows = is2d ? (int)p->shape[0] : 0;
        s.cols = is2d ? (int)p->shape[1] : 0;
        s.k_override = is2d ? 0 : 1024;
        s.requires_grad = true;
        if (!train_only.empty()) {
            bool match = false;
            std::stringstream ss(train_only);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (item.empty()) continue;
                if (item.back() == '*') {
                    if (p->name.rfind(item.substr(0, item.size() - 1), 0) == 0) match = true;
                } else if (p->name == item) match = true;
            }
            s.requires_grad = match;
        }
        specs.push_back(s);
    }
    opt.load_dll(L"K:\\SXPL4D\\third_party\\snor_local\\blapo_ffi.dll", 8192);
    BlapoStepPath bp = BlapoStepPath::Auto;
    if (const char* pe = std::getenv("SXPL_BLAPO_PATH")) {
        int pv = std::atoi(pe);
        if (pv == 1) bp = BlapoStepPath::SmallINELowLds;
        else if (pv == 2) bp = BlapoStepPath::SmallINE;
        else if (pv == 3) bp = BlapoStepPath::LargeINE;
    }
    opt.build(groups, specs, bp, diag_on);
    if (opt.version() != BlapoOptimizer::kExpectedVersion) {
        throw std::runtime_error("BLAPO version mismatch: expected 25261214, got " + std::to_string(opt.version()));
    }
}

// N2: BLAPO State v2 with name-aware signature, DLL version, exact array lengths and checksum.
inline const TensorPool* g_blapo_state_pool = nullptr;
namespace blapo_v2_detail {
inline uint64_t fnv1a(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t state_signature_hash(const BlapoOptimizer::StateSnapshot& st, int version, const TensorPool* pool) {
    uint64_t h = fnv1a(&version, 4);
    for (size_t i = 0; i < st.signature.size(); ++i) {
        const auto& s = st.signature[i];
        h ^= fnv1a(&s.n, 4); h *= 1099511628211ull;
        h ^= fnv1a(&s.k, 4); h *= 1099511628211ull;
        h ^= fnv1a(&s.gid, 4); h *= 1099511628211ull;
        if (pool && i < pool->params().size()) {
            const auto& nm = pool->params()[i]->name;
            h ^= fnv1a(nm.data(), nm.size()); h *= 1099511628211ull;
        }
    }
    return h;
}
} // namespace blapo_v2_detail

inline void save_blapo_state(const BlapoOptimizer::StateSnapshot& st, const std::string& path,
                             int version = BlapoOptimizer::kExpectedVersion, const TensorPool* pool = nullptr) {
    uint64_t sig_hash = blapo_v2_detail::state_signature_hash(st, version, pool ? pool : g_blapo_state_pool);
    std::ostringstream buf(std::ios::binary);
    auto wr_i32 = [&](int32_t v) { buf.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_u64 = [&](uint64_t v) { buf.write(reinterpret_cast<const char*>(&v), 8); };
    auto wr_f32v = [&](const std::vector<float>& v) {
        wr_u64(v.size());
        if (!v.empty()) buf.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * 4));
    };
    wr_i32(st.applied_steps);
    wr_f32v(st.v_opt); wr_f32v(st.T); wr_f32v(st.d_opt); wr_f32v(st.d_raw);
    wr_f32v(st.S_group); wr_f32v(st.rcount); wr_f32v(st.rgroup);
    wr_u64(st.v_raw_bf16.size());
    if (!st.v_raw_bf16.empty()) buf.write(reinterpret_cast<const char*>(st.v_raw_bf16.data()), (std::streamsize)(st.v_raw_bf16.size() * 2));
    wr_f32v(st.S_partial); wr_f32v(st.coef); // E5-2: extended BLAPO INE state
    std::string body = buf.str();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write BLAPO state: " + path);
    char magic[8] = {'B','L','A','P','O','V','2','\0'};
    f.write(magic, 8);
    int32_t fver = version; uint64_t crc = blapo_v2_detail::fnv1a(body.data(), body.size());
    f.write(reinterpret_cast<const char*>(&fver), 4);
    f.write(reinterpret_cast<const char*>(&sig_hash), 8);
    f.write(body.data(), (std::streamsize)body.size());
    f.write(reinterpret_cast<const char*>(&crc), 8);
    f.flush();
    if (!f) throw std::runtime_error("Failed writing BLAPO state: " + path);
}
inline void save_blapo_state(const BlapoOptimizer::StateSnapshot& st, const std::string& path, const TensorPool& pool) {
    save_blapo_state(st, path, BlapoOptimizer::kExpectedVersion, &pool);
}

inline void load_blapo_state_into(BlapoOptimizer& opt, const std::string& path, const TensorPool* pool = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot read BLAPO state: " + path);
    std::streamoff fsize = f.tellg();
    if (fsize < 24) throw std::runtime_error("BLAPO state too short: " + path);
    f.seekg(0, std::ios::beg);
    char magic[8]; f.read(magic, 8);
    bool is_v2 = (std::memcmp(magic, "BLAPOV2\0", 8) == 0);
    auto cur = opt.export_state();
    int32_t ver = opt.version();
    if (is_v2) {
        int32_t file_ver = 0; uint64_t sig_hash = 0;
        f.read(reinterpret_cast<char*>(&file_ver), 4);
        f.read(reinterpret_cast<char*>(&sig_hash), 8);
        if (file_ver != ver) throw std::runtime_error("BLAPO state DLL version mismatch: file=" + std::to_string(file_ver) + " current=" + std::to_string(ver));
        uint64_t expected_sig = blapo_v2_detail::state_signature_hash(cur, ver, pool ? pool : g_blapo_state_pool);
        if (sig_hash != expected_sig) throw std::runtime_error("BLAPO state signature mismatch (model/param order/groups differ)");
        std::streamoff body_bytes = fsize - 8 - 4 - 8 - 8;
        if (body_bytes < 4) throw std::runtime_error("BLAPO state body truncated");
        std::vector<char> body((size_t)body_bytes);
        f.read(body.data(), body_bytes);
        uint64_t crc_file = 0; f.read(reinterpret_cast<char*>(&crc_file), 8);
        uint64_t crc_calc = blapo_v2_detail::fnv1a(body.data(), body.size());
        if (crc_file != crc_calc) throw std::runtime_error("BLAPO state checksum mismatch");
        std::istringstream bs(std::string(body.data(), body.size()), std::ios::binary);
        auto rd_exact = [&](void* dst, size_t n) {
            if (!bs.read(reinterpret_cast<char*>(dst), (std::streamsize)n)) throw std::runtime_error("BLAPO state truncated body");
        };
        rd_exact(&cur.applied_steps, 4);
        auto rd_f32v_exact = [&](std::vector<float>& v) {
            uint64_t n = 0; rd_exact(&n, 8);
            if (n != v.size()) throw std::runtime_error("BLAPO state array length mismatch: expected " + std::to_string(v.size()) + " got " + std::to_string(n));
            if (n) rd_exact(v.data(), (size_t)n * 4);
        };
        rd_f32v_exact(cur.v_opt); rd_f32v_exact(cur.T); rd_f32v_exact(cur.d_opt); rd_f32v_exact(cur.d_raw);
        rd_f32v_exact(cur.S_group); rd_f32v_exact(cur.rcount); rd_f32v_exact(cur.rgroup);
        uint64_t nb = 0; rd_exact(&nb, 8);
        if (nb != cur.v_raw_bf16.size()) throw std::runtime_error("BLAPO state bf16 array length mismatch");
        if (nb) rd_exact(cur.v_raw_bf16.data(), (size_t)nb * 2);
        if (bs.peek() != std::char_traits<char>::eof()) {
            rd_f32v_exact(cur.S_partial); rd_f32v_exact(cur.coef);
        } else {
            printf("[blapo-v2] legacy v2 file without E5-2 extended INE state (S_partial/coef zeroed)\n");
        }
        opt.import_state(cur);
        printf("[blapo-v2] loaded signature=%016llx steps=%d version=%d\n",
               (unsigned long long)sig_hash, cur.applied_steps, ver);
        return;
    }
    // Legacy v1: still enforce exact lengths and overflow checks before any GPU copy.
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(&cur.applied_steps), 4);
    auto rd_f32v = [&](std::vector<float>& v) {
        uint64_t n = 0; f.read(reinterpret_cast<char*>(&n), 8);
        if (n != v.size() || n > (uint64_t)(1 << 30)) throw std::runtime_error("BLAPO v1 array length mismatch");
        if (n) f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
        if (!f) throw std::runtime_error("BLAPO v1 truncated array");
    };
    rd_f32v(cur.v_opt); rd_f32v(cur.T); rd_f32v(cur.d_opt); rd_f32v(cur.d_raw);
    rd_f32v(cur.S_group); rd_f32v(cur.rcount); rd_f32v(cur.rgroup);
    uint64_t nb = 0; f.read(reinterpret_cast<char*>(&nb), 8);
    if (nb != cur.v_raw_bf16.size() || nb > (uint64_t)(1 << 31)) throw std::runtime_error("BLAPO v1 bf16 array length mismatch");
    if (nb) f.read(reinterpret_cast<char*>(cur.v_raw_bf16.data()), (std::streamsize)(nb * 2));
    if (!f) throw std::runtime_error("BLAPO v1 truncated bf16 array");
    opt.import_state(cur);
    printf("[blapo-v1] loaded with strict length check steps=%d\n", cur.applied_steps);
}
inline void load_blapo_state_into(BlapoOptimizer& opt, const std::string& path, const TensorPool& pool) {
    load_blapo_state_into(opt, path, &pool);
}

inline std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        unsigned char uc = (unsigned char)c;
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (uc < 0x20) {
            char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", (int)uc); o += buf;
        } else o += c;
    }
    return o;
}

// Minimal JSON string field extractor (handles \" \\ \n \r \t \uXXXX)
inline bool json_get_string(const std::string& obj, const std::string& key, std::string& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\r' || obj[p] == '\n')) ++p;
    if (p >= obj.size() || obj[p] != '"') return false;
    ++p;
    out.clear();
    while (p < obj.size()) {
        char c = obj[p++];
        if (c == '"') return true;
        if (c == '\\' && p < obj.size()) {
            char e = obj[p++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == '"') out.push_back('"');
            else if (e == '\\') out.push_back('\\');
            else if (e == '/') out.push_back('/');
            else if (e == 'u' && p + 4 <= obj.size()) {
                unsigned int code = (unsigned int)std::stoul(obj.substr(p, 4), nullptr, 16);
                p += 4;
                // UTF-8 encode BMP codepoint
                if (code < 0x80) out.push_back((char)code);
                else if (code < 0x800) {
                    out.push_back((char)(0xC0 | (code >> 6)));
                    out.push_back((char)(0x80 | (code & 0x3F)));
                } else {
                    out.push_back((char)(0xE0 | (code >> 12)));
                    out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                    out.push_back((char)(0x80 | (code & 0x3F)));
                }
            } else out.push_back(e);
        } else out.push_back(c);
    }
    return false;
}

inline bool json_get_int(const std::string& obj, const std::string& key, int& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && obj[p] == ' ') ++p;
    try { out = std::stoi(obj.substr(p)); return true; } catch (...) { return false; }
}

inline bool json_get_double(const std::string& obj, const std::string& key, double& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && obj[p] == ' ') ++p;
    try { out = std::stod(obj.substr(p)); return true; } catch (...) { return false; }
}

// Parse flat "cues" array of [substring, int_class] pairs -> vector of (substring, class_id)
inline std::vector<std::pair<std::string, int>> json_get_cues(const std::string& obj) {
    std::vector<std::pair<std::string, int>> out;
    size_t p = obj.find("\"cues\"");
    if (p == std::string::npos) return out;
    p = obj.find('[', p);
    if (p == std::string::npos) return out;
    ++p;
    while (p < obj.size()) {
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == ',' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p >= obj.size() || obj[p] == ']') break;
        if (obj[p] != '[') break;
        ++p;
        while (p < obj.size() && obj[p] == ' ') ++p;
        if (p >= obj.size() || obj[p] != '"') break;
        ++p;
        std::string sub;
        while (p < obj.size()) {
            char c = obj[p++];
            if (c == '"') break;
            if (c == '\\' && p < obj.size()) {
                char e = obj[p++];
                if (e == 'n') sub.push_back('\n');
                else if (e == 'r') sub.push_back('\r');
                else if (e == 't') sub.push_back('\t');
                else if (e == '"') sub.push_back('"');
                else if (e == '\\') sub.push_back('\\');
                else sub.push_back(e);
            } else sub.push_back(c);
        }
        size_t comma = obj.find(',', p);
        if (comma == std::string::npos) break;
        size_t rb = obj.find(']', comma);
        if (rb == std::string::npos) break;
        int cls = -1;
        try { cls = std::stoi(obj.substr(comma + 1, rb - comma - 1)); } catch (...) { cls = -1; }
        if (cls >= 0 && cls < 7 && !sub.empty()) out.emplace_back(sub, cls);
        p = rb + 1;
    }
    return out;
}

// ---------------- Memory-mapped physical bucket ----------------
struct MappedFile {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = NULL;
    void* view = nullptr;
    size_t bytes = 0;
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() { close(); }
    void open_ro(const std::string& path) {
        close();
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER sz{};
        GetFileSizeEx(hFile, &sz);
        bytes = (size_t)sz.QuadPart;
        if (bytes == 0) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return; }
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return; }
        view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!view) { CloseHandle(hMap); hMap = NULL; CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
    }
    void close() {
        if (view) { UnmapViewOfFile(view); view = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = NULL; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
        bytes = 0;
    }
    bool ok() const { return view != nullptr; }
};

struct PhysicalBucket {
    int l = 0, c = 0, sigma = 0;
    std::string dir;
    std::shared_ptr<MappedFile> tok_f = std::make_shared<MappedFile>();
    std::shared_ptr<MappedFile> ast_f = std::make_shared<MappedFile>();
    std::shared_ptr<MappedFile> off_f = std::make_shared<MappedFile>();
    std::shared_ptr<MappedFile> cons_f = std::make_shared<MappedFile>();
    const uint16_t* tok = nullptr;
    const uint8_t* ast = nullptr;
    const uint32_t* offs = nullptr;
    const uint16_t* cons = nullptr;
    int64_t n_tokens = 0, n_docs = 0, n_pairs = 0;

    void open(const std::string& d, int lang_i, int cont_i, int sg) {
        dir = d; l = lang_i; c = cont_i; sigma = sg;
        tok_f->open_ro(d + "\\tokens.u16");
        if (tok_f->ok()) {
            tok = reinterpret_cast<const uint16_t*>(tok_f->view);
            n_tokens = (int64_t)(tok_f->bytes / 2);
            ast_f->open_ro(d + "\\ast.u8");
            if (ast_f->ok()) ast = reinterpret_cast<const uint8_t*>(ast_f->view);
            off_f->open_ro(d + "\\offsets.u32");
            if (off_f->ok()) { offs = reinterpret_cast<const uint32_t*>(off_f->view); n_docs = (int64_t)(off_f->bytes / 8); }
            cons_f->open_ro(d + "\\cons.u16");
            if (cons_f->ok()) {
                cons = reinterpret_cast<const uint16_t*>(cons_f->view);
                // Each pair = 2 sequences x 512 uint16 tokens = 2*512*sizeof(uint16_t) = 2048 bytes.
                n_pairs = (int64_t)(cons_f->bytes / (size_t)(2 * 512 * sizeof(uint16_t)));
            }
        }
    }
    bool valid() const { return tok != nullptr && n_tokens > 0; }
};

struct DeviceBatch {
    void *p_tok = nullptr, *p_tlm = nullptr, *p_trec = nullptr, *p_tast = nullptr;
    size_t cap_elems = 0;
    StepInputs in;
    void ensure(Backend* b, int B, int n_chunks, int S) {
        size_t need = (size_t)B * n_chunks * S;
        if (need > cap_elems || !p_tok) {
            release(b);
            p_tok = b->malloc_raw(need * 4);
            p_tlm = b->malloc_raw(need * 4);
            p_trec = b->malloc_raw(need * 4);
            p_tast = b->malloc_raw(need * 4);
            cap_elems = need;
        }
        in.B = B; in.n_chunks = n_chunks;
        in.tokens_i32 = Tensor(p_tok, DType::I32, {(int64_t)n_chunks, B, S}, false);
        in.targets_lm_i32 = Tensor(p_tlm, DType::I32, {(int64_t)n_chunks, B, S}, false);
        in.targets_rec_i32 = Tensor(p_trec, DType::I32, {(int64_t)n_chunks, B, S}, false);
        in.targets_ast_i32 = Tensor(p_tast, DType::I32, {(int64_t)n_chunks, B, S}, false);
        in.has_cons_pairs = false;
        in.cons_pairs = 0;
    }
    void upload(Backend* b, const std::vector<int32_t>& t, const std::vector<int32_t>& l,
                const std::vector<int32_t>& r, const std::vector<int32_t>& a) {
        size_t n = (size_t)in.n_chunks * in.B * (size_t)in.tokens_i32.shape[2];
        b->copy_h2d(p_tok, t.data(), n * 4);
        b->copy_h2d(p_tlm, l.data(), n * 4);
        b->copy_h2d(p_trec, r.data(), n * 4);
        b->copy_h2d(p_tast, a.data(), n * 4);
    }
    void release(Backend* b) {
        for (void** p : {&p_tok, &p_tlm, &p_trec, &p_tast}) {
            if (*p) { b->free_raw(*p); *p = nullptr; }
        }
        cap_elems = 0;
    }
};

struct ScheduleEntry {
    int l = 0, c = 0, sigma = 0;
    std::string dir;
    double p = 0;
    int64_t n_tokens = 0, n_docs = 0, n_pairs = 0;
    std::shared_ptr<PhysicalBucket> pb;
};

class NativeDataLoader {
public:
    std::vector<ScheduleEntry> entries;
    std::vector<double> deficit;
    std::mt19937_64 rng;
    uint64_t total_batches_drawn = 0;
    std::vector<uint64_t> bucket_draw_counts;
    int fixed_entry_idx = -1; // optional fixed bucket override

    struct LoaderState {
        std::string rng_state;
        std::vector<double> deficit;
        std::vector<uint64_t> bucket_draw_counts;
        uint64_t total_batches_drawn = 0;
    };
    LoaderState export_state() const {
        LoaderState s;
        std::ostringstream os(std::ios::binary); os << rng;
        s.rng_state = os.str();
        s.deficit = deficit; s.bucket_draw_counts = bucket_draw_counts;
        s.total_batches_drawn = total_batches_drawn;
        return s;
    }
    void import_state(const LoaderState& s) {
        if (s.deficit.size() != entries.size() || s.bucket_draw_counts.size() != entries.size())
            throw std::runtime_error("DataLoader state bucket count mismatch");
        std::istringstream is(s.rng_state, std::ios::binary); is >> rng;
        if (!is) throw std::runtime_error("DataLoader RNG state invalid");
        deficit = s.deficit; bucket_draw_counts = s.bucket_draw_counts;
        total_batches_drawn = s.total_batches_drawn;
    }

    void load_schedule(const std::string& tsv_path, int L_seq_min, double structured_weight_mult, uint64_t seed) {
        rng.seed(seed);
        std::ifstream f(tsv_path);
        if (!f) throw std::runtime_error("Cannot open schedule TSV: " + tsv_path);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            ScheduleEntry e;
            if (!(iss >> e.l >> e.c >> e.sigma >> e.dir >> e.p >> e.n_tokens >> e.n_docs >> e.n_pairs)) continue;
            if (e.c == 6) e.p *= structured_weight_mult;
            if (e.n_tokens < L_seq_min + 8 || e.p <= 0.0) continue;
            auto pb = std::make_shared<PhysicalBucket>();
            pb->open(e.dir, e.l, e.c, e.sigma);
            if (!pb->valid() || pb->n_tokens < L_seq_min + 8) continue;
            e.pb = pb;
            e.n_tokens = pb->n_tokens;
            e.n_pairs = pb->n_pairs;
            entries.push_back(e);
        }
        if (entries.empty()) throw std::runtime_error("No usable schedule entries after L_seq filter: " + tsv_path);
        double s = 0;
        for (auto& e : entries) s += e.p;
        for (auto& e : entries) e.p /= s;
        deficit.assign(entries.size(), 0.0);
        bucket_draw_counts.assign(entries.size(), 0);
    }

    size_t pick_bucket() {
        if (fixed_entry_idx >= 0 && fixed_entry_idx < (int)entries.size()) return (size_t)fixed_entry_idx;
        size_t best = 0;
        double bv = -1e100;
        for (size_t i = 0; i < entries.size(); ++i) {
            deficit[i] += entries[i].p;
            if (deficit[i] > bv) { bv = deficit[i]; best = i; }
        }
        deficit[best] -= 1.0;
        bucket_draw_counts[best]++;
        total_batches_drawn++;
        return best;
    }
};

class NativeGenerator {
public:
    std::unique_ptr<Arena> state_arena;
    std::unique_ptr<Arena> scratch_arena;
    Tensor H_s, pos_s, z_s, act_s, F_s;
    void* d_ids_cur = nullptr;
    void* d_logits_out = nullptr;
    size_t logits_out_elems = 0;
    // N8/N9 GPU sampling scratch (only the final token id is copied D2H)
    void* d_sample_f32 = nullptr;
    void* d_sample_hist = nullptr;
    void* d_sample_id = nullptr;
    // SXPL-DFR Oracle: when >= 0, inject this gold fact token into the DFR decision
    // operator at every eval step, bypassing retrieval. Used for A/B/C/D oracle ceiling tests.
    int32_t dfr_oracle_fact_id = -1;
    void* d_oracle_ids = nullptr;
    // FCR P0 fix: answer-candidate token ids [K] used by DFR F_theta(q,f,a_i).
    std::vector<int32_t> dfr_cand_host;
    void* d_cand_ids = nullptr;
    size_t sample_hist_cap = 1024;

    void init(Backend* b, SXPLModel& m) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        scratch_arena = std::make_unique<Arena>();
        scratch_arena->init(3ULL << 30, b->type() == DeviceType::CPU, b->hip_device_id(), b);
        state_arena = std::make_unique<Arena>();
        state_arena->init(64ULL << 20, b->type() == DeviceType::CPU, b->hip_device_id(), b);
        d_ids_cur = b->malloc_raw((size_t)S * 4);
        d_oracle_ids = b->malloc_raw((size_t)S * 4);
        d_cand_ids = b->malloc_raw((size_t)64 * 4);
        logits_out_elems = (size_t)S * V;
        d_logits_out = b->malloc_raw(logits_out_elems * 2);
        if (b->type() == DeviceType::HIP) {
            d_sample_f32 = b->malloc_raw((size_t)V * 4);
            d_sample_hist = b->malloc_raw(sample_hist_cap * 4);
            d_sample_id = b->malloc_raw(4);
        }
        m.init_event_carry(1);
        reset_state(b, m);
    }

    void release(Backend* b) {
        if (d_ids_cur) { b->free_raw(d_ids_cur); d_ids_cur = nullptr; }
        if (d_oracle_ids) { b->free_raw(d_oracle_ids); d_oracle_ids = nullptr; }
        if (d_cand_ids) { b->free_raw(d_cand_ids); d_cand_ids = nullptr; }
        if (d_logits_out) { b->free_raw(d_logits_out); d_logits_out = nullptr; }
        if (d_sample_f32) { b->free_raw(d_sample_f32); d_sample_f32 = nullptr; }
        if (d_sample_hist) { b->free_raw(d_sample_hist); d_sample_hist = nullptr; }
        if (d_sample_id) { b->free_raw(d_sample_id); d_sample_id = nullptr; }
        state_arena.reset(); scratch_arena.reset();
    }

    void reset_state(Backend* b, SXPLModel& m) {
        state_arena->reset();
        m.make_initial_state_tensors(1, *state_arena, H_s, pos_s, z_s, act_s, F_s, m.cur_N);
        m.reset_event_carry(); // N5: new sequence clears Event Encoder carry
        m.reset_carm_memory(); // CARM-X C2: new sequence clears episodic memory
    }

    // v0.2 P0-3 inference-side mitigations (env-gated; default off):
    //   SXPL_REP_PENALTY (float, e.g. 1.15): CTRL-style repetition penalty on recently generated ids
    //   SXPL_REP_WINDOW  (int, default 64)
    //   SXPL_STATE_NORM_CAP (float, e.g. 22.0): rescale H state to cap when its L2 norm exceeds cap (after chunk commits)
    static float rep_penalty_env() {
        const char* e = std::getenv("SXPL_REP_PENALTY");
        return e ? (float)std::atof(e) : 0.f;
    }
    static int rep_window_env() {
        const char* e = std::getenv("SXPL_REP_WINDOW");
        return e ? std::atoi(e) : 64;
    }
    // N9: generated_only (default, preserves legacy behaviour) | full_context (prompt + generated)
    static bool rep_full_context() {
        const char* e = std::getenv("SXPL_REP_SCOPE");
        return e && std::string(e) == "full_context";
    }
    static bool gpu_sample_enabled(Backend* b) {
        if (b->type() != DeviceType::HIP) return false;
        const char* e = std::getenv("SXPL_GPU_SAMPLE");
        return !(e && std::atoi(e) == 0);
    }
    static void apply_rep_penalty(std::vector<float>& lg, const std::vector<int32_t>& hist, int V, float pen, int win) {
        if (pen <= 0.f) return;
        int n = (int)hist.size();
        int start = std::max(0, n - std::max(1, win));
        for (int i = start; i < n; ++i) {
            int id = hist[(size_t)i];
            if (id < 0 || id >= V) continue;
            float x = lg[(size_t)id];
            lg[(size_t)id] = (x > 0.f) ? (x / pen) : (x * pen);
        }
    }
    static inline uint16_t float_to_bf16_u16(float f) {
        uint32_t u; std::memcpy(&u, &f, 4);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return (uint16_t)(u >> 16);
    }
    static void clamp_state_norm(Backend* b, Tensor H_s) {
        const char* e = std::getenv("SXPL_STATE_NORM_CAP");
        float cap = e ? (float)std::atof(e) : 0.f;
        if (cap <= 0.f) return;
        size_t n = (size_t)H_s.numel();
        std::vector<uint16_t> raw(n);
        b->copy_d2h(raw.data(), H_s.ptr, n * 2);
        double sq = 0.0;
        for (size_t i = 0; i < n; ++i) { float v = bf16_to_float_u16(raw[i]); sq += (double)v * v; }
        double norm = std::sqrt(sq);
        if (norm > cap && norm > 0.0) {
            float s = (float)(cap / norm);
            for (size_t i = 0; i < n; ++i) raw[i] = float_to_bf16_u16(bf16_to_float_u16(raw[i]) * s);
            b->copy_h2d(H_s.ptr, raw.data(), n * 2);
        }
    }
    static int argmax_logits(const float* lg, int V) {
        int best = 0; float bv = lg[0];
        for (int v = 1; v < V; ++v) if (lg[v] > bv) { bv = lg[v]; best = v; }
        return best;
    }

    static int sample_topk(const float* lg, int V, double temperature, int top_k, std::mt19937_64& rng) {
        if (temperature <= 1e-6 || top_k <= 1) return argmax_logits(lg, V);
        top_k = std::min(top_k, V);
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        // N8: deterministic lowest-index tie-break, matching the GPU Top-K kernel.
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b_) { return (lg[a] > lg[b_]) || (lg[a] == lg[b_] && a < b_); });
        std::vector<double> probs(top_k);
        double mx = lg[idx[0]] / temperature, sum = 0.0;
        for (int i = 0; i < top_k; ++i) {
            probs[i] = std::exp(lg[idx[i]] / temperature - mx);
            sum += probs[i];
        }
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        double acc = 0.0;
        for (int i = 0; i < top_k; ++i) { acc += probs[i]; if (u <= acc) return idx[i]; }
        return idx[top_k - 1];
    }

    // N7: only compute the first `cur_fill` causal positions and the final position's [V] logits.
    // For cur_fill == S this is equivalent to the legacy full-chunk call with last-row slicing.
    void* infer_last_logits_device(Backend* b, SXPLModel& m, const std::vector<int32_t>& cur_buf, int cur_fill) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        int sc = std::max(0, std::min(S - 1, cur_fill - 1));
        b->copy_h2d(d_ids_cur, cur_buf.data(), (size_t)S * 4);
        Tensor ids_t(d_ids_cur, DType::I32, {1, S}, false);
        Tensor lg_t(d_logits_out, DType::BF16, {1, 1, V}, false);
        Tensor oracle_t;
        if (dfr_oracle_fact_id >= 0 && d_oracle_ids) {
            std::vector<int32_t> oids(S, -1);
            oids[(size_t)sc] = dfr_oracle_fact_id;
            b->copy_h2d(d_oracle_ids, oids.data(), (size_t)S * 4);
            oracle_t = Tensor(d_oracle_ids, DType::I32, {1, S}, false);
        }
        Tensor cand_t;
        if (!dfr_cand_host.empty() && d_cand_ids) {
            int Kc = (int)std::min<size_t>(64, dfr_cand_host.size());
            b->copy_h2d(d_cand_ids, dfr_cand_host.data(), (size_t)Kc * 4);
            cand_t = Tensor(d_cand_ids, DType::I32, {1, Kc}, false);
        }
        m.infer_chunk(ids_t, H_s, pos_s, z_s, act_s, F_s, lg_t, *scratch_arena, false,
                      Tensor(), nullptr, nullptr, sc + 1, oracle_t, cand_t);
        return d_logits_out;
    }

    // N8/N9: GPU-side validity + repetition penalty + Top-K + temperature + softmax + sample.
    int gpu_sample_topk(Backend* b, SXPLModel& m, const std::vector<int32_t>& cur_buf, int cur_fill,
                        const std::vector<int32_t>& hist, float rep_pen, int rep_win,
                        double temperature, int top_k, std::mt19937_64& rng) {
        void* d_lg = infer_last_logits_device(b, m, cur_buf, cur_fill);
        int V = m.cfg.vocab;
        int hlen = (int)hist.size();
        if (hlen > (int)sample_hist_cap) hlen = (int)sample_hist_cap;
        if (hlen > 0) b->copy_h2d(d_sample_hist, hist.data(), (size_t)hlen * 4);
        float u01 = (float)std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        float temp = (float)std::max<double>(1e-6, temperature);
        sxpl_launch_topk_sample((const uint16_t*)d_lg, (float*)d_sample_f32, (const int32_t*)d_sample_hist,
                                hlen, rep_pen, rep_win, temp, top_k, u01, (int32_t*)d_sample_id,
                                V, hipStreamDefault);
        int32_t out_id = 0;
        b->copy_d2h(&out_id, d_sample_id, 4);
        return (int)out_id;
    }

    // HGM-X E2: block-parallel logits [S,V] from one full-chunk forward (no KV cache).
    std::vector<float> block_logits(Backend* b, SXPLModel& m, const std::vector<int32_t>& cur_buf) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        b->copy_h2d(d_ids_cur, cur_buf.data(), (size_t)S * 4);
        Tensor ids_t(d_ids_cur, DType::I32, {1, S}, false);
        Tensor lg_t(d_logits_out, DType::BF16, {1, S, V}, false);
        m.infer_chunk(ids_t, H_s, pos_s, z_s, act_s, F_s, lg_t, *scratch_arena, false,
                      Tensor(), nullptr, nullptr, 0); // active_len=0 => full block [1,S,V]
        auto all = bf16_ptr_to_host_float(b, d_logits_out, logits_out_elems);
        return all;
    }
    // HGM-X E3: self-speculation draft proposal from one block-parallel forward.
    // Returns top-1 draft tokens for positions [cur_fill-1 .. cur_fill-1+draft_len) and the
    // confidence of the first draft. Verification is performed by the exact AR path in generate().
    struct SpecDraft { std::vector<int32_t> tokens; float conf0; };
    SpecDraft speculate_draft(Backend* b, SXPLModel& m, const std::vector<int32_t>& cur_buf,
                              int cur_fill, int draft_len) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        auto lg = block_logits(b, m, cur_buf);
        SpecDraft d; d.conf0 = 0.0f;
        int start = std::max(0, cur_fill - 1);
        for (int i = 0; i < draft_len && start + i < S; ++i) {
            const float* row = lg.data() + (size_t)(start + i) * V;
            int best = 0; float bv = row[0]; double z = 0;
            for (int v = 1; v < V; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
            for (int v = 0; v < V; ++v) z += std::exp((double)row[v] - bv);
            if (i == 0) d.conf0 = (float)(std::exp((double)bv - bv) / z);
            d.tokens.push_back(best);
        }
        return d;
    }

    std::vector<float> partial_chunk_logits(Backend* b, SXPLModel& m, const std::vector<int32_t>& cur_buf, int cur_fill) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        int sc = std::max(0, std::min(S - 1, cur_fill - 1));
        void* d_lg = infer_last_logits_device(b, m, cur_buf, cur_fill);
        size_t elems = (size_t)V;
        std::vector<uint16_t> raw(elems);
        b->copy_d2h(raw.data(), d_lg, elems * 2);
        std::vector<float> out(elems);
        for (size_t i = 0; i < elems; ++i) out[i] = bf16_to_float_u16(raw[i]);
        return out;
    }

    void commit_chunk(Backend* b, SXPLModel& m, const std::vector<int32_t>& chunk_buf) {
        int S = m.cfg.chunk_size, V = m.cfg.vocab;
        b->copy_h2d(d_ids_cur, chunk_buf.data(), (size_t)S * 4);
        Tensor ids_t(d_ids_cur, DType::I32, {1, S}, false);
        Tensor lg_t(d_logits_out, DType::BF16, {1, S, V}, false);
        m.infer_chunk(ids_t, H_s, pos_s, z_s, act_s, F_s, lg_t, *scratch_arena, true);
        m.commit_event_carry(); // N5: carry across committed chunks
    }

    // Diagnostic-only: logits at the final prompt token (does not change generation).
    struct DiagStep {
        int step = 0, next_id = 0, cur_fill = 0;
        float entropy = 0.f, top1_p = 0.f, p_target = 0.f;
        float h_norm = 0.f, h_delta = 0.f;
    };
    // Diagnostic-only: exact same generation loop as generate(), but records per-step distribution/state.
    std::vector<DiagStep> generate_trace(Backend* b, SXPLModel& m, const std::vector<int32_t>& prompt_ids,
                                         int max_new, int stop_token_id = -1, int target_id = -1) {
        int S = m.cfg.chunk_size;
        std::vector<DiagStep> tr;
        reset_state(b, m);
        std::vector<int32_t> cur_buf(S, 1);
        int cur_fill = 0;
        size_t plen = prompt_ids.size();
        size_t n_commit = (plen >= 1) ? (((plen - 1) / (size_t)S) * (size_t)S) : 0;
        for (size_t off = 0; off < n_commit; off += S) {
            std::vector<int32_t> cb(prompt_ids.begin() + off, prompt_ids.begin() + off + S);
            commit_chunk(b, m, cb);
        }
        for (size_t i = n_commit; i < plen; ++i) cur_buf[cur_fill++] = prompt_ids[i];
        if (cur_fill == 0) cur_fill = 1;
        std::vector<float> prev_h;
        for (int step = 0; step < max_new; ++step) {
            auto lg = partial_chunk_logits(b, m, cur_buf, cur_fill);
            DiagStep d;
            d.step = step; d.cur_fill = cur_fill;
            double mx = -1e30;
            for (float v : lg) if ((double)v > mx) mx = v;
            double sum = 0.0;
            std::vector<double> pr(lg.size());
            for (size_t i = 0; i < lg.size(); ++i) { pr[i] = std::exp((double)lg[i] - mx); sum += pr[i]; }
            double ent = 0.0;
            for (double p : pr) { double q = p / sum; ent -= q * std::log(q); }
            d.entropy = (float)ent;
            d.top1_p = 0.f;
            for (float v : lg) if ((double)v > d.top1_p) d.top1_p = (float)v;
            d.top1_p = (float)(std::exp((double)d.top1_p - mx) / sum);
            d.p_target = target_id >= 0 && target_id < (int)pr.size() ? (float)(pr[target_id] / sum) : 0.f;
            std::vector<uint16_t> hs(H_s.numel());
            b->copy_d2h(hs.data(), H_s.ptr, hs.size() * 2);
            std::vector<float> hf(hs.size());
            double sq = 0.0;
            for (size_t i = 0; i < hs.size(); ++i) {
                uint32_t u = ((uint32_t)hs[i]) << 16; float f; std::memcpy(&f, &u, 4);
                hf[i] = f; sq += (double)f * f;
            }
            d.h_norm = (float)std::sqrt(sq);
            d.h_delta = 0.f;
            if (!prev_h.empty()) {
                double dd = 0.0;
                for (size_t i = 0; i < hf.size(); ++i) { double z = hf[i] - prev_h[i]; dd += z * z; }
                d.h_delta = (float)std::sqrt(dd);
            }
            prev_h = hf;
            d.next_id = argmax_logits(lg.data(), (int)lg.size());
            tr.push_back(d);
            if (cur_fill >= S) {
                commit_chunk(b, m, cur_buf);
                std::fill(cur_buf.begin(), cur_buf.end(), 1);
                cur_buf[0] = d.next_id;
                cur_fill = 1;
            } else {
                cur_buf[cur_fill] = d.next_id;
                cur_fill += 1;
            }
            if (stop_token_id >= 0 && d.next_id == stop_token_id) break;
        }
        b->synchronize();
        return tr;
    }

    std::vector<float> prompt_logits(Backend* b, SXPLModel& m, const std::vector<int32_t>& prompt_ids) {
        int S = m.cfg.chunk_size;
        reset_state(b, m);
        std::vector<int32_t> cur_buf(S, 1);
        size_t plen = prompt_ids.size();
        size_t n_commit = (plen >= 1) ? (((plen - 1) / (size_t)S) * (size_t)S) : 0;
        for (size_t off = 0; off < n_commit; off += S) {
            std::vector<int32_t> cb(prompt_ids.begin() + off, prompt_ids.begin() + off + S);
            commit_chunk(b, m, cb);
        }
        int fill = 0;
        for (size_t i = n_commit; i < plen; ++i) cur_buf[fill++] = prompt_ids[i];
        if (fill == 0) { cur_buf[0] = 2; fill = 1; }
        return partial_chunk_logits(b, m, cur_buf, fill);
    }

    std::vector<int32_t> generate(Backend* b, SXPLModel& m, const std::vector<int32_t>& prompt_ids,
                                  int max_new, double temperature, int top_k,
                                  double* out_prefill_ms = nullptr, double* out_decode_ms_per_tok = nullptr,
                                  std::mt19937_64* ext_rng = nullptr, int stop_token_id = -1) {
        int S = m.cfg.chunk_size;
        std::mt19937_64 local_rng(12345);
        std::mt19937_64& rng = ext_rng ? *ext_rng : local_rng;

        reset_state(b, m);
        std::vector<int32_t> cur_buf(S, 1);
        int cur_fill = 0;

        auto t0 = std::chrono::steady_clock::now();
        size_t plen = prompt_ids.size();
        if (plen == 0) cur_buf[0] = 2;
        size_t n_commit = (plen >= 1) ? (((plen - 1) / (size_t)S) * (size_t)S) : 0;
        for (size_t off = 0; off < n_commit; off += S) {
            std::vector<int32_t> cb(prompt_ids.begin() + off, prompt_ids.begin() + off + S);
            commit_chunk(b, m, cb);
            clamp_state_norm(b, H_s);
        }
        for (size_t i = n_commit; i < plen; ++i) cur_buf[(size_t)(i - n_commit)] = prompt_ids[i];
        cur_fill = (int)(plen - n_commit);
        if (cur_fill == 0) cur_fill = 1;
        auto t1 = std::chrono::steady_clock::now();
        if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> out_ids;
        out_ids.reserve((size_t)max_new);
        float rep_pen = rep_penalty_env();
        int rep_win = rep_window_env();
        bool full_ctx = rep_full_context();
        bool use_gpu = gpu_sample_enabled(b) && (d_sample_f32 != nullptr);
        static const bool hgmx_coord = []() {
            const char* e = std::getenv("SXPL_HGMX_COORD"); return e && std::atoi(e) != 0;
        }();
        static const float hgmx_thr = []() {
            const char* e = std::getenv("SXPL_HGMX_COORD_THR"); return e ? (float)std::atof(e) : 0.9f;
        }();
        int hgmx_spec_steps = 0, hgmx_ar_steps = 0;
        auto td0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_new; ++step) {
            if (hgmx_coord) {
                SpecDraft d = speculate_draft(b, m, cur_buf, cur_fill, 4);
                if (d.conf0 >= hgmx_thr) ++hgmx_spec_steps; else ++hgmx_ar_steps;
            }
            int next_id;
            if (use_gpu) {
                std::vector<int32_t> hist;
                if (rep_pen > 0.f) {
                    if (full_ctx) {
                        hist.reserve(prompt_ids.size() + out_ids.size());
                        hist.insert(hist.end(), prompt_ids.begin(), prompt_ids.end());
                        hist.insert(hist.end(), out_ids.begin(), out_ids.end());
                    } else {
                        hist = out_ids;
                    }
                }
                next_id = gpu_sample_topk(b, m, cur_buf, cur_fill, hist, rep_pen, rep_win,
                                          temperature, top_k, rng);
            } else {
                auto lg = partial_chunk_logits(b, m, cur_buf, cur_fill);
                if (rep_pen > 0.f) {
                    std::vector<int32_t> hist;
                    if (full_ctx) {
                        hist.reserve(prompt_ids.size() + out_ids.size());
                        hist.insert(hist.end(), prompt_ids.begin(), prompt_ids.end());
                    }
                    hist.insert(hist.end(), out_ids.begin(), out_ids.end());
                    apply_rep_penalty(lg, hist, (int)lg.size(), rep_pen, rep_win);
                }
                next_id = sample_topk(lg.data(), (int)lg.size(), temperature, top_k, rng);
            }
            out_ids.push_back(next_id);
            bool stop = (stop_token_id >= 0 && next_id == stop_token_id);
            if (cur_fill >= S) {
                commit_chunk(b, m, cur_buf);
                clamp_state_norm(b, H_s);
                std::fill(cur_buf.begin(), cur_buf.end(), 1);
                cur_buf[0] = next_id;
                cur_fill = 1;
            } else {
                cur_buf[cur_fill] = next_id;
                cur_fill += 1;
            }
            if (stop) break;
        }
        b->synchronize();
        auto t2 = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t2 - td0).count();
        if (hgmx_coord) {
            std::fprintf(stderr, "[HGMX-E4] draft_steps=%d ar_steps=%d thr=%.3f\n",
                         hgmx_spec_steps, hgmx_ar_steps, hgmx_thr);
        }
        if (out_decode_ms_per_tok) *out_decode_ms_per_tok = !out_ids.empty() ? (total_ms / out_ids.size()) : 0.0;
        return out_ids;
    }
};

inline size_t fixed_state_bytes_per_seq(const SXPLModel& m) {
    int N = m.cur_N;
    int A = m.cfg.active_nodes;
    return (size_t)(N * m.cfg.state_width) * 2 * 2 + (size_t)(N * 3) * 2 + (size_t)(N * m.cfg.fiber_dim) * 2 + (size_t)(A) * 4; // H + fast bank F + pos + z + act
}

inline LossWeights stage_lw_by_name(const std::string& name) {
    if (name == "warmup" || name == "warmup_lm") return stage_warmup();
    if (name == "struct" || name == "structure") return stage_struct();
    if (name == "joint") return stage_joint();
    if (name == "ability" || name == "ability_infer") return stage_ability();
    return stage_joint();
}

} // namespace sxpl

#include "language/tokenizer.hpp"
#include "language/unicode_cats.h"
#include <fstream>
#include <stdexcept>
#include <algorithm>

namespace sxpl {

static std::string cp_to_utf8_str(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

static std::vector<uint32_t> decode_utf8_cps(const std::string& s, std::vector<int>& byte_pos, std::vector<int>& byte_len) {
    std::vector<uint32_t> cps;
    size_t i = 0, n = s.size();
    byte_pos.clear(); byte_len.clear();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp = c;
        int len = 1;
        if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | (((unsigned char)s[i+1] & 0x3F) << 12) | (((unsigned char)s[i+2] & 0x3F) << 6) | ((unsigned char)s[i+3] & 0x3F);
            len = 4;
        } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | (((unsigned char)s[i+1] & 0x3F) << 6) | ((unsigned char)s[i+2] & 0x3F);
            len = 3;
        } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)s[i+1] & 0x3F);
            len = 2;
        }
        cps.push_back(cp);
        byte_pos.push_back((int)i);
        byte_len.push_back(len);
        i += (size_t)len;
    }
    return cps;
}

void Tokenizer::load(const std::string& bpe_file_path) {
    std::ifstream f(bpe_file_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open tokenizer bpe file: " + bpe_file_path);

    // GPT-2 standard bytes_to_unicode mapping
    std::vector<int> bs, cs;
    for (int b = 33; b <= 126; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 161; b <= 172; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 174; b <= 255; ++b) { bs.push_back(b); cs.push_back(b); }
    bool is_std[256] = {false};
    for (int i = 0; i < (int)bs.size(); ++i) is_std[bs[i]] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!is_std[b]) { bs.push_back(b); cs.push_back(256 + extra); ++extra; }
    }
    for (int i = 0; i < 256; ++i) {
        int b = bs[i];
        uint32_t c = (uint32_t)cs[i];
        byte_to_utf8_[b] = cp_to_utf8_str(c);
        if (c < 512) { cp_to_byte_[c] = (uint8_t)b; cp_is_byte_[c] = true; }
    }

    auto getline_clean = [&](std::string& out) -> bool {
        if (!std::getline(f, out)) return false;
        while (!out.empty() && (out.back() == '\r')) out.pop_back();
        return true;
    };

    std::string line;
    if (!getline_clean(line) || line != "SXPLBPE1") throw std::runtime_error("Invalid tokenizer magic in " + bpe_file_path);
    std::vector<std::string> specials;
    while (getline_clean(line)) {
        if (line == "END") break;
        size_t tab = line.find('\t');
        std::string k = tab == std::string::npos ? line : line.substr(0, tab);
        std::string v = tab == std::string::npos ? "" : line.substr(tab + 1);
        if (k == "vocab_size") {
            vocab_size_ = std::stoi(v);
            id_to_token_.assign(vocab_size_, "");
        } else if (k == "specials") {
            int ns = std::stoi(v);
            specials.assign(ns, "");
            for (int i = 0; i < ns; ++i) {
                getline_clean(line);
                size_t t2 = line.find('\t');
                int sid = std::stoi(line.substr(0, t2));
                std::string ss = line.substr(t2 + 1);
                if (sid >= (int)specials.size()) specials.resize(sid + 1);
                specials[sid] = ss;
                if (sid >= (int)id_to_token_.size()) id_to_token_.resize(sid + 1);
                id_to_token_[sid] = ss;
                token_to_id_[ss] = sid;
            }
        } else if (k == "vocab") {
            int nv = std::stoi(v);
            token_to_id_.reserve(nv * 2);
            for (int i = 0; i < nv; ++i) {
                getline_clean(line);
                size_t t2 = line.find('\t');
                int tid = std::stoi(line.substr(0, t2));
                std::string ts = line.substr(t2 + 1);
                if (tid >= (int)id_to_token_.size()) id_to_token_.resize(tid + 1);
                id_to_token_[tid] = ts;
                token_to_id_[ts] = tid;
            }
        } else if (k == "merges") {
            int nm = std::stoi(v);
            merge_rank_.reserve(nm * 2);
            for (int i = 0; i < nm; ++i) {
                getline_clean(line);
                size_t t2 = line.find('\t');
                std::string a = line.substr(0, t2);
                std::string b = line.substr(t2 + 1);
                merge_rank_[a + std::string("\x1e", 1) + b] = i;
            }
        }
    }
    special_tokens_.clear(); special_ids_sorted_.clear();
    std::vector<int> order;
    for (int i = 0; i < (int)specials.size(); ++i) {
        if (!specials[i].empty()) { order.push_back(i); special_tokens_.push_back(specials[i]); special_ids_sorted_.push_back(i); }
    }
    std::sort(order.begin(), order.end(), [this](int a, int b) { return special_tokens_[a].size() > special_tokens_[b].size(); });
    std::vector<std::string> st; std::vector<int32_t> si;
    for (int idx : order) { st.push_back(special_tokens_[idx]); si.push_back(special_ids_sorted_[idx]); }
    special_tokens_ = st; special_ids_sorted_ = si;
    if (vocab_size_ <= 0) vocab_size_ = (int)id_to_token_.size();
}

std::vector<int32_t> Tokenizer::bpe_word(const std::string& raw) const {
    std::vector<std::string> syms;
    syms.reserve(raw.size());
    for (unsigned char c : raw) syms.push_back(byte_to_utf8_[c]);
    if (syms.empty()) return {};
    while (syms.size() > 1) {
        int best_rank = -1;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_rank_.find(syms[i] + "\x1e" + syms[i + 1]);
            if (it != merge_rank_.end()) {
                int r = it->second;
                if (best_rank < 0 || r < best_rank) best_rank = r;
            }
        }
        if (best_rank < 0) break;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size()) {
                auto it = merge_rank_.find(syms[i] + "\x1e" + syms[i + 1]);
                if (it != merge_rank_.end() && it->second == best_rank) {
                    next.push_back(syms[i] + syms[i + 1]);
                    i += 2;
                    continue;
                }
            }
            next.push_back(syms[i]);
            ++i;
        }
        syms.swap(next);
    }
    std::vector<int32_t> out;
    out.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        out.push_back(it != token_to_id_.end() ? it->second : 0);
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_segment(const std::string& seg) const {
    std::vector<int32_t> out;
    if (seg.empty()) return out;
    std::vector<int> bpos, blen;
    auto cps = decode_utf8_cps(seg, bpos, blen);
    int n = (int)cps.size();
    auto cat_at = [&](int i) -> uint8_t { return unicode_cat(cps[i]); };
    int i = 0;
    while (i < n) {
        int start = i;
        if (cps[i] == '\'') {
            if (i + 1 < n) {
                uint32_t c1 = cps[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { i += 2; }
                else if ((c1 == 'r' && i + 2 < n && cps[i+2] == 'e') ||
                         (c1 == 'v' && i + 2 < n && cps[i+2] == 'e') ||
                         (c1 == 'l' && i + 2 < n && cps[i+2] == 'l')) { i += 3; }
            }
            if (i > start) {
                std::string w = seg.substr((size_t)bpos[start], (size_t)(bpos[i-1] + blen[i-1] - bpos[start]));
                auto ids = bpe_word(w);
                out.insert(out.end(), ids.begin(), ids.end());
                continue;
            }
        }
        uint8_t ci = cat_at(i);
        if (cps[i] == 32 && i + 1 < n && cat_at(i + 1) != 1) {
            uint8_t cn = cat_at(i + 1);
            i += 2;
            while (i < n && cat_at(i) == cn) ++i;
        } else if (ci == 2) {
            ++i; while (i < n && cat_at(i) == 2) ++i;
        } else if (ci == 3) {
            ++i; while (i < n && cat_at(i) == 3) ++i;
        } else if (ci == 0) {
            ++i; while (i < n && cat_at(i) == 0) ++i;
        } else {
            int j = i;
            while (j < n && cat_at(j) == 1) ++j;
            if (j == n) i = j;
            else i = (j - i >= 2) ? (j - 1) : (i + 1);
        }
        std::string w = seg.substr((size_t)bpos[start], (size_t)(bpos[i-1] + blen[i-1] - bpos[start]));
        auto ids = bpe_word(w);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    size_t pos = 0, n = text.size();
    while (pos < n) {
        size_t best_p = std::string::npos;
        int best_si = -1;
        for (size_t k = 0; k < special_tokens_.size(); ++k) {
            size_t p = text.find(special_tokens_[k], pos);
            if (p != std::string::npos && (best_p == std::string::npos || p < best_p)) {
                best_p = p; best_si = (int)k;
            }
        }
        if (best_si < 0) {
            auto ids = encode_segment(text.substr(pos));
            out.insert(out.end(), ids.begin(), ids.end());
            break;
        }
        if (best_p > pos) {
            auto ids = encode_segment(text.substr(pos, best_p - pos));
            out.insert(out.end(), ids.begin(), ids.end());
        }
        out.push_back(special_ids_sorted_[best_si]);
        pos = best_p + special_tokens_[best_si].size();
    }
    return out;
}

std::vector<uint16_t> Tokenizer::encode_u16(const std::string& text) const {
    auto ids = encode(text);
    std::vector<uint16_t> o(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) o[i] = (uint16_t)ids[i];
    return o;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int)id_to_token_.size()) continue;
        if (id < 16) {
            if (!skip_special) out += id_to_token_[id];
            continue;
        }
        const std::string& tok = id_to_token_[id];
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            if (c < 0x80) { out.push_back((char)c); ++i; }
            else if (i + 1 < tok.size()) {
                uint32_t cp = ((c & 0x1F) << 6) | ((unsigned char)tok[i+1] & 0x3F);
                if (cp < 512 && cp_is_byte_[cp]) { out.push_back((char)cp_to_byte_[cp]); i += 2; }
                else { out.push_back((char)c); ++i; }
            } else { out.push_back((char)c); ++i; }
        }
    }
    return out;
}

std::string Tokenizer::decode_u16(const std::vector<uint16_t>& ids, bool skip_special) const {
    std::vector<int32_t> v(ids.begin(), ids.end());
    return decode(v, skip_special);
}

} // namespace sxpl

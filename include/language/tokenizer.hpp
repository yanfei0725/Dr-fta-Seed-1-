#pragma once
// Native C++20 ByteLevel BPE tokenizer (zero third-party deps).
// Matches HuggingFace tokenizers ByteLevel(add_prefix_space=false) + BPE(merges) + ByteLevel decoder.
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

namespace sxpl {

class Tokenizer {
public:
    void load(const std::string& bpe_file_path);

    // Encode UTF-8 text -> token IDs (int32_t or uint16_t). Special tokens found literally in text are emitted as their IDs.
    std::vector<int32_t> encode(const std::string& text) const;
    std::vector<uint16_t> encode_u16(const std::string& text) const;

    // Decode token IDs -> UTF-8 text. If skip_special is true, special tokens (0..15) are skipped.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode_u16(const std::vector<uint16_t>& ids, bool skip_special = true) const;

    // N10/N11: strict unknown-token policy and startup layout self-check.
    void set_strict(bool v) { strict_ = v; }
    bool strict() const { return strict_; }
    uint64_t unknown_count() const { return unknown_count_; }
    const std::vector<std::string>& unknown_samples() const { return unknown_samples_; }
    void validate_layout() const;

    int vocab_size() const { return vocab_size_; }
    int32_t unk_id() const { return 0; }
    int32_t pad_id() const { return 1; }
    int32_t mask_id() const { return 4; }
    int32_t eos_id() const { return 3; }
    int32_t bos_id() const { return 2; }

private:
    int vocab_size_ = 0;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::string> special_tokens_;      // id -> string (sorted for matching: longest first)
    std::vector<int32_t> special_ids_sorted_;      // parallel to special_tokens_
    std::string byte_to_utf8_[256];
    uint8_t cp_to_byte_[512];
    bool cp_is_byte_[512] = {false};

    bool strict_ = false;
    mutable uint64_t unknown_count_ = 0;
    mutable std::vector<std::string> unknown_samples_;

    std::vector<int32_t> encode_segment(const std::string& seg) const;
    std::vector<int32_t> bpe_word(const std::string& raw_bytes_word) const;
};

} // namespace sxpl

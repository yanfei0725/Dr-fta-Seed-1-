#include "language/tokenizer.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdint>

using namespace sxpl;

// Usage:
//   sxpl_tok enc <bpe_file> <text_file> <out_u16_file>   (encodes whole UTF-8 file into little-endian uint16 IDs)
//   sxpl_tok verify <bpe_file> <in_txt_lines> <out_ids_lines>  (one text per line -> space-separated IDs per line)
//   sxpl_tok dec <bpe_file> <in_u16_file> <out_txt_file>
int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: sxpl_tok <enc|verify|dec> <bpe_file> <in> <out>\n");
        return 1;
    }
    std::string mode = argv[1], bpe = argv[2], in_p = argv[3], out_p = argv[4];
    Tokenizer tok;
    tok.load(bpe);
    if (mode == "enc") {
        std::ifstream fi(in_p, std::ios::binary);
        if (!fi) { std::fprintf(stderr, "cannot open %s\n", in_p.c_str()); return 2; }
        std::string txt((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
        auto ids = tok.encode_u16(txt);
        std::ofstream fo(out_p, std::ios::binary | std::ios::trunc);
        fo.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize)(ids.size() * 2));
        std::printf("encoded chars=%zu tokens=%zu\n", txt.size(), ids.size());
        return 0;
    } else if (mode == "verify") {
        std::ifstream fi(in_p, std::ios::binary);
        std::ofstream fo(out_p, std::ios::trunc);
        if (!fi || !fo) return 3;
        std::string line;
        size_t n = 0, total_tok = 0;
        while (std::getline(fi, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto ids = tok.encode(line);
            total_tok += ids.size();
            for (size_t i = 0; i < ids.size(); ++i) { if (i) fo << ' '; fo << ids[i]; }
            fo << '\n';
            ++n;
        }
        std::printf("verified lines=%zu total_tokens=%zu\n", n, total_tok);
        return 0;
    } else if (mode == "dec") {
        std::ifstream fi(in_p, std::ios::binary);
        if (!fi) return 4;
        std::vector<uint16_t> buf;
        uint16_t v;
        while (fi.read(reinterpret_cast<char*>(&v), 2)) buf.push_back(v);
        std::string txt = tok.decode_u16(buf, true);
        std::ofstream fo(out_p, std::ios::binary | std::ios::trunc);
        fo.write(txt.data(), (std::streamsize)txt.size());
        return 0;
    }
    return 5;
}

// N10-N12 tokenizer reliability & BPE priority-queue test.
#include "language/tokenizer.hpp"
#include <cstdio>
#include <chrono>
#include <fstream>
#include <stdexcept>

using namespace sxpl;
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string bpe = argc > 1 ? argv[1] : "K:/SXPL4D/tokenizer/sxpl_bpe.txt";
        Tokenizer tok; tok.load(bpe); // N11 validate_layout runs automatically
        printf("[n11] PASS layout: vocab=%d merges_ok\n", tok.vocab_size());
        std::vector<std::string> probes = {
            "小明住在北京。\n问：小明住在哪里？", "Hello world 42!", "中文English混合：测试123。",
            "!@#$%^&*()_+-=[]{}|;:',.<>/?~`", "😀🎉🚀", "\t\n\r  ", "<u><a><ans><end>"
        };
        for (auto& s : probes) {
            auto ids = tok.encode(s);
            auto dec = tok.decode(ids, false);
            if (dec != s) throw std::runtime_error("roundtrip mismatch: " + s);
        }
        printf("[n11] PASS roundtrip on %zu probes, unknown_count=%llu\n", probes.size(), (unsigned long long)tok.unknown_count());
        // N10 strict mode: build a copy of the vocab file with one token removed from vocab section.
        {
            std::ifstream f(bpe, std::ios::binary);
            std::vector<std::string> lines; std::string l;
            while (std::getline(f, l)) { if (!l.empty() && l.back() == '\r') l.pop_back(); lines.push_back(l); }
            int voc_start = -1, voc_n = 0;
            for (size_t i = 0; i < lines.size(); ++i) {
                if (lines[i].rfind("vocab\t", 0) == 0) { voc_start = (int)i + 1; voc_n = std::stoi(lines[i].substr(6)); break; }
            }
            if (voc_start < 0) throw std::runtime_error("no vocab section");
            std::string drop = lines[(size_t)voc_start + voc_n / 2];
            std::string tb = drop.substr(drop.find('\t') + 1);
            std::ofstream o("K:/SXPL4D/scratch_lt/n10_bpe_broken.txt", std::ios::binary | std::ios::trunc);
            for (size_t i = 0; i < lines.size(); ++i) {
                if ((int)i >= voc_start && (int)i < voc_start + voc_n && lines[i] == drop) continue;
                o << lines[i] << "\n";
            }
            o.close();
            Tokenizer bad;
            bool caught = false;
            try { bad.load("K:/SXPL4D/scratch_lt/n10_bpe_broken.txt"); }
            catch (const std::exception& e) { caught = true; printf("[n10] PASS corrupt vocab rejected at load: %s\n", e.what()); }
            if (!caught) throw std::runtime_error("corrupt vocab not rejected");
            (void)tb;
        }
        // N12 throughput on repetitive multilingual text
        std::string big;
        for (int i = 0; i < 200; ++i) big += "小明住在北京。小红住在上海。Hello world 12345!\n";
        auto t0 = std::chrono::steady_clock::now();
        int64_t total_tok = 0;
        for (int r = 0; r < 10; ++r) total_tok += (int64_t)tok.encode(big).size();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[n12] BPE throughput: %.1f MB/s (%lld tokens in %.1f ms), unknown=%llu\n",
               (10.0 * big.size() / 1048576.0) / (ms / 1000.0), (long long)total_tok, ms,
               (unsigned long long)tok.unknown_count());
        printf("[n10-n12] ALL PASS\n");
        return 0;
    } catch (const std::exception& e) { fprintf(stderr, "[n10-n12] ERROR: %s\n", e.what()); return 1; }
}

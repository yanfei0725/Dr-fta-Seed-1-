// N1 SXW v2 integrity test: strict coverage, checksum, partial-load rejection, v1 backward compatibility.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdio>
#include <fstream>
#include <vector>

using namespace sxpl;
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string src = argc > 1 ? argv[1] : "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw";
        std::string tmp = "K:/SXPL4D/scratch_lt/n1_sxw_v2.sxw", part = "K:/SXPL4D/scratch_lt/n1_sxw_partial.sxw";
        HipBackend hb; Backend* b = &hb;
        ModelConfig cfg; SXPLModel sx; sx.init(b, cfg, 20261214, true);
        sx.configure_arenas(256ULL << 20, 128ULL << 20, 1ULL << 30, 256ULL << 20);
        printf("[n1] load v1 baseline: %s\n", src.c_str());
        load_sxw(src, b, sx.pool);
        size_t np = sx.pool.params().size();
        printf("[n1] PASS v1 strict coverage: params=%zu\n", np);
        save_sxw(tmp, b, sx.pool, cfg, 12345);
        printf("[n1] saved v2: %s\n", tmp.c_str());
        sx.pool.zero_grads(b);
        load_sxw(tmp, b, sx.pool);
        printf("[n1] PASS v2 checksum+coverage\n");
        // Build a truncated v1-like file: drop last tensor descriptor and its payload bytes.
        {
            std::ifstream f(tmp, std::ios::binary);
            std::vector<char> all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            uint64_t hlen = 0; std::memcpy(&hlen, all.data() + 8, 8);
            std::string hdr(all.data() + 16, (size_t)hlen);
            // Find the LAST REQUIRED parameter descriptor (CARM/UGD/LM-adapt extensions are
            // intentionally optional for legacy checkpoint compatibility, so truncating one of
            // them must NOT be treated as a partial-load failure).
            auto is_optional = [](const std::string& nm) {
                return nm == "w_lm_adapt_a" || nm == "w_lm_adapt_b" ||
                       nm.rfind("w_carm_", 0) == 0 || nm.rfind("b_carm_", 0) == 0 ||
                       nm.rfind("w_ugd_", 0) == 0 || nm.rfind("b_ugd_", 0) == 0 ||
                       nm.rfind("rat_ugd_", 0) == 0 || nm == "ugd_tau" ||
                       nm.rfind("w_align_", 0) == 0 || nm.rfind("w_dfr_", 0) == 0 ||
                       nm.rfind("rat_dfr_", 0) == 0;
            };
            size_t last = std::string::npos;
            std::string lname;
            {
                size_t cur = 0;
                while (true) {
                    size_t np = hdr.find("\"name\":\"", cur);
                    if (np == std::string::npos) break;
                    size_t ns = np + 8, ne = hdr.find('"', ns);
                    if (ne == std::string::npos) break;
                    std::string nm = hdr.substr(ns, ne - ns);
                    if (!is_optional(nm)) { last = np; lname = nm; }
                    cur = ne + 1;
                }
            }
            if (last == std::string::npos) throw std::runtime_error("no required param in checkpoint");
            size_t se = hdr.find("]}", last);
            std::string trunc_hdr = hdr.substr(0, last) + "]}";
            size_t aligned = (16 + trunc_hdr.size() + 63) & ~size_t(63);
            uint64_t last_numel = 0;
            auto* p = sx.pool.find(lname);
            last_numel = (uint64_t)p->numel;
            std::ofstream o(part, std::ios::binary | std::ios::trunc);
            char magic[8] = {'S','X','P','L','4','D','1','\0'};
            o.write(magic, 8);
            uint64_t hl = trunc_hdr.size(); o.write((const char*)&hl, 8); o.write(trunc_hdr.data(), hl);
            size_t p0 = 16 + hl, al = (p0 + 63) & ~size_t(63);
            std::vector<char> zeros(al - p0, 0); o.write(zeros.data(), zeros.size());
            size_t payload_len = all.size() - 8 - ((16 + hlen + 63) & ~size_t(63));
            o.write(all.data() + ((16 + hlen + 63) & ~size_t(63)), payload_len - (size_t)last_numel * 4);
        }
        bool rejected = false;
        try { load_sxw(part, b, sx.pool); } catch (const std::exception& e) {
            rejected = true; printf("[n1] PASS partial rejected: %s\n", e.what());
        }
        if (!rejected) throw std::runtime_error("FAIL: partial checkpoint was accepted");
        printf("[n1] ALL PASS\n");
        return 0;
    } catch (const std::exception& e) { fprintf(stderr, "[n1] ERROR: %s\n", e.what()); return 1; }
}

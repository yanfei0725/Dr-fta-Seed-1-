// N5 model-level A/B: chunk-boundary LM CE with Event Encoder Carry OFF vs ON.
// Run twice with SXPL_EVENT_CARRY=0 / SXPL_EVENT_CARRY=1 and compare boundary (t=0..3) vs interior CE.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdio>
#include <cmath>
#include <random>

using namespace sxpl;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string ckpt = argc > 1 ? argv[1] : "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw";
        const int B = 2, C = 16;
        HipBackend hb; Backend* b = &hb;
        ModelConfig cfg; SXPLModel sx; sx.init(b, cfg, 20261214, true);
        sx.configure_arenas(256ULL << 20, 128ULL << 20, 1ULL << 30, 256ULL << 20);
        load_sxw(ckpt, b, sx.pool);
        int S = cfg.chunk_size, V = cfg.vocab;
        sx.init_event_carry(B);

        std::mt19937_64 rng(987654321);
        std::vector<int32_t> toks((size_t)C * B * S), tgts((size_t)C * B * S);
        for (size_t i = 0; i < toks.size(); ++i) {
            toks[i] = 16 + (int32_t)(rng() % 3000);
            tgts[i] = 16 + (int32_t)(rng() % 3000);
        }
        void* d_tok = b->malloc_raw(toks.size() * 4);
        void* d_tgt = b->malloc_raw(tgts.size() * 4);
        void* d_lg = b->malloc_raw((size_t)C * B * S * V * 2);
        b->copy_h2d(d_tok, toks.data(), toks.size() * 4);
        b->copy_h2d(d_tgt, tgts.data(), tgts.size() * 4);
        StepInputs in{};
        in.tokens_i32 = Tensor(d_tok, DType::I32, {C, B, S}, false);
        in.targets_lm_i32 = Tensor(d_tgt, DType::I32, {C, B, S}, false);
        in.targets_ast_i32 = Tensor(); in.targets_rec_i32 = Tensor();
        in.B = B; in.n_chunks = C;
        Tensor lg_t(d_lg, DType::BF16, {C, B, S, V}, false);
        sx.forward_logits_only(in, lg_t, nullptr);
        std::vector<uint16_t> lg_h((size_t)C * B * S * V);
        b->copy_d2h(lg_h.data(), d_lg, lg_h.size() * 2);

        double bnd_sum = 0, int_sum = 0, all_sum = 0;
        int bnd_cnt = 0, int_cnt = 0;
        for (int c = 0; c < C; ++c)
            for (int bb = 0; bb < B; ++bb)
                for (int t = 0; t < S; ++t) {
                    size_t pos = ((size_t)c * B + bb) * S + t;
                    int y = tgts[pos];
                    const uint16_t* row = lg_h.data() + pos * V;
                    float mx = bf16_to_float_u16(row[0]);
                    for (int v = 1; v < V; ++v) { float z = bf16_to_float_u16(row[v]); if (z > mx) mx = z; }
                    double se = 0.0;
                    for (int v = 0; v < V; ++v) se += std::exp((double)bf16_to_float_u16(row[v]) - mx);
                    float lv = bf16_to_float_u16(row[y]);
                    double ce = -((double)lv - mx) + std::log(se);
                    all_sum += ce;
                    if (t < 4) { bnd_sum += ce; ++bnd_cnt; }
                    else { int_sum += ce; ++int_cnt; }
                }
        const char* carry = std::getenv("SXPL_EVENT_CARRY");
        printf("[n5-ab] carry=%s ckpt=%s C=%d B=%d S=%d\n", carry ? carry : "0", ckpt.c_str(), C, B, S);
        printf("[n5-ab] CE_all=%.6f CE_boundary(t<4)=%.6f CE_interior(t>=4)=%.6f gap=%.6f\n",
               all_sum / (bnd_cnt + int_cnt), bnd_sum / bnd_cnt, int_sum / int_cnt,
               bnd_sum / bnd_cnt - int_sum / int_cnt);
        b->free_raw(d_tok); b->free_raw(d_tgt); b->free_raw(d_lg);
        sx.release();
        return 0;
    } catch (const std::exception& e) { fprintf(stderr, "[n5-ab] ERROR: %s\n", e.what()); return 1; }
}

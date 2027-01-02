// R7-0 targeted boundary & padding-intervention test.
// Verifies: (1) full forward == incremental decode at the last valid position for
// lengths 1,31,32,33,127,511,512,513; (2) padding-token intervention leaves real-token
// logits bitwise unchanged; (3) Train/Eval/Infer last-position top1/CE agreement.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <random>
#include <vector>

using namespace sxpl;

static uint64_t whash(Backend* b, TensorPool& pool) {
    uint64_t h = 1469598103934665603ull;
    for (auto* p : pool.params()) {
        auto v = b->to_host_vec<float>(Tensor(p->w_f32, DType::F32, {p->numel}));
        for (float x : v) { uint32_t u; std::memcpy(&u, &x, 4); h ^= u; h *= 1099511628211ull; }
    }
    return h;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string ckpt = argc > 1 ? argv[1] : "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw";
        int dev = 0; { int nd = 0; hipGetDeviceCount(&nd); size_t best = 0;
            const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
            if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
            else {
                for (int d = 0; d < nd; ++d) { hipDeviceProp_t p{}; hipGetDeviceProperties(&p, d);
                    if (!p.integrated && p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = d; } }
            }
            hipSetDevice(dev); }
        std::unique_ptr<Backend> b(BackendFactory::create(DeviceType::HIP));
        ModelConfig cfg; SXPLModel sx; sx.init(b.get(), cfg, 20261214, true);
        sx.configure_arenas(768ULL << 20, 256ULL << 20, 3ULL << 30, 768ULL << 20);
        load_sxw(ckpt, b.get(), sx.pool);
        sx.pool.refresh_bf16_shadows(b.get());
        NativeGenerator gen; gen.init(b.get(), sx);
        uint64_t wh0 = whash(b.get(), sx.pool);
        const int S = cfg.chunk_size, V = cfg.vocab;
        const int lens[] = {1, 31, 32, 33, 127, 511, 512, 513};
        std::mt19937_64 rng(20261214);
        int fail = 0;

        for (int L : lens) {
            int C = (L + S - 1) / S;
            std::vector<int32_t> seq(L);
            for (int i = 0; i < L; ++i) seq[i] = 100 + (int32_t)(rng() % 8000);
            int last_c = (L - 1) / S, last_t = (L - 1) % S;
            int n_commit = (L - 1) / S;

            // Full forward (active_len=0) on padded chunks; pad id given by pad_id.
            auto full_forward = [&](int pad_id) {
                std::vector<int32_t> toks((size_t)C * S, pad_id), tgts((size_t)C * S, pad_id);
                for (int i = 0; i < L; ++i) toks[(size_t)(i / S) * S + (i % S)] = seq[i];
                void* d_tok = b->malloc_raw(toks.size() * 4);
                void* d_tgt = b->malloc_raw(tgts.size() * 4);
                void* d_lg = b->malloc_raw((size_t)C * S * V * 2);
                b->copy_h2d(d_tok, toks.data(), toks.size() * 4);
                b->copy_h2d(d_tgt, tgts.data(), tgts.size() * 4);
                StepInputs in{};
                in.tokens_i32 = Tensor(d_tok, DType::I32, {C, 1, S}, false);
                in.targets_lm_i32 = Tensor(d_tgt, DType::I32, {C, 1, S}, false);
                in.B = 1; in.n_chunks = C;
                Tensor lg_t(d_lg, DType::BF16, {C, 1, S, V}, false);
                sx.forward_logits_only(in, lg_t, nullptr);
                std::vector<uint16_t> raw(V);
                size_t off = ((size_t)last_c * S + last_t) * V;
                b->copy_d2h(raw.data(), (const char*)d_lg + off * 2, V * 2);
                b->free_raw(d_tok); b->free_raw(d_tgt); b->free_raw(d_lg);
                std::vector<float> lg(V);
                for (int v = 0; v < V; ++v) lg[v] = bf16_to_float_u16(raw[v]);
                return lg;
            };
            // Incremental decode (active_len>0) matching NativeGenerator::generate().
            auto incr_decode = [&](int pad_id) {
                gen.reset_state(b.get(), sx);
                int off = 0;
                for (int c = 0; c < n_commit; ++c) {
                    std::vector<int32_t> cb(S, pad_id);
                    for (int t = 0; t < S; ++t) cb[t] = seq[off + t];
                    off += S;
                    gen.commit_chunk(b.get(), sx, cb);
                }
                std::vector<int32_t> cb(S, pad_id);
                int cur_fill = 0;
                for (int t = 0; off + t < L; ++t) { cb[t] = seq[off + t]; cur_fill = t + 1; }
                return gen.partial_chunk_logits(b.get(), sx, cb, cur_fill);
            };
            auto diff = [](const std::vector<float>& a, const std::vector<float>& c) {
                double l2 = 0, mx = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    double d = (double)a[i] - c[i]; l2 += d * d; mx = std::max(mx, std::fabs(d));
                }
                return std::pair<double,double>(std::sqrt(l2), mx);
            };
            // Eval path: single valid target at the last position (eval_loss uses infer_chunk active_len=0).
            auto eval_top1 = [&](int target_id) {
                std::vector<int32_t> toks((size_t)C * S, 1), tgts((size_t)C * S, -1);
                for (int i = 0; i < L; ++i) toks[(size_t)(i / S) * S + (i % S)] = seq[i];
                tgts[(size_t)last_c * S + last_t] = target_id;
                void* d_tok = b->malloc_raw(toks.size() * 4);
                void* d_tgt = b->malloc_raw(tgts.size() * 4);
                b->copy_h2d(d_tok, toks.data(), toks.size() * 4);
                b->copy_h2d(d_tgt, tgts.data(), tgts.size() * 4);
                StepInputs in{};
                in.tokens_i32 = Tensor(d_tok, DType::I32, {C, 1, S}, false);
                in.targets_lm_i32 = Tensor(d_tgt, DType::I32, {C, 1, S}, false);
                in.B = 1; in.n_chunks = C;
                LossWeights lw; lw.lm = 1; lw.stable = 0; lw.route = 0; lw.cfd = 0; lw.sens = 0;
                StepOutput so = sx.eval_loss(in, lw);
                double acc = so.top1_acc;
                b->free_raw(d_tok); b->free_raw(d_tgt);
                return acc;
            };
            auto argmax = [](const std::vector<float>& v) {
                int best = 0; for (int i = 1; i < (int)v.size(); ++i) if (v[i] > v[best]) best = i; return best;
            };
            auto ff = full_forward(1);
            auto id = incr_decode(1);
            int t_infer = argmax(id), t_full = argmax(ff);
            double t_eval = eval_top1(t_full);
            bool t_ok = (t_infer == t_full) && (t_eval >= 0.999);
            auto d1 = diff(ff, id);
            auto id4 = incr_decode(4);
            auto d2 = diff(id, id4);
            auto idr = [&]() {
                gen.reset_state(b.get(), sx);
                int off = 0;
                for (int c = 0; c < n_commit; ++c) {
                    std::vector<int32_t> cb(S);
                    for (int t = 0; t < S; ++t) cb[t] = (off + t < L) ? seq[off + t] : (100 + (int32_t)(rng() % 8000));
                    off += S; gen.commit_chunk(b.get(), sx, cb);
                }
                std::vector<int32_t> cb(S);
                int cur_fill = 0;
                for (int t = 0; t < S; ++t) {
                    cb[t] = (off + t < L) ? seq[off + t] : (100 + (int32_t)(rng() % 8000));
                    if (off + t < L) cur_fill = t + 1;
                }
                return gen.partial_chunk_logits(b.get(), sx, cb, cur_fill);
            }();
            auto d3 = diff(id, idr);
            bool ok = (d1.second <= 0.05f) && (d2.second == 0.0) && (d3.second == 0.0) && t_ok;
            if (!ok) fail++;
            printf("[r7-0] L=%-4d C=%d last=(c%d,t%d) full-vs-incr L2=%.5f max=%.5f | pad1-vs-pad4 max=%.5f | pad-vs-rand max=%.5f | eval/infer top1=%.3f/%d (full=%d) | %s\n",
                   L, C, last_c, last_t, d1.first, d1.second, d2.second, d3.second, t_eval, t_infer, t_full, ok ? "PASS" : "FAIL");
        }
        uint64_t wh1 = whash(b.get(), sx.pool);
        if (wh1 != wh0) throw std::runtime_error("READONLY VIOLATION");
        printf("[r7-0] READONLY_OK whash=%llu fail=%d %s\n", (unsigned long long)wh1, fail, fail ? "FAILED" : "ALL PASS");
        gen.release(b.get()); sx.release();
        return fail ? 1 : 0;
    } catch (const std::exception& ex) { std::fprintf(stderr, "[r7-0] ERROR: %s\n", ex.what()); return 1; }
}

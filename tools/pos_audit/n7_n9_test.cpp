// N7/N8/N9 verification: incremental chunk equivalence, GPU Top-K sampling parity, repetition-penalty scope.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdio>
#include <cmath>
#include <numeric>
#include <random>

using namespace sxpl;

static std::vector<float> bf16_dev_to_float(Backend* b, void* ptr, size_t n) {
    std::vector<uint16_t> raw(n);
    b->copy_d2h(raw.data(), ptr, n * 2);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float_u16(raw[i]);
    return out;
}

static std::vector<float> logits_full_last(Backend* b, SXPLModel& m, NativeGenerator& gen,
                                           const std::vector<int32_t>& buf) {
    int S = m.cfg.chunk_size, V = m.cfg.vocab;
    b->copy_h2d(gen.d_ids_cur, buf.data(), (size_t)S * 4);
    Tensor ids_t(gen.d_ids_cur, DType::I32, {1, S}, false);
    Tensor lg_t(gen.d_logits_out, DType::BF16, {1, S, V}, false);
    m.infer_chunk(ids_t, gen.H_s, gen.pos_s, gen.z_s, gen.act_s, gen.F_s, lg_t, *gen.scratch_arena, false);
    std::vector<uint16_t> raw((size_t)S * V);
    b->copy_d2h(raw.data(), gen.d_logits_out, raw.size() * 2);
    std::vector<float> out(V);
    for (int v = 0; v < V; ++v) out[v] = bf16_to_float_u16(raw[(size_t)(S - 1) * V + v]);
    return out;
}

static std::vector<float> logits_inc(Backend* b, SXPLModel& m, NativeGenerator& gen,
                                     const std::vector<int32_t>& buf, int T) {
    int S = m.cfg.chunk_size, V = m.cfg.vocab;
    b->copy_h2d(gen.d_ids_cur, buf.data(), (size_t)S * 4);
    Tensor ids_t(gen.d_ids_cur, DType::I32, {1, S}, false);
    Tensor lg_t(gen.d_logits_out, DType::BF16, {1, 1, V}, false);
    m.infer_chunk(ids_t, gen.H_s, gen.pos_s, gen.z_s, gen.act_s, gen.F_s, lg_t, *gen.scratch_arena, false,
                  Tensor(), nullptr, nullptr, T);
    return bf16_dev_to_float(b, gen.d_logits_out, (size_t)V);
}

static int host_topk_sample(const std::vector<float>& lg, float temperature, int top_k, float u01) {
    int V = (int)lg.size();
    std::vector<int> idx(V); std::iota(idx.begin(), idx.end(), 0);
    top_k = std::min(top_k, V);
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int c) { return (lg[a] > lg[c]) || (lg[a] == lg[c] && a < c); });
    double mx = lg[idx[0]] / temperature, sum = 0.0;
    std::vector<double> pr(top_k);
    for (int i = 0; i < top_k; ++i) { pr[i] = std::exp(lg[idx[i]] / temperature - mx); sum += pr[i]; }
    double u = (double)u01 * sum, acc = 0.0;
    for (int i = 0; i < top_k; ++i) { acc += pr[i]; if (u <= acc) return idx[i]; }
    return idx[top_k - 1];
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string ckpt = argc > 1 ? argv[1] : "K:/SXPL4D/runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw";
        HipBackend hb; Backend* b = &hb;
        ModelConfig cfg; SXPLModel sx; sx.init(b, cfg, 20261214, true);
        sx.configure_arenas(256ULL << 20, 128ULL << 20, 1ULL << 30, 256ULL << 20);
        load_sxw(ckpt, b, sx.pool);
        NativeGenerator gen; gen.init(b, sx);
        int S = cfg.chunk_size, V = cfg.vocab;
        std::vector<int32_t> buf(S, 1);
        std::mt19937_64 seq(4242);
        for (int i = 0; i < S; ++i) buf[i] = (int)(seq() % 2000) + 16;

        printf("[n7] checkpoint=%s S=%d V=%d\n", ckpt.c_str(), S, V);
        auto ref = logits_full_last(b, sx, gen, buf);
        int ref_top = NativeGenerator::argmax_logits(ref.data(), V);
        bool all_ok = true;
        auto got = gen.partial_chunk_logits(b, sx, buf, S);
        double sq = 0.0, sqr = 0.0; float mx = 0.f;
        for (int v = 0; v < V; ++v) {
            double d = (double)got[v] - ref[v]; sq += d * d; sqr += (double)ref[v] * ref[v];
            mx = std::max(mx, std::fabs(got[v]));
        }
        int gtop = NativeGenerator::argmax_logits(got.data(), V);
        double rel = std::sqrt(sq / std::max(1e-12, sqr));
        bool ok = (gtop == ref_top) && (rel < 0.02);
        all_ok &= ok;
        printf("[n7] full vs last-only logits: max_abs=%.6f relL2=%.8f top1=%s (ref=%d got=%d)\n",
               mx, rel, ok ? "OK" : "FAIL", ref_top, gtop);
        // Timing: full-chunk SLP+LM head (old path) vs last-position-only (N7)
        {
            const int iters = 30;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) (void)logits_full_last(b, sx, gen, buf);
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) (void)gen.partial_chunk_logits(b, sx, buf, S);
            auto t2 = std::chrono::steady_clock::now();
            double ms_full = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            double ms_inc = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
            printf("[n7] timing: full=%.3f ms last-only=%.3f ms speedup=%.2fx (S=%d)\n",
                   ms_full, ms_inc, ms_full / std::max(1e-6, ms_inc), S);
        }

        // N8: GPU Top-K parity vs host over random + real logits
        std::vector<float> synth_lg(V);
        std::mt19937_64 grng(777);
        for (int v = 0; v < V; ++v) synth_lg[v] = (float)(std::uniform_real_distribution<double>(-3.0, 3.0)(grng));
        std::vector<uint16_t> synth_bf(V);
        for (int v = 0; v < V; ++v) synth_bf[v] = NativeGenerator::float_to_bf16_u16(synth_lg[v]);
        void* d_synth = b->malloc_raw((size_t)V * 2);
        void* d_scratch = b->malloc_raw((size_t)V * 4);
        void* d_hist = b->malloc_raw(1024 * 4);
        void* d_out = b->malloc_raw(4);
        void* d_dbg_id = b->malloc_raw(8 * 4);
        void* d_dbg_val = b->malloc_raw(8 * 4);
        b->copy_h2d(d_synth, synth_bf.data(), (size_t)V * 2);
        std::vector<float> host_lg(V);
        for (int v = 0; v < V; ++v) host_lg[v] = bf16_to_float_u16(synth_bf[v]);
        for (float temp : {0.8f, 1.0f}) {
            for (int k : {1, 40, 200}) {
                float u01 = 0.371f;
                int want = host_topk_sample(host_lg, temp, k, u01);
                sxpl_launch_topk_sample((const uint16_t*)d_synth, (float*)d_scratch, nullptr, 0,
                                        0.f, 64, temp, k, u01, (int32_t*)d_out, V, hipStreamDefault,
                                        (int32_t*)d_dbg_id, (float*)d_dbg_val);
                int32_t got = 0; b->copy_d2h(&got, d_out, 4);
                bool ok = (got == want); all_ok &= ok;
                printf("[n8] GPU topk temp=%.1f k=%3d: host=%d gpu=%d %s\n", temp, k, want, got, ok ? "OK" : "FAIL");
                if (!ok && k == 40 && temp == 0.8f) {
                    int32_t di[8]; float dv[8];
                    b->copy_d2h(di, d_dbg_id, sizeof(di)); b->copy_d2h(dv, d_dbg_val, sizeof(dv));
                    std::vector<int> hi(V); std::iota(hi.begin(), hi.end(), 0);
                    std::partial_sort(hi.begin(), hi.begin() + 8, hi.end(), [&](int a, int c) { return host_lg[a] > host_lg[c]; });
                    for (int q = 0; q < 8; ++q) printf("[n8-dbg] gpu top[%d]=%d v=%.4f | host top[%d]=%d v=%.4f\n",
                                                      q, di[q], dv[q], q, hi[q], host_lg[hi[q]]);
                }
            }
        }
        b->free_raw(d_synth); b->free_raw(d_scratch); b->free_raw(d_hist); b->free_raw(d_out);

        // N9: repetition penalty scope (generated_only vs full_context)
        std::vector<int32_t> prompt = {5433, 7020, 48}, out = {5433, 49};
        std::vector<float> lg9(V, 1.0f);
        std::vector<float> only = lg9, full = lg9;
        NativeGenerator::apply_rep_penalty(only, out, V, 1.15f, 64);
        std::vector<int32_t> hist = prompt; hist.insert(hist.end(), out.begin(), out.end());
        NativeGenerator::apply_rep_penalty(full, hist, V, 1.15f, 64);
        bool n9 = (only[5433] < 1.f && full[5433] < only[5433] && full[7020] < 1.f && only[7020] == 1.f);
        all_ok &= n9;
        printf("[n9] rep scope generated_only vs full_context: %s (only[5433]=%.4f full[5433]=%.4f full[7020]=%.4f)\n",
               n9 ? "OK" : "FAIL", only[5433], full[5433], full[7020]);

        // End-to-end decode speed with GPU sampling ON vs host path
        std::vector<int32_t> prompt_ids = {5, 6, 11, 5433, 7020, 36, 214, 48, 49, 50, 51, 14};
        for (int gpu : {0, 1}) {
#ifdef _WIN32
            _putenv_s("SXPL_GPU_SAMPLE", gpu ? "1" : "0");
#else
            setenv("SXPL_GPU_SAMPLE", gpu ? "1" : "0", 1);
#endif
            double pre = 0, dec = 0;
            auto ids = gen.generate(b, sx, prompt_ids, 24, 1.0, 40, &pre, &dec);
            printf("[n8] decode gpu_sample=%d: prefill=%.2f ms decode=%.2f ms/tok n=%zu first=%d,%d\n",
                   gpu, pre, dec, ids.size(), ids.size() > 0 ? ids[0] : -1, ids.size() > 1 ? ids[1] : -1);
        }
        gen.release(b);
        printf("[n7-n9] %s\n", all_ok ? "ALL PASS" : "FAILED");
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) { fprintf(stderr, "[n7-n9] ERROR: %s\n", e.what()); return 1; }
}

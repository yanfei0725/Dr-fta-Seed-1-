#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/library_types.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK_HIP(x) do { auto e = (x); if (e != hipSuccess) { printf("HIP err %s @%d\n", hipGetErrorString(e), __LINE__); exit(1);} } while(0)
#define CHECK_RB(x) do { auto e = (x); if (e != rocblas_status_success) { printf("RB err %d @%d\n", (int)e, __LINE__); exit(1);} } while(0)

extern "C" {
void bench_fill_bf16(void* x, long n, unsigned seed, hipStream_t st);
void bench_add_t_f32(const float* src, float* dst, int N, int K, hipStream_t st);
void bench_add_f32(const float* src, float* dst, long n, hipStream_t st);
void bench_add_bf16_to_f32(const void* src, float* dst, long n, hipStream_t st);
}
using bf16 = __hip_bfloat16;

struct Timer {
    hipEvent_t e0, e1;
    Timer() { hipEventCreate(&e0); hipEventCreate(&e1); }
    void start() { hipEventRecord(e0, 0); }
    float stop_ms() { hipEventRecord(e1, 0); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); return ms; }
};

static void rb_wgrad(rocblas_handle h, int M, int N, int K, const bf16* dy, const bf16* x, float* dw, float beta) {
    float a = 1.0f;
    CHECK_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose,
        K, N, M, &a, x, rocblas_datatype_bf16_r, K, dy, rocblas_datatype_bf16_r, N, &beta,
        dw, rocblas_datatype_f32_r, K, dw, rocblas_datatype_f32_r, K,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
static void rb_wgrad_bf16out(rocblas_handle h, int M, int N, int K, const bf16* dy, const bf16* x, bf16* dw_bf) {
    float a = 1.0f, beta = 0.0f;
    CHECK_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose,
        K, N, M, &a, x, rocblas_datatype_bf16_r, K, dy, rocblas_datatype_bf16_r, N, &beta,
        dw_bf, rocblas_datatype_bf16_r, K, dw_bf, rocblas_datatype_bf16_r, K,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
static void rb_wgrad_swap_f32(rocblas_handle h, int M, int N, int K, const bf16* dy, const bf16* x, float* dwT, float beta) {
    float a = 1.0f;
    CHECK_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose,
        N, K, M, &a, dy, rocblas_datatype_bf16_r, N, x, rocblas_datatype_bf16_r, K, &beta,
        dwT, rocblas_datatype_f32_r, N, dwT, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0; CHECK_HIP(hipGetDeviceCount(&ndev));
    int best = -1; size_t best_mem = 0;
    const char* _sxpl_dev_ov = std::getenv("SXPL_HIP_DEVICE");
    if (_sxpl_dev_ov && *_sxpl_dev_ov) dev = std::atoi(_sxpl_dev_ov);
    else {
        for (int i = 0; i < ndev; ++i) {
            hipDeviceProp_t p{};
            CHECK_HIP(hipGetDeviceProperties(&p, i));
            if (!p.integrated && (size_t)p.totalGlobalMem > best_mem) { best = i; best_mem = (size_t)p.totalGlobalMem; }
        }
    }
    CHECK_HIP(hipSetDevice(best));
    printf("Selected GPU device %d (mem %.1f GB)\n", best, best_mem / 1e9);
    rocblas_handle rbh; CHECK_RB(rocblas_create_handle(&rbh));

    // CPU numerical verification M=64, N=32, K=48
    {
        int M = 64, N = 32, K = 48;
        long nA = (long)M * K, nB = (long)M * N, nC = (long)N * K;
        std::vector<bf16> hx(nA), hy(nB);
        for (long i = 0; i < nA; ++i) hx[i] = __float2bfloat16(0.03f * ((i * 7) % 23) - 0.3f);
        for (long i = 0; i < nB; ++i) hy[i] = __float2bfloat16(0.04f * ((i * 11) % 19) - 0.35f);
        std::vector<float> ref(nC, 0.f), dw_init(nC, 0.5f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref[n * K + k] += __bfloat162float(hy[m * N + n]) * __bfloat162float(hx[m * K + k]);
        for (int i = 0; i < nC; ++i) ref[i] += dw_init[i];

        bf16 *dx, *dy, *dw_bf; float *dw, *dwT;
        CHECK_HIP(hipMalloc(&dx, nA * 2)); CHECK_HIP(hipMalloc(&dy, nB * 2)); CHECK_HIP(hipMalloc(&dw_bf, nC * 2));
        CHECK_HIP(hipMalloc(&dw, nC * 4)); CHECK_HIP(hipMalloc(&dwT, nC * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), nA * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dy, hy.data(), nB * 2, hipMemcpyHostToDevice));
        std::vector<float> out(nC);

        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        rb_wgrad(rbh, M, N, K, dy, dx, dw, 1.0f);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (int i = 0; i < nC; ++i) { num += (out[i]-ref[i])*(out[i]-ref[i]); den += ref[i]*ref[i]; }
        printf("VERIFY baseline F32 C(beta=1) relL2 = %.6f\n", std::sqrt(num / den));

        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(dwT, 0, nC * 4));
        rb_wgrad_swap_f32(rbh, M, N, K, dy, dx, dwT, 0.0f);
        bench_add_t_f32(dwT, dw, N, K, 0);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        num = 0; den = 0;
        for (int i = 0; i < nC; ++i) { num += (out[i]-ref[i])*(out[i]-ref[i]); den += ref[i]*ref[i]; }
        printf("VERIFY swap dwT(beta=0)+addT relL2 = %.6f\n", std::sqrt(num / den));

        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        rb_wgrad_bf16out(rbh, M, N, K, dy, dx, dw_bf);
        bench_add_bf16_to_f32(dw_bf, dw, nC, 0);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        num = 0; den = 0;
        for (int i = 0; i < nC; ++i) { num += (out[i]-ref[i])*(out[i]-ref[i]); den += ref[i]*ref[i]; }
        printf("VERIFY BF16-C(beta=0)+add_to_F32 relL2 = %.6f\n", std::sqrt(num / den));
        hipFree(dx); hipFree(dy); hipFree(dw_bf); hipFree(dw); hipFree(dwT);
    }

    struct Shape { int M, N, K; const char* name; };
    Shape shapes[] = {
        {512, 768, 768, "w_fc1_768x768"},
        {512, 2048, 768, "w_sx_up_2048x768"},
        {512, 2048, 2048, "w_sx_mid_2048x2048"},
        {512, 768, 2048, "w_sx_dn_768x2048"},
        {512, 24000, 1024, "w_emb_24000x1024"}
    };
    for (auto s : shapes) {
        long nA = (long)s.M * s.K, nB = (long)s.M * s.N, nC = (long)s.N * s.K;
        bf16 *dx, *dy, *dw_bf; float *dw, *dw2, *dwT;
        CHECK_HIP(hipMalloc(&dx, nA * 2)); CHECK_HIP(hipMalloc(&dy, nB * 2)); CHECK_HIP(hipMalloc(&dw_bf, nC * 2));
        CHECK_HIP(hipMalloc(&dw, nC * 4)); CHECK_HIP(hipMalloc(&dw2, nC * 4)); CHECK_HIP(hipMalloc(&dwT, nC * 4));
        bench_fill_bf16(dx, nA, 1, 0); bench_fill_bf16(dy, nB, 2, 0);
        CHECK_HIP(hipMemset(dw, 0, nC * 4));

        Timer t;
        rb_wgrad(rbh, s.M, s.N, s.K, dy, dx, dw, 1.0f); rb_wgrad(rbh, s.M, s.N, s.K, dy, dx, dw, 1.0f);
        CHECK_HIP(hipDeviceSynchronize());
        t.start();
        for (int i = 0; i < 20; ++i) rb_wgrad(rbh, s.M, s.N, s.K, dy, dx, dw, 1.0f);
        float ms_base = t.stop_ms() / 20.f;

        CHECK_HIP(hipMemset(dw2, 0, nC * 4)); CHECK_HIP(hipDeviceSynchronize());
        t.start();
        for (int i = 0; i < 20; ++i) {
            rb_wgrad(rbh, s.M, s.N, s.K, dy, dx, dw2, 0.0f);
            bench_add_f32(dw2, dw, nC, 0);
        }
        float ms_f32b0 = t.stop_ms() / 20.f;

        CHECK_HIP(hipMemset(dwT, 0, nC * 4)); CHECK_HIP(hipDeviceSynchronize());
        t.start();
        for (int i = 0; i < 20; ++i) {
            rb_wgrad_swap_f32(rbh, s.M, s.N, s.K, dy, dx, dwT, 0.0f);
            bench_add_t_f32(dwT, dw, s.N, s.K, 0);
        }
        float ms_swapf32 = t.stop_ms() / 20.f;

        t.start();
        for (int i = 0; i < 20; ++i) {
            rb_wgrad_bf16out(rbh, s.M, s.N, s.K, dy, dx, dw_bf);
            bench_add_bf16_to_f32(dw_bf, dw, nC, 0);
        }
        float ms_bf16c = t.stop_ms() / 20.f;

        printf("SHAPE %-22s | F32b1=%7.3f | F32b0+add=%7.3f | swapF32b0+addT=%7.3f | BF16C(b0)+addF32=%7.3f ms\n",
               s.name, ms_base, ms_f32b0, ms_swapf32, ms_bf16c);

        hipFree(dx); hipFree(dy); hipFree(dw_bf); hipFree(dw); hipFree(dw2); hipFree(dwT);
    }
    return 0;
}

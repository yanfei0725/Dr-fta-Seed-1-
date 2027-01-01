#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/library_types.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK_HIP(x) do { auto e = (x); if (e != hipSuccess) { printf("HIP err %s @%d\n", hipGetErrorString(e), __LINE__); exit(1);} } while(0)
#define CHECK_RB(x) do { auto e = (x); if (e != rocblas_status_success) { printf("RB err %d @%d\n", (int)e, __LINE__); exit(1);} } while(0)
#define CHECK_LT(x) do { auto st = (hipblasStatus_t)(x); if (st != HIPBLAS_STATUS_SUCCESS) { printf("LT err %d @%d\n", (int)st, __LINE__); exit(1);} } while(0)

using bf16 = __hip_bfloat16;

__global__ void k_fill_bf16(bf16* x, long n, unsigned seed) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = (unsigned)(i * 2654435761u + seed);
    v ^= v >> 15; v *= 2246822519u; v ^= v >> 13;
    float f = ((v & 0xFFFF) / 65536.0f - 0.5f) * 0.2f;
    x[i] = __float2bfloat16(f);
}
__global__ void k_zero_f32(float* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}
__global__ void k_add_t_f32(const float* src_KN, float* dst_NK, int N, int K) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (k < K && n < N) dst_NK[(long)n * K + k] += src_KN[(long)k * N + n];
}
__global__ void k_add_f32(const float* src, float* dst, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

struct Timer {
    hipEvent_t e0, e1;
    Timer() { hipEventCreate(&e0); hipEventCreate(&e1); }
    void start() { hipEventRecord(e0, 0); }
    float stop_ms() { hipEventRecord(e1, 0); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); return ms; }
};

int main() {
    rocblas_handle rbh; CHECK_RB(rocblas_create_handle(&rbh));
    hipblasLtHandle_t lth; CHECK_LT(hipblasLtCreate(&lth));
    size_t ws_size = 32 * 1024 * 1024;
    void* workspace = nullptr; CHECK_HIP(hipMalloc(&workspace, ws_size));

    auto make_lt = [&](int M, int N, int K, hipblasLtMatmulDesc_t* md, hipblasLtMatrixLayout_t* Ad, hipblasLtMatrixLayout_t* Bd, hipblasLtMatrixLayout_t* Cd) {
        CHECK_LT(hipblasLtMatmulDescCreate(md, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        int32_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
        CHECK_LT(hipblasLtMatmulDescSetAttribute(*md, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        CHECK_LT(hipblasLtMatmulDescSetAttribute(*md, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
        int32_t order_row = HIPBLASLT_ORDER_ROW;
        CHECK_LT(hipblasLtMatrixLayoutCreate(Ad, HIP_R_16BF, M, N, N)); // dy [M, N]
        CHECK_LT(hipblasLtMatrixLayoutSetAttribute(*Ad, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order_row, sizeof(order_row)));
        CHECK_LT(hipblasLtMatrixLayoutCreate(Bd, HIP_R_16BF, M, K, K)); // x [M, K]
        CHECK_LT(hipblasLtMatrixLayoutSetAttribute(*Bd, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order_row, sizeof(order_row)));
        CHECK_LT(hipblasLtMatrixLayoutCreate(Cd, HIP_R_32F, N, K, K));  // dw [N, K]
        CHECK_LT(hipblasLtMatrixLayoutSetAttribute(*Cd, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order_row, sizeof(order_row)));
    };
    auto lt_run = [&](hipblasLtMatmulDesc_t md, hipblasLtMatrixLayout_t Ad, hipblasLtMatrixLayout_t Bd, hipblasLtMatrixLayout_t Cd,
                      const bf16* dy, const bf16* dx, float* dw, float alpha, float beta, int algoIdx) {
        hipblasLtMatmulPreference_t pref; CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
        CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));
        hipblasLtMatmulHeuristicResult_t heur[16]; int cnt = 0;
        CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(lth, md, Ad, Bd, Cd, Cd, pref, 16, heur, &cnt));
        CHECK_LT(hipblasLtMatmulPreferenceDestroy(pref));
        if (cnt == 0 || algoIdx >= cnt) return -1.f;
        Timer t;
        for (int i = 0; i < 3; ++i) {
            hipblasStatus_t sr = hipblasLtMatmul(lth, md, &alpha, dy, Ad, dx, Bd, &beta, dw, Cd, dw, Cd, &heur[algoIdx].algo, workspace, ws_size, 0);
            if (sr != HIPBLAS_STATUS_SUCCESS) return -2.f;
        }
        CHECK_HIP(hipDeviceSynchronize());
        t.start();
        for (int i = 0; i < 20; ++i) hipblasLtMatmul(lth, md, &alpha, dy, Ad, dx, Bd, &beta, dw, Cd, dw, Cd, &heur[algoIdx].algo, workspace, ws_size, 0);
        return t.stop_ms() / 20.f;
    };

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
        bf16 *dx, *dy; float *dw, *dw2, *dwT;
        CHECK_HIP(hipMalloc(&dx, nA * 2)); CHECK_HIP(hipMalloc(&dy, nB * 2));
        CHECK_HIP(hipMalloc(&dw, nC * 4)); CHECK_HIP(hipMalloc(&dw2, nC * 4)); CHECK_HIP(hipMalloc(&dwT, nC * 4));
        k_fill_bf16<<<(int)((nA + 255)/256), 256>>>(dx, nA, 1);
        k_fill_bf16<<<(int)((nB + 255)/256), 256>>>(dy, nB, 2);
        k_zero_f32<<<(int)((nC + 255)/256), 256>>>(dw, nC);

        Timer t; float alpha = 1.0f, beta1 = 1.0f, beta0 = 0.0f;
        for (int i = 0; i < 3; ++i) CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
            s.K, s.N, s.M, &alpha, dx, rocblas_datatype_bf16_r, s.K, dy, rocblas_datatype_bf16_r, s.N, &beta1,
            dw, rocblas_datatype_f32_r, s.K, dw, rocblas_datatype_f32_r, s.K, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        t.start();
        for (int i = 0; i < 20; ++i) CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
            s.K, s.N, s.M, &alpha, dx, rocblas_datatype_bf16_r, s.K, dy, rocblas_datatype_bf16_r, s.N, &beta1,
            dw, rocblas_datatype_f32_r, s.K, dw, rocblas_datatype_f32_r, s.K, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        float ms_base = t.stop_ms() / 20.f;

        k_zero_f32<<<(int)((nC + 255)/256), 256>>>(dwT, nC);
        CHECK_HIP(hipDeviceSynchronize());
        t.start();
        for (int i = 0; i < 20; ++i) {
            CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
                s.N, s.K, s.M, &alpha, dy, rocblas_datatype_bf16_r, s.N, dx, rocblas_datatype_bf16_r, s.K, &beta0,
                dwT, rocblas_datatype_f32_r, s.N, dwT, rocblas_datatype_f32_r, s.N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            dim3 blk(32, 8), grd((s.K + 31) / 32, (s.N + 7) / 8);
            k_add_t_f32<<<grd, blk>>>(dwT, dw, s.N, s.K);
        }
        float ms_v2_beta0 = t.stop_ms() / 20.f;

        k_zero_f32<<<(int)((nC + 255)/256), 256>>>(dw2, nC);
        t.start();
        for (int i = 0; i < 20; ++i) {
            CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
                s.K, s.N, s.M, &alpha, dx, rocblas_datatype_bf16_r, s.K, dy, rocblas_datatype_bf16_r, s.N, &beta0,
                dw2, rocblas_datatype_f32_r, s.K, dw2, rocblas_datatype_f32_r, s.K, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            k_add_f32<<<(int)((nC + 255)/256), 256>>>(dw2, dw, nC);
        }
        float ms_v3_beta0 = t.stop_ms() / 20.f;

        hipblasLtMatmulDesc_t md; hipblasLtMatrixLayout_t Ad, Bd, Cd;
        make_lt(s.M, s.N, s.K, &md, &Ad, &Bd, &Cd);
        float ms_lt1 = lt_run(md, Ad, Bd, Cd, dy, dx, dw, alpha, beta1, 0);
        // Try best heuristic algo among top 8 by timing each
        hipblasLtMatmulPreference_t pref; CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
        CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));
        hipblasLtMatmulHeuristicResult_t heur[16]; int cnt = 0;
        CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(lth, md, Ad, Bd, Cd, Cd, pref, 16, heur, &cnt));
        CHECK_LT(hipblasLtMatmulPreferenceDestroy(pref));
        float best_lt = 1e9f; int best_idx = -1;
        for (int a = 0; a < std::min(cnt, 8); ++a) {
            CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
            CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));
            hipblasLtMatmulHeuristicResult_t tmp[16]; int tc = 0;
            hipblasLtMatmulAlgoGetHeuristic(lth, md, Ad, Bd, Cd, Cd, pref, 16, tmp, &tc);
            hipblasLtMatmulPreferenceDestroy(pref);
            Timer t2;
            for (int i = 0; i < 3; ++i) hipblasLtMatmul(lth, md, &alpha, dy, Ad, dx, Bd, &beta1, dw, Cd, dw, Cd, &tmp[a].algo, workspace, ws_size, 0);
            CHECK_HIP(hipDeviceSynchronize());
            t2.start();
            for (int i = 0; i < 20; ++i) hipblasLtMatmul(lth, md, &alpha, dy, Ad, dx, Bd, &beta1, dw, Cd, dw, Cd, &tmp[a].algo, workspace, ws_size, 0);
            float ms = t2.stop_ms() / 20.f;
            if (ms > 0 && ms < best_lt) { best_lt = ms; best_idx = a; }
        }

        printf("SHAPE %-22s | rocBLAS b1=%7.3f | V2 b0+addT=%7.3f | V3 b0+add=%7.3f | LT[0]=%7.3f | LT_best=%7.3f (algo#%d/%d)\n",
               s.name, ms_base, ms_v2_beta0, ms_v3_beta0, ms_lt1, best_lt, best_idx, cnt);

        hipblasLtMatrixLayoutDestroy(Ad); hipblasLtMatrixLayoutDestroy(Bd); hipblasLtMatrixLayoutDestroy(Cd);
        hipblasLtMatmulDescDestroy(md);
        hipFree(dx); hipFree(dy); hipFree(dw); hipFree(dw2); hipFree(dwT);
    }

    // Numerical verification on small M=64, N=32, K=48
    {
        int M = 64, N = 32, K = 48;
        long nA = M * K, nB = M * N, nC = N * K;
        std::vector<bf16> hx(nA), hy(nB);
        for (long i = 0; i < nA; ++i) hx[i] = __float2bfloat16(0.03f * ((i * 7) % 23) - 0.3f);
        for (long i = 0; i < nB; ++i) hy[i] = __float2bfloat16(0.04f * ((i * 11) % 19) - 0.35f);
        std::vector<float> ref(nC, 0.f), dw_init(nC, 0.5f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref[n * K + k] += __bfloat162float(hy[m * N + n]) * __bfloat162float(hx[m * K + k]);
        for (int i = 0; i < nC; ++i) ref[i] += dw_init[i];

        bf16 *dx, *dy; float *dw, *dwT;
        CHECK_HIP(hipMalloc(&dx, nA * 2)); CHECK_HIP(hipMalloc(&dy, nB * 2));
        CHECK_HIP(hipMalloc(&dw, nC * 4)); CHECK_HIP(hipMalloc(&dwT, nC * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), nA * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dy, hy.data(), nB * 2, hipMemcpyHostToDevice));
        float alpha = 1.0f, beta1 = 1.0f, beta0 = 0.0f;

        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
            K, N, M, &alpha, dx, rocblas_datatype_bf16_r, K, dy, rocblas_datatype_bf16_r, N, &beta1,
            dw, rocblas_datatype_f32_r, K, dw, rocblas_datatype_f32_r, K, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        std::vector<float> out(nC);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        double maxrel = 0;
        for (int i = 0; i < nC; ++i) maxrel = std::max(maxrel, (double)std::abs(out[i] - ref[i]) / (std::abs(ref[i]) + 1e-6));
        printf("VERIFY baseline rocBLAS max rel err = %.6f\n", maxrel);

        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(dwT, 0, nC * 4));
        CHECK_RB(rocblas_gemm_ex(rbh, rocblas_operation_none, rocblas_operation_transpose,
            N, K, M, &alpha, dy, rocblas_datatype_bf16_r, N, dx, rocblas_datatype_bf16_r, K, &beta0,
            dwT, rocblas_datatype_f32_r, N, dwT, rocblas_datatype_f32_r, N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        dim3 blk(32, 8), grd((K + 31) / 32, (N + 7) / 8);
        k_add_t_f32<<<grd, blk>>>(dwT, dw, N, K);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        maxrel = 0;
        for (int i = 0; i < nC; ++i) maxrel = std::max(maxrel, (double)std::abs(out[i] - ref[i]) / (std::abs(ref[i]) + 1e-6));
        printf("VERIFY V2 (beta0 dwT + transpose-add) max rel err = %.6f\n", maxrel);

        hipblasLtMatmulDesc_t md; hipblasLtMatrixLayout_t Ad, Bd, Cd;
        make_lt(M, N, K, &md, &Ad, &Bd, &Cd);
        CHECK_HIP(hipMemcpy(dw, dw_init.data(), nC * 4, hipMemcpyHostToDevice));
        float ms = lt_run(md, Ad, Bd, Cd, dy, dx, dw, alpha, beta1, 0);
        CHECK_HIP(hipMemcpy(out.data(), dw, nC * 4, hipMemcpyDeviceToHost));
        maxrel = 0;
        for (int i = 0; i < nC; ++i) maxrel = std::max(maxrel, (double)std::abs(out[i] - ref[i]) / (std::abs(ref[i]) + 1e-6));
        printf("VERIFY hipBLASLt (OP_T dy, OP_N x -> dw[N,K]) max rel err = %.6f (ms=%.3f)\n", maxrel, ms);
    }
    return 0;
}

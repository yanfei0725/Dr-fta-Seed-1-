// CUDA backend implementation (.cu). Only compiled when SXPL4D_ENABLE_CUDA=1 with nvcc on a CUDA machine.
// On this AMD RX 7900 XT machine it is NOT compiled and NOT hardware-tested (explicitly reported in Gate D).
#ifdef SXPL4D_ENABLE_CUDA
#include "cuda_backend.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>

#define CU_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)

namespace sxpl {

struct CudaCtx { cublasHandle_t handle; CudaCtx() { cublasCreate(&handle); } };

namespace {
__global__ void k_cvt_f32_bf16(const float* x, __nv_bfloat16* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}
__global__ void k_cvt_bf16_f32(const __nv_bfloat16* x, float* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
__global__ void k_add_f32(float* a, const float* b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
}

CudaBackend::CudaBackend() {
    static CudaCtx ctx;
    (void)ctx;
    int ndev = 0; cudaGetDeviceCount(&ndev);
    if (ndev <= 0) throw std::runtime_error("CUDA enabled but no NVIDIA device found");
    CU_CHECK(cudaSetDevice(0));
}
void CudaBackend::synchronize() { CU_CHECK(cudaDeviceSynchronize()); }
void* CudaBackend::malloc_raw(size_t b) { void* p = nullptr; CU_CHECK(cudaMalloc(&p, b)); return p; }
void CudaBackend::free_raw(void* p) { if (p) cudaFree(p); }
void CudaBackend::memset_raw(void* p, int v, size_t b) { CU_CHECK(cudaMemset(p, v, b)); }
void CudaBackend::copy_h2d(void* d, const void* s, size_t b) { CU_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyHostToDevice)); }
void CudaBackend::copy_d2h(void* d, const void* s, size_t b) { CU_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyDeviceToHost)); }
void CudaBackend::copy_d2d(void* d, const void* s, size_t b) { CU_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyDeviceToDevice)); }
float CudaBackend::free_mem_mb() { size_t f, t; CU_CHECK(cudaMemGetInfo(&f, &t)); return f / 1048576.0f; }
float CudaBackend::total_mem_mb() { size_t f, t; CU_CHECK(cudaMemGetInfo(&f, &t)); return t / 1048576.0f; }

// GEMM conventions identical to HIP backend: PyTorch row-major linear Y[M,N] = X[M,K] W[N,K]^T via cublasGemmEx
static void cu_gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                    const void* A, int lda, const void* B, int ldb, void* C, int ldc, float beta,
                    cudaDataType_t ctype) {
    float alpha = 1.0f;
    cublasStatus_t s = cublasGemmEx(h, ta, tb, m, n, k, &alpha,
                                   A, CUBLAS_DATA_TYPE_BF16, lda,
                                   B, CUBLAS_DATA_TYPE_BF16, ldb,
                                   &beta, C, ctype, ldc,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed");
}
void CudaBackend::linear_fwd(Tensor x, Tensor w, Tensor y) {
    int K = (int)x.shape.back(), N = (int)w.shape[0], M = (int)(x.numel() / K);
    static cublasHandle_t h = [](){ cublasHandle_t hh; cublasCreate(&hh); return hh; }();
    cu_gemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, w.ptr, K, x.ptr, K, y.ptr, N, 0.0f, CUDA_R_16BF);
}
void CudaBackend::linear_dgrad(Tensor dy, Tensor w, Tensor dx) {
    int K = (int)dx.shape.back(), N = (int)dy.shape.back(), M = (int)(dy.numel() / N);
    static cublasHandle_t h = [](){ cublasHandle_t hh; cublasCreate(&hh); return hh; }();
    cu_gemm(h, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, w.ptr, K, dy.ptr, N, dx.ptr, K, 0.0f, CUDA_R_16BF);
}
void CudaBackend::linear_wgrad_accum(Tensor dy, Tensor x, Tensor dw) {
    int N = (int)dy.shape.back(), K = (int)x.shape.back(), M = (int)(dy.numel() / N);
    static cublasHandle_t h = [](){ cublasHandle_t hh; cublasCreate(&hh); return hh; }();
    cu_gemm(h, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, x.ptr, K, dy.ptr, N, dw.ptr, K, 1.0f, CUDA_R_32F);
}
void CudaBackend::weights_f32_to_bf16(TensorPool& p) {
    for (auto* q : p.params()) {
        k_cvt_f32_bf16<<<(q->numel + 255) / 256, 256>>>(q->w_f32, (__nv_bfloat16*)q->w_bf16, q->numel);
    }
}
void CudaBackend::zero_grads(TensorPool& p) { for (auto* q : p.params()) memset_raw(q->dw_f32, 0, q->numel * 4); }
void CudaBackend::cast_f32_to_bf16(Tensor s, Tensor d) { k_cvt_f32_bf16<<<(s.numel()+255)/256, 256>>>((float*)s.ptr, (__nv_bfloat16*)d.ptr, s.numel); }
void CudaBackend::cast_bf16_to_f32(Tensor s, Tensor d) { k_cvt_bf16_f32<<<(s.numel()+255)/256, 256>>>((const __nv_bfloat16*)s.ptr, (float*)d.ptr, s.numel); }
void CudaBackend::accum_bf16_to_f32(Tensor, Tensor) {}

// Remaining full op bodies are shared with HIP kernels via CUDA port layer; declared below in cuda_kernels.cu when enabled.
} // namespace sxpl
#endif // SXPL4D_ENABLE_CUDA

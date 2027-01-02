#include "hip_backend.hpp"
#include "core/hip_kernel_api.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <hipblaslt/hipblaslt.h>

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(e)); } while (0)
#define RB_CHECK(x) do { rocblas_status s = (x); if (s != rocblas_status_success) throw std::runtime_error(std::string("rocBLAS error: ") + rocblas_status_to_string(s)); } while (0)
#define RB_CHECK_DIMS(x, m_, n_, k_, lda_, ldb_, ldc_) do { rocblas_status s = (x); if (s != rocblas_status_success) throw std::runtime_error(std::string("rocBLAS error: ") + rocblas_status_to_string(s) + " m=" + std::to_string(m_) + " n=" + std::to_string(n_) + " k=" + std::to_string(k_) + " lda=" + std::to_string(lda_) + " ldb=" + std::to_string(ldb_) + " ldc=" + std::to_string(ldc_)); } while (0)

namespace sxpl {
// v0.3 FFE measurement: host-side dispatch counters (kernel launchers + GEMM calls).
static long long g_klaunch = 0;
static long long g_gemm = 0;
extern "C" void sxpl_klaunch_tick() { ++g_klaunch; }
extern "C" long long sxpl_klaunch_total() { return g_klaunch; }
extern "C" void sxpl_klaunch_reset() { g_klaunch = 0; }
extern "C" long long sxpl_gemm_total() { return g_gemm; }
extern "C" void sxpl_gemm_reset() { g_gemm = 0; }
namespace {
static inline uint16_t* P16(Tensor t) { return (uint16_t*)t.ptr; }
static inline const uint16_t* P16C(Tensor t) { return (const uint16_t*)t.ptr; }
static inline float* PF(Tensor t) { return (float*)t.ptr; }
static inline const float* PFC(Tensor t) { return (const float*)t.ptr; }
static inline int32_t* PI(Tensor t) { return (int32_t*)t.ptr; }
static inline const int32_t* PIC(Tensor t) { return (const int32_t*)t.ptr; }
static inline int dt_code(DType d) { return d == DType::BF16 ? 1 : 0; }

static void gemm_bf16(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                      int m, int n, int k, const void* A, rocblas_datatype at, int lda,
                      const void* B, rocblas_datatype bt, int ldb,
                      void* C, rocblas_datatype ct, int ldc, float beta_f);
static bool tilelang_codegen_on() {
    static const bool on = []() {
        const char* e = std::getenv("SXPL_TILELANG");
        return !(e && std::atoi(e) == 0);
    }();
    return on;
}

// ---------------- v0.4 per-shape rocBLAS solution table (gfx1100 tuning) ----------------
// File format (one shape per line): "T N 2048 8192 2048 bf16 <solution_index> ..." (extra columns ignored).
// Produced by scratch_lt/gemm_tune.cpp (enumerates rocblas_gemm_ex_get_solutions, screens/refines each candidate
// with algo=solution_index, checks output vs default). Env: SXPL_GEMM_SOL=0 disables; SXPL_GEMM_SOL_FILE=path overrides.
static const std::map<std::string, int32_t>& gemm_sol_table() {
    static const std::map<std::string, int32_t> tbl = []() {
        std::map<std::string, int32_t> t;
        const char* dis = std::getenv("SXPL_GEMM_SOL");
        if (dis && std::atoi(dis) == 0) return t;
        const char* pe = std::getenv("SXPL_GEMM_SOL_FILE");
        std::string p = pe ? pe : "K:/SXPL4D/gemm_solution_table.txt";
        FILE* f = std::fopen(p.c_str(), "r");
        if (!f) return t;
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            char ta, tb, cts[16]; int m, n, k; long long sol;
            if (std::sscanf(line, " %c %c %d %d %d %15s %lld", &ta, &tb, &m, &n, &k, cts, &sol) == 7) {
                char key[128];
                std::snprintf(key, sizeof(key), "%c %c %d %d %d %s", ta, tb, m, n, k, cts);
                t[key] = (int32_t)sol;
            }
        }
        std::fclose(f);
        std::fprintf(stderr, "[gemm-sol] loaded %zu tuned shapes from %s\n", t.size(), p.c_str());
        return t;
    }();
    return tbl;
}
static void bmm_bf16(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                     int m, int n, int k, const void* A, int lda, int64_t sa,
                     const void* B, int ldb, int64_t sb,
                     void* C, int ldc, int64_t sc, int batch);

// ---------------- hipBLASLt GEMM backend (v0.3 speed item ②) ----------------
// Same math as the rocBLAS Tensile path, but uses hipBLASLt's heuristic-selected kernels.
// Motivation (community): gfx1100 rocBLAS solution tables are a synthetic grid that misses common
// shapes (ROCm/rocm-libraries#10783: 2.18x available on bf16 2048^3), and hipBLASLt reaches ~80% of
// the WMMA ceiling on RDNA3 (ROCm blog "FP16 GEMM Optimization on AMD RDNA3/4").
// Env: SXPL_GEMM=rocblas  -> rocBLAS Tensile path (DEFAULT: measured 4-5% faster than hipBLASLt on
//                           gfx1100 for this model's shapes: 1312ms vs 1384ms per step)
//      SXPL_GEMM=hipblaslt -> strict hipBLASLt (no fallback; throws if unsupported)
//      SXPL_GEMM=auto       -> hipBLASLt with per-shape fallback to rocBLAS
static int sxpl_gemm_mode() {
    static const int mode = []() {
        const char* e = std::getenv("SXPL_GEMM");
        if (!e) return 0;
        if (std::strcmp(e, "rocblas") == 0) return 0;
        if (std::strcmp(e, "hipblaslt") == 0) return 2;
        return 1;
    }();
    return mode;
}
struct LtShape {
    int m, n, k, lda, ldb, ldc, batch, ta, tb, dtc;
    long long sa, sb, sc;
    bool operator<(const LtShape& o) const {
        return std::tie(m, n, k, lda, ldb, ldc, batch, ta, tb, dtc, sa, sb, sc) <
               std::tie(o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.batch, o.ta, o.tb, o.dtc, o.sa, o.sb, o.sc);
    }
};
struct LtPlan {
    bool ok = false;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr, Dd = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
};
static hipblasLtHandle_t lt_handle() {
    static hipblasLtHandle_t h = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        hipblasStatus_t s = hipblasLtCreate(&h);
        if (s != HIPBLAS_STATUS_SUCCESS) { h = nullptr; }
    }
    return h;
}
static void* lt_ws(size_t bytes) {
    static void* p = nullptr;
    static size_t cap = 0;
    if (bytes > cap) {
        if (p) (void)hipFree(p);
        size_t nb = bytes < 4096 ? 4096 : bytes;
        if (hipMalloc(&p, nb) != hipSuccess) { p = nullptr; cap = 0; return nullptr; }
        cap = nb;
    }
    return p;
}
static bool lt_gemm(bool ta_t, bool tb_t, int m, int n, int k,
                    const void* A, int lda, const void* B, int ldb,
                    void* C, int ldc, bool c_f32, float beta_f,
                    int batch, long long sa, long long sb, long long sc) {
    if (sxpl_gemm_mode() == 0) return false;
    hipblasLtHandle_t h = lt_handle();
    if (!h) {
        if (sxpl_gemm_mode() == 2) throw std::runtime_error("hipBLASLt handle unavailable");
        return false;
    }
    static std::map<LtShape, LtPlan> plans;
    LtShape key{m, n, k, lda, ldb, ldc, batch, ta_t ? 1 : 0, tb_t ? 1 : 0, c_f32 ? 1 : 0, sa, sb, sc};
    auto it = plans.find(key);
    if (it == plans.end()) {
        LtPlan pl;
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasStatus_t s = hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        if (s == HIPBLAS_STATUS_SUCCESS) {
            hipblasOperation_t opa = ta_t ? HIPBLAS_OP_T : HIPBLAS_OP_N;
            hipblasOperation_t opb = tb_t ? HIPBLAS_OP_T : HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa));
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb));
            hipDataType dct = c_f32 ? HIP_R_32F : HIP_R_16BF;
            hipblasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr, Dd = nullptr;
            int64_t rowsA = ta_t ? k : m, colsA = ta_t ? m : k;
            int64_t rowsB = tb_t ? n : k, colsB = tb_t ? k : n;
            s = hipblasLtMatrixLayoutCreate(&Ad, HIP_R_16BF, rowsA, colsA, lda);
            if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutCreate(&Bd, HIP_R_16BF, rowsB, colsB, ldb);
            if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutCreate(&Cd, dct, m, n, ldc);
            if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutCreate(&Dd, dct, m, n, ldc);
            if (s == HIPBLAS_STATUS_SUCCESS && batch > 1) {
                int32_t bc = batch;
                int64_t s_a = sa, s_b = sb, s_c = sc;
                s = hipblasLtMatrixLayoutSetAttribute(Ad, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Ad, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_a, sizeof(s_a));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Bd, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Bd, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_b, sizeof(s_b));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Cd, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Cd, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_c, sizeof(s_c));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Dd, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                if (s == HIPBLAS_STATUS_SUCCESS) s = hipblasLtMatrixLayoutSetAttribute(Dd, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_c, sizeof(s_c));
            }
            if (s == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulPreference_t pref = nullptr;
                s = hipblasLtMatmulPreferenceCreate(&pref);
                if (s == HIPBLAS_STATUS_SUCCESS) {
                    uint64_t max_ws = (uint64_t)1 << 26; // 64 MB
                    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
                    hipblasLtMatmulHeuristicResult_t res[4];
                    int nres = 0;
                    hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(h, desc, Ad, Bd, Cd, Dd, pref, 4, res, &nres);
                    int pick = -1;
                    if (hs == HIPBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) if (res[i].state == HIPBLAS_STATUS_SUCCESS) { pick = i; break; }
                    }
                    hipblasLtMatmulPreferenceDestroy(pref);
                    if (pick >= 0) {
                        pl.ok = true; pl.desc = desc; pl.Ad = Ad; pl.Bd = Bd; pl.Cd = Cd; pl.Dd = Dd;
                        pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize;
                    } else {
                        hipblasLtMatmulDescDestroy(desc);
                        if (Ad) hipblasLtMatrixLayoutDestroy(Ad);
                        if (Bd) hipblasLtMatrixLayoutDestroy(Bd);
                        if (Cd) hipblasLtMatrixLayoutDestroy(Cd);
                        if (Dd) hipblasLtMatrixLayoutDestroy(Dd);
                    }
                }
            } else {
                hipblasLtMatmulDescDestroy(desc);
                if (Ad) hipblasLtMatrixLayoutDestroy(Ad);
                if (Bd) hipblasLtMatrixLayoutDestroy(Bd);
                if (Cd) hipblasLtMatrixLayoutDestroy(Cd);
                if (Dd) hipblasLtMatrixLayoutDestroy(Dd);
            }
        }
        it = plans.emplace(key, pl).first;
        if (!pl.ok && sxpl_gemm_mode() == 2)
            throw std::runtime_error("hipBLASLt: no algorithm for shape m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k));
    }
    LtPlan& pl = it->second;
    if (!pl.ok) return false;
    void* wsp = lt_ws(pl.ws);
    if (pl.ws > 0 && !wsp) return false;
    float alpha = 1.0f, beta = beta_f;
    hipblasStatus_t rs = hipblasLtMatmul(h, pl.desc, &alpha, A, pl.Ad, B, pl.Bd, &beta, C, pl.Cd, C, pl.Dd,
                                         &pl.algo, wsp, pl.ws, nullptr);
    if (rs != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("hipBLASLt matmul failed (") + std::to_string((int)rs) + ") m=" +
                                 std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k));
    }
    return true;
}

static void gemm_bf16(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                      int m, int n, int k, const void* A, rocblas_datatype at, int lda,
                      const void* B, rocblas_datatype bt, int ldb,
                      void* C, rocblas_datatype ct, int ldc, float beta_f) {
    ++g_gemm;
    if (at == rocblas_datatype_bf16_r && bt == rocblas_datatype_bf16_r &&
        (ct == rocblas_datatype_bf16_r || ct == rocblas_datatype_f32_r)) {
        if (lt_gemm(ta == rocblas_operation_transpose, tb == rocblas_operation_transpose,
                    m, n, k, A, lda, B, ldb, C, ldc, ct == rocblas_datatype_f32_r, beta_f, 1, 0, 0, 0))
            return;
    }
    // v0.4 per-shape tuned solution (falls back to the default solution when absent / on error)
    {
        const auto& tbl = gemm_sol_table();
        if (!tbl.empty() && at == rocblas_datatype_bf16_r && bt == rocblas_datatype_bf16_r &&
            (ct == rocblas_datatype_bf16_r || ct == rocblas_datatype_f32_r) &&
            lda == ((ta == rocblas_operation_transpose) ? k : m) &&
            ldb == ((tb == rocblas_operation_transpose) ? n : k) && ldc == m) {
            char key[128];
            std::snprintf(key, sizeof(key), "%c %c %d %d %d %s",
                          ta == rocblas_operation_transpose ? 'T' : 'N',
                          tb == rocblas_operation_transpose ? 'T' : 'N', m, n, k,
                          ct == rocblas_datatype_bf16_r ? "bf16" : "f32");
            auto it = tbl.find(key);
            if (it != tbl.end()) {
                float alpha1 = 1.0f, beta1 = beta_f;
                rocblas_status rs = rocblas_gemm_ex(h, ta, tb, m, n, k, &alpha1, A, at, lda, B, bt, ldb, &beta1,
                                                    C, ct, ldc, C, ct, ldc, rocblas_datatype_f32_r,
                                                    rocblas_gemm_algo_solution_index, it->second, 0);
                if (rs == rocblas_status_success) return;
            }
        }
    }
    float alpha = 1.0f, beta = beta_f;
    RB_CHECK(rocblas_gemm_ex(h, ta, tb, m, n, k, &alpha, A, at, lda, B, bt, ldb, &beta,
                             C, ct, ldc, C, ct, ldc,
                             rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
static void bmm_bf16(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                     int m, int n, int k, const void* A, int lda, int64_t sa,
                     const void* B, int ldb, int64_t sb,
                     void* C, int ldc, int64_t sc, int batch) {
    ++g_gemm;
    if (lt_gemm(ta == rocblas_operation_transpose, tb == rocblas_operation_transpose,
                m, n, k, A, lda, B, ldb, C, ldc, false, 0.0f, batch, sa, sb, sc))
        return;
    float alpha = 1.0f, beta = 0.0f;
    RB_CHECK_DIMS(rocblas_gemm_strided_batched_ex(h, ta, tb, m, n, k, &alpha,
                                            A, rocblas_datatype_bf16_r, lda, sa,
                                            B, rocblas_datatype_bf16_r, ldb, sb,
                                            &beta, C, rocblas_datatype_bf16_r, ldc, sc,
                                            C, rocblas_datatype_bf16_r, ldc, sc,
                                            batch, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                  m, n, k, lda, ldb, ldc);
}
} // namespace

HipBackend::HipBackend() {
    int ndev = 0;
    HIP_CHECK(hipGetDeviceCount(&ndev));
    const char* dev_override = std::getenv("SXPL_HIP_DEVICE");
    int best = -1;
    if (dev_override && *dev_override) {
        best = std::atoi(dev_override);
        if (best < 0 || best >= ndev) throw std::runtime_error("SXPL_HIP_DEVICE out of range");
    } else {
        size_t best_mem = 0;
        for (int i = 0; i < ndev; ++i) {
            hipDeviceProp_t prop{};
            HIP_CHECK(hipGetDeviceProperties(&prop, i));
            if (!prop.integrated && (size_t)prop.totalGlobalMem > best_mem) {
                best = i; best_mem = (size_t)prop.totalGlobalMem;
            }
        }
        if (best < 0) throw std::runtime_error("No non-integrated ROCm GPU found");
    }
    dev_ = best;
    HIP_CHECK(hipSetDevice(dev_));
    RB_CHECK(rocblas_create_handle(&h_));
    st_ = nullptr; // stream 0 default stream
}

HipBackend::~HipBackend() {
    (void)hipSetDevice(dev_);
    for (auto& kv : scratch_) { if (kv.second.first) (void)hipFree(kv.second.first); }
    scratch_.clear();
    if (h_) (void)rocblas_destroy_handle(h_);
}

void HipBackend::synchronize() { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipDeviceSynchronize()); }
void* HipBackend::malloc_raw(size_t b) { void* p = nullptr; HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMalloc(&p, b)); return p; }
void HipBackend::free_raw(void* p) {
    // Never throw from free_raw: it is called by RAII destructors (RawGuard, Tensor owners, ~SXPLModel).
    // Throwing during stack unwinding triggers std::terminate -> abort (0xC0000409 fastfail), hiding the real error.
    if (p) {
        hipError_t e0 = hipSetDevice(dev_);
        (void)e0;
        hipError_t e1 = hipFree(p);
        if (e1 != hipSuccess) {
            // Clear non-sticky error flag so a cleanup failure cannot poison subsequent error reporting.
            (void)hipGetLastError();
        }
    }
}
void HipBackend::memset_raw(void* p, int v, size_t b) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemsetAsync(p, v, b, st_)); }
void HipBackend::copy_h2d(void* d, const void* s, size_t b) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemcpyAsync(d, s, b, hipMemcpyHostToDevice, st_)); HIP_CHECK(hipStreamSynchronize(st_)); }
void HipBackend::copy_d2h(void* d, const void* s, size_t b) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemcpyAsync(d, s, b, hipMemcpyDeviceToHost, st_)); HIP_CHECK(hipStreamSynchronize(st_)); }
void HipBackend::copy_d2d(void* d, const void* s, size_t b) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemcpyAsync(d, s, b, hipMemcpyDeviceToDevice, st_)); }

float HipBackend::free_mem_mb() {
    size_t f = 0, t = 0; HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemGetInfo(&f, &t)); return f / 1048576.0f;
}
float HipBackend::total_mem_mb() {
    size_t f = 0, t = 0; HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemGetInfo(&f, &t)); return t / 1048576.0f;
}
void* HipBackend::get_scratch_raw(const std::string& key, size_t bytes) {
    auto it = scratch_.find(key);
    if (it != scratch_.end() && it->second.second >= bytes) return it->second.first;
    if (it != scratch_.end()) { HIP_CHECK(hipFree(it->second.first)); scratch_.erase(it); }
    void* p = nullptr; HIP_CHECK(hipMalloc(&p, bytes > 0 ? bytes : 4));
    scratch_[key] = {p, bytes};
    return p;
}
float* HipBackend::get_scratch_f32(const std::string& key, size_t count_f32) {
    return (float*)get_scratch_raw(key, count_f32 * sizeof(float));
}

void HipBackend::scatter_cols(Tensor src, Tensor dst, int64_t dst_stride, int64_t dst_off) {
    int64_t src_w = src.shape.back(), M = src.numel() / src_w;
    sxpl_launch_scatter_cols(P16C(src), P16(dst), M, src_w, dst_stride, dst_off, st_);
}
void HipBackend::reciprocal(Tensor x, Tensor y) { sxpl_launch_reciprocal(P16C(x), P16(y), x.numel(), st_); }
void HipBackend::weights_f32_to_bf16(TensorPool& p) {
    for (auto* q : p.params()) {
        Tensor tf(q->w_f32, DType::F32, q->shape), tb(q->w_bf16, DType::BF16, q->shape);
        cast_f32_to_bf16(tf, tb);
    }
}
void HipBackend::zero_grads(TensorPool& p) {
    for (auto* q : p.params()) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemsetAsync(q->dw_f32, 0, q->numel * sizeof(float), st_)); }
}
void HipBackend::cast_f32_to_bf16(Tensor s, Tensor d) { sxpl_launch_cast_f32_bf16(PFC(s), P16(d), d.numel(), st_); }
void HipBackend::cast_bf16_to_f32(Tensor s, Tensor d) { sxpl_launch_cast_bf16_f32(P16C(s), PF(d), s.numel(), st_); }
void HipBackend::accum_bf16_to_f32(Tensor s, Tensor d) { sxpl_launch_accum_bf16_f32(P16C(s), PF(d), s.numel(), st_); }

void HipBackend::zero(Tensor t) {
    if (t.dtype == DType::F32 || t.dtype == DType::I32) { HIP_CHECK(hipSetDevice(dev_)); HIP_CHECK(hipMemsetAsync(t.ptr, 0, t.nbytes(), st_)); }
    else sxpl_launch_fill(t.ptr, 0.0f, t.numel(), dt_code(t.dtype), st_);
}
void HipBackend::fill(Tensor t, float v) { sxpl_launch_fill(t.ptr, v, t.numel(), dt_code(t.dtype), st_); }
void HipBackend::add(Tensor a, Tensor b, Tensor out) { sxpl_launch_add(a.ptr, b.ptr, out.ptr, a.numel(), dt_code(a.dtype), st_); }
void HipBackend::add_(Tensor a, Tensor b) { sxpl_launch_add_(a.ptr, b.ptr, a.numel(), dt_code(a.dtype), st_); }
void HipBackend::sub(Tensor a, Tensor b, Tensor out) { sxpl_launch_sub(a.ptr, b.ptr, out.ptr, a.numel(), dt_code(a.dtype), st_); }
void HipBackend::mul(Tensor a, Tensor b, Tensor out) { sxpl_launch_mul(a.ptr, b.ptr, out.ptr, a.numel(), dt_code(a.dtype), st_); }
void HipBackend::scale(Tensor a, float s, Tensor out) { sxpl_launch_scale(a.ptr, s, out.ptr, a.numel(), dt_code(a.dtype), st_); }
void HipBackend::add_bias(Tensor x, Tensor b, Tensor y) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    sxpl_launch_add_bias(P16C(x), PFC(b), P16(y), M, N, st_);
}
void HipBackend::bias_bwd_accum(Tensor dy, Tensor db) {
    int64_t N = dy.shape.back(), M = dy.numel() / N;
    sxpl_launch_bias_bwd(P16C(dy), PF(db), M, N, st_);
}
void HipBackend::sum_cols(Tensor x, Tensor out) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    sxpl_launch_sum_cols(P16C(x), P16(out), M, N, st_);
}
void HipBackend::mul_rows(Tensor a, Tensor b_vec, Tensor out) {
    int64_t N = a.shape.back(), M = a.numel() / N;
    sxpl_launch_mul_rows(P16C(a), P16C(b_vec), P16(out), M, N, st_);
}
void HipBackend::mul_cols(Tensor a, Tensor b_vec, Tensor out) {
    int64_t N = a.shape.back(), M = a.numel() / N;
    sxpl_launch_mul_cols(P16C(a), P16C(b_vec), P16(out), M, N, st_);
}
void HipBackend::sigmoid(Tensor x, Tensor y) { sxpl_launch_sigmoid(P16C(x), P16(y), x.numel(), st_); }
void HipBackend::sigmoid_bwd(Tensor dy, Tensor y, Tensor dx) { sxpl_launch_sigmoid_bwd(P16C(dy), P16C(y), P16(dx), dy.numel(), st_); }
void HipBackend::silu(Tensor x, Tensor y) { sxpl_launch_silu(P16C(x), P16(y), x.numel(), st_); }
void HipBackend::silu_bwd(Tensor dy, Tensor x, Tensor dx) { sxpl_launch_silu_bwd(P16C(dy), P16C(x), P16(dx), x.numel(), st_); }
void HipBackend::softmax_rows(Tensor x, Tensor y) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    sxpl_launch_softmax_rows(P16C(x), P16(y), M, N, st_);
}
void HipBackend::softmax_bwd(Tensor dy, Tensor y, Tensor dx) {
    int64_t N = dy.shape.back(), M = dy.numel() / N;
    sxpl_launch_softmax_bwd(P16C(dy), P16C(y), P16(dx), M, N, st_);
}
void HipBackend::concat_last(const std::vector<Tensor>& xs, Tensor out) {
    int64_t c[4] = {0, 0, 0, 0};
    const uint16_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 4 && i < (int)xs.size(); ++i) { c[i] = xs[i].shape.back(); p[i] = P16C(xs[i]); }
    int64_t M = out.numel() / out.shape.back();
    sxpl_launch_concat_last(p[0], p[1], p[2], p[3], (int)xs.size(), c[0], c[1], c[2], c[3], M, P16(out), st_);
}
void HipBackend::concat_last_bwd(Tensor dy, std::vector<Tensor>& dxs) {
    int64_t total_c = dy.shape.back();
    int64_t M = dy.numel() / total_c;
    int64_t off = 0;
    for (auto& d : dxs) {
        int64_t dc = d.shape.back();
        // contiguous copy per row: use split_rows_copy from dy into contiguous temp then copy_d2d? dy is contiguous:
        // rows of d have stride dc (contiguous dst) and stride total_c in dy -> split_rows_copy handles exactly that!
        sxpl_launch_split_rows_copy(P16C(dy) + off, total_c, 0, P16(d), M, dc, st_);
        off += dc;
    }
}
void HipBackend::split_rows_copy(Tensor src, int64_t src_stride, int64_t src_off, Tensor dst) {
    int64_t cols = dst.shape.back(), M = dst.numel() / cols;
    sxpl_launch_split_rows_copy(P16C(src), src_stride, src_off, P16(dst), M, cols, st_);
}

void HipBackend::rmsnorm(Tensor x, Tensor w, Tensor y, Tensor rstd, float eps) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    sxpl_launch_rmsnorm_fwd(P16C(x), PFC(w), P16(y), PF(rstd), M, N, eps, st_);
}
void HipBackend::rmsnorm_bwd(Tensor dy, Tensor x, Tensor w, Tensor rstd, Tensor dx, Tensor dw) {
    int64_t N = x.shape.back(), M = x.numel() / N;
    float* rs = get_scratch_f32("rmsnorm_rowsum", M);
    sxpl_launch_rmsnorm_rowsum(P16C(dy), P16C(x), PFC(w), rs, M, N, st_);
    sxpl_launch_rmsnorm_dx_dw(P16C(dy), P16C(x), PFC(w), PF(rstd), rs, P16(dx), PF(dw), M, N, st_);
}

void HipBackend::rational_fwd(Tensor u, Tensor a, Tensor b, Tensor g, Tensor sh, Tensor out, float den_floor) {
    int64_t C = u.shape.back(), M = u.numel() / C, G = a.shape[0];
    static const bool rat_tl_on = []() {
        const char* e = std::getenv("SXPL_TILELANG_RAT");
        return !(e && std::atoi(e) == 0);
    }();
    if (tilelang_codegen_on() && rat_tl_on) {
        sxpl_launch_tl_rational_fwd(P16C(u), PFC(a), PFC(b), PFC(g), PFC(sh), P16(out), M, C, (int)G, den_floor, st_);
    } else {
        sxpl_launch_rational_fwd(P16C(u), PFC(a), PFC(b), PFC(g), PFC(sh), P16(out), M, C, (int)G, den_floor, st_);
    }
}
void HipBackend::rational_bwd(Tensor dout, Tensor u, Tensor a, Tensor b, Tensor g, Tensor sh,
                              Tensor du, Tensor da, Tensor db, Tensor dg, Tensor dsh, float den_floor) {
    int64_t C = u.shape.back(), M = u.numel() / C, G = a.shape[0];
    sxpl_launch_rational_bwd(P16C(dout), P16C(u), PFC(a), PFC(b), PFC(g), PFC(sh),
                             P16(du), PF(da), PF(db), PF(dg), PF(dsh), M, C, (int)G, den_floor, st_);
}
void HipBackend::dar_route_loss(Tensor p, Tensor util, float lam_util, float lam_cov, float lam_budget,
                                float target_p2, Tensor loss_f32_out, Tensor dp_out) {
    int B = (int)p.shape[0], N = (int)p.shape[1];
    fill(loss_f32_out, 0.0f);
    sxpl_launch_dar_route_loss(P16C(p), P16C(util), B, N, lam_util, lam_cov, lam_budget, target_p2,
                               PF(loss_f32_out), P16(dp_out), st_);
}
void HipBackend::rational_den_stats(Tensor u, Tensor a, Tensor b, float den_floor, float& min_den, float& mean_den) {
    int64_t C = u.shape.back(), M = u.numel() / C, G = a.shape[0];
    float* bufs = get_scratch_f32("rat_den_stats", 2);
    uint32_t max_bits = 0x7F7FFFFF; // max positive float
    HIP_CHECK(hipSetDevice(dev_));
    HIP_CHECK(hipMemcpyAsync(&bufs[0], &max_bits, 4, hipMemcpyHostToDevice, st_));
    HIP_CHECK(hipMemsetAsync(&bufs[1], 0, 4, st_));
    sxpl_launch_rational_den_stats(P16C(u), PFC(a), PFC(b), &bufs[0], &bufs[1], M, C, (int)G, den_floor, st_);
    uint32_t min_bits = 0; float sum_den = 0;
    HIP_CHECK(hipMemcpyAsync(&min_bits, &bufs[0], 4, hipMemcpyDeviceToHost, st_));
    HIP_CHECK(hipMemcpyAsync(&sum_den, &bufs[1], 4, hipMemcpyDeviceToHost, st_));
    HIP_CHECK(hipStreamSynchronize(st_));
    std::memcpy(&min_den, &min_bits, 4);
    mean_den = sum_den / (float)(M * C);
}

// Linear: Y[M,N] = X[M,K] W[N,K]^T  (W shape [N,K], row-major)
void HipBackend::linear_fwd(Tensor x, Tensor w, Tensor y) {
    int N = (int)w.shape[0], K = (int)w.shape[1], M = (int)(x.numel() / K);
    gemm_bf16(h_, rocblas_operation_transpose, rocblas_operation_none,
              N, M, K, w.ptr, rocblas_datatype_bf16_r, K,
              x.ptr, rocblas_datatype_bf16_r, K,
              y.ptr, rocblas_datatype_bf16_r, N, 0.0f);
}
// dX[M,K] = dY[M,N] * W[N,K]
void HipBackend::linear_dgrad(Tensor dy, Tensor w, Tensor dx) {
    int K = (int)dx.shape.back(), N = (int)dy.shape.back(), M = (int)(dy.numel() / N);
    gemm_bf16(h_, rocblas_operation_none, rocblas_operation_none,
              K, M, N, w.ptr, rocblas_datatype_bf16_r, K,
              dy.ptr, rocblas_datatype_bf16_r, N,
              dx.ptr, rocblas_datatype_bf16_r, K, 0.0f);
}
// dW[N,K] += dY[M,N]^T * X[M,K]  (FP32 output accumulate)
void HipBackend::linear_wgrad_accum(Tensor dy, Tensor x, Tensor dw) {
    int N = (int)dy.shape.back(), K = (int)x.shape.back(), M = (int)(dy.numel() / N);
    gemm_bf16(h_, rocblas_operation_none, rocblas_operation_transpose,
              K, N, M, x.ptr, rocblas_datatype_bf16_r, K,
              dy.ptr, rocblas_datatype_bf16_r, N,
              dw.ptr, rocblas_datatype_f32_r, K, 1.0f);
}
void HipBackend::linear_wgrad_accum_fast(Tensor dy, Tensor x, Tensor dw) {
    int N = (int)dy.shape.back(), K = (int)x.shape.back(), M = (int)(dy.numel() / N);
    uint16_t* tmp = (uint16_t*)get_scratch_raw("wgrad_fast_bf16_tmp", (size_t)N * (size_t)K * 2);
    gemm_bf16(h_, rocblas_operation_none, rocblas_operation_transpose,
              K, N, M, x.ptr, rocblas_datatype_bf16_r, K,
              dy.ptr, rocblas_datatype_bf16_r, N,
              tmp, rocblas_datatype_bf16_r, K, 0.0f);
    sxpl_launch_add_bf16_to_f32(tmp, (float*)dw.ptr, (int64_t)N * K, st_);
}
// bmm_nt: a [B,M,K], b [B,N,K] -> out [B,M,N] = a[b] b[b]^T
void HipBackend::bmm_nt(Tensor a, Tensor b, Tensor out) {
    int B = (int)a.shape[0], M = (int)a.shape[1], K = (int)a.shape[2], N = (int)b.shape[1];
    bmm_bf16(h_, rocblas_operation_transpose, rocblas_operation_none,
             N, M, K, b.ptr, K, (int64_t)N * K,
             a.ptr, K, (int64_t)M * K,
             out.ptr, N, (int64_t)M * N, B);
}
// bmm_nn: a [B,M,K], b [B,K,N] -> out [B,M,N] = a[b] b[b]
void HipBackend::bmm_nn(Tensor a, Tensor b, Tensor out) {
    int B = (int)a.shape[0], M = (int)a.shape[1], K = (int)a.shape[2], N = (int)b.shape[2];
    bmm_bf16(h_, rocblas_operation_none, rocblas_operation_none,
             N, M, K, b.ptr, N, (int64_t)K * N,
             a.ptr, K, (int64_t)M * K,
             out.ptr, N, (int64_t)M * N, B);
}
// bmm_tn: a [B,K,M], b [B,K,N] -> out [B,M,N] = a[b]^T b[b]
void HipBackend::bmm_tn(Tensor a, Tensor b, Tensor out) {
    int B = (int)a.shape[0], K = (int)a.shape[1], M = (int)a.shape[2], N = (int)b.shape[2];
    // out_rm[M,N] = a_rm^T @ b_rm (a [B,K,M], b [B,K,N]) -> col-major C_cm[N,M] = (opA[N,K]) @ (opB[K,M])
    // opA = S_b (none, lda=N); opB = S_a^T (transpose on S_a [M,K] with ld=M, ldb=M >= n_blas=M)
    bmm_bf16(h_, rocblas_operation_none, rocblas_operation_transpose,
             N, M, K, b.ptr, N, (int64_t)K * N,
             a.ptr, M, (int64_t)K * M,
             out.ptr, N, (int64_t)M * N, B);
}

void HipBackend::embedding_fwd(Tensor w, Tensor ids, Tensor out) {
    int64_t D = w.shape.back(), M = ids.numel();
    sxpl_launch_embedding_fwd(P16C(w), PIC(ids), P16(out), M, D, st_);
}
void HipBackend::embedding_bwd_accum(Tensor d_emb, Tensor ids, Tensor dw) {
    int64_t D = d_emb.shape.back(), M = ids.numel();
    sxpl_launch_embedding_bwd(P16C(d_emb), PIC(ids), PF(dw), M, D, st_);
}
void HipBackend::ce_loss_and_dlogits(Tensor logits, Tensor targets, Tensor pred, Tensor loss_sum, Tensor dlogits, float inv_count) {
    int64_t V = logits.shape.back(), M = logits.numel() / V;
    HIP_CHECK(hipSetDevice(dev_));
    HIP_CHECK(hipMemsetAsync(loss_sum.ptr, 0, sizeof(float), st_));
    sxpl_launch_ce_loss_dlogits(P16C(logits), PIC(targets), PI(pred), PF(loss_sum), P16(dlogits), M, V, inv_count, st_);
}

void HipBackend::dwconv_causal_fwd(Tensor x, Tensor kw, Tensor bias, Tensor out, int dil) {
    int64_t B = x.shape[0], T = x.shape[1], C = x.shape[2], Kw = kw.shape[1];
    sxpl_launch_dwconv_fwd(P16C(x), P16C(kw), PFC(bias), P16(out), B, T, C, (int)Kw, dil, st_);
}
void HipBackend::dwconv_causal_bwd(Tensor dy, Tensor x, Tensor kw, Tensor dx, Tensor dkw, Tensor db, int dil) {
    int64_t B = dy.shape[0], T = dy.shape[1], C = dy.shape[2], Kw = kw.shape[1];
    sxpl_launch_dwconv_dx(P16C(dy), P16C(kw), P16(dx), B, T, C, (int)Kw, dil, st_);
    sxpl_launch_dwconv_dkw(P16C(dy), P16C(x), PF(dkw), PF(db), B, T, C, (int)Kw, dil, st_);
}
void HipBackend::causal_scan_fwd(Tensor lam, Tensor u, Tensor m_out) {
    int64_t B = lam.shape[0], T = lam.shape[1], D = lam.shape[2];
    sxpl_launch_causal_scan_fwd(P16C(lam), P16C(u), P16(m_out), B, T, D, st_);
}
void HipBackend::causal_scan_bwd(Tensor d_m, Tensor lam, Tensor u, Tensor m_out, Tensor d_lam, Tensor d_u) {
    int64_t B = lam.shape[0], T = lam.shape[1], D = lam.shape[2];
    sxpl_launch_causal_scan_bwd(P16C(d_m), P16C(lam), P16C(m_out), P16C(u), P16(d_lam), P16(d_u), B, T, D, st_);
}

void HipBackend::sphere_project(Tensor x, Tensor out, float eps) {
    sxpl_launch_sphere_project(P16C(x), P16(out), x.numel() / 3, eps, st_);
}
void HipBackend::sphere_project_bwd(Tensor dx_hat, Tensor x_tilde, Tensor dx_tilde, float eps) {
    sxpl_launch_sphere_project_bwd(P16C(dx_hat), P16C(x_tilde), P16(dx_tilde), dx_tilde.numel() / 3, eps, st_);
}
void HipBackend::anchor_soft_assign(Tensor x_hat, Tensor anchors, Tensor s_fold, float tau, Tensor* hard) {
    int64_t M = s_fold.numel() / s_fold.shape.back(); int G = (int)s_fold.shape.back();
    sxpl_launch_anchor_soft_assign(P16C(x_hat), PFC(anchors), P16(s_fold), hard ? PI(*hard) : nullptr, M, G, tau, st_);
}
void HipBackend::anchor_soft_assign_bwd(Tensor ds, Tensor s_fold, Tensor x_hat, Tensor anchors, Tensor dx_hat, Tensor danchors, float tau) {
    int64_t M = s_fold.numel() / s_fold.shape.back(); int G = (int)s_fold.shape.back();
    sxpl_launch_anchor_soft_assign_bwd(P16C(ds), P16C(s_fold), P16C(x_hat), PFC(anchors), P16(dx_hat), PF(danchors), M, G, tau, st_);
}

void HipBackend::pair_cfd_loss(Tensor logits, Tensor targets, int P_half, int S, int slot, float margin, float gscale,
                               Tensor loss_out, Tensor dlogits) {
    int B = (int)logits.shape[0] / S, V = (int)logits.shape[1];
    fill(loss_out, 0.0f);
    zero(dlogits);
    sxpl_launch_pair_cfd_loss(P16C(logits), PIC(targets), B, S, V, P_half, slot, margin, gscale,
                              PF(loss_out), P16(dlogits), st_);
}
void HipBackend::pair_cf_sens_loss(Tensor logits, Tensor rt, Tensor targets, Tensor pair_slots,
                                   int P_half, int S, int V, int Ds, float margin, float delta,
                                   float gscale_cf, float gscale_sens, Tensor loss_out, Tensor dlogits, Tensor dr) {
    int B = (int)logits.shape[0] / S;
    fill(loss_out, 0.0f);
    zero(dlogits);
    if (gscale_sens > 0.f) zero(dr);
    sxpl_launch_pair_cf_sens_loss(P16C(logits), P16C(rt), PIC(targets), PIC(pair_slots), B, S, V, Ds, P_half,
                                  margin, delta, gscale_cf, gscale_sens, PF(loss_out), P16(dlogits), P16(dr), st_);
}
void HipBackend::stable_overflow(Tensor H, Tensor loss_out, Tensor factor_out, float r_max) {
    int B = (int)H.shape[0];
    fill(loss_out, 0.0f);
    sxpl_launch_stable_overflow_fwd(P16C(H), PF(loss_out), PF(factor_out), B, H.numel() / B, r_max, st_);
}
void HipBackend::stable_overflow_bwd(Tensor H, Tensor factor, Tensor dH, float gscale) {
    int B = (int)H.shape[0];
    sxpl_launch_stable_overflow_bwd(P16C(H), PFC(factor), P16(dH), B, H.numel() / B, gscale, st_);
}
void HipBackend::ast_dast_soft_agg(Tensor es, Tensor xq, Tensor h_all, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                                   float tau, Tensor m_soft_out) {
    int B = (int)es.shape[0], N = (int)es.shape[1], A = (int)act_idx.shape[1];
    sxpl_launch_ast_dast_soft_agg(P16C(es), P16C(xq), P16C(h_all), PIC(act_idx), PIC(cand_s), PIC(cand_x),
                                  B, A, N, (int)cand_s.shape[1], (int)cand_x.shape[1], tau, P16(m_soft_out), st_);
}
void HipBackend::ast_dast_soft_agg_bwd(Tensor grad_m, Tensor es, Tensor xq, Tensor h_all, Tensor act_idx,
                                       Tensor cand_s, Tensor cand_x, float tau, Tensor des32, Tensor dxq32) {
    int B = (int)es.shape[0], N = (int)es.shape[1], A = (int)act_idx.shape[1];
    sxpl_launch_ast_dast_soft_agg_bwd(P16C(grad_m), P16C(es), P16C(xq), P16C(h_all), PIC(act_idx), PIC(cand_s), PIC(cand_x),
                                      B, A, N, (int)cand_s.shape[1], (int)cand_x.shape[1], tau, PF(des32), PF(dxq32), st_);
}
void HipBackend::ast_select_neighbors(Tensor pos, Tensor es, Tensor xq, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                                      int k_g, int k_s, int k_x, Tensor nbr) {
    int B = (int)pos.shape[0], N = (int)pos.shape[1], A = (int)act_idx.shape[1];
    sxpl_launch_ast_select_neighbors(P16C(pos), P16C(es), P16C(xq), PIC(act_idx), PIC(cand_s), PIC(cand_x),
                                     B, A, N, k_g, k_s, k_x, (int)cand_s.shape[1], (int)cand_x.shape[1], PI(nbr), st_);
}
void HipBackend::ast_edge_feat(Tensor nbr, Tensor act_idx, Tensor pos, Tensor z, Tensor es, Tensor xq, int k_g, int k_s, Tensor out) {
    int B = (int)pos.shape[0], N = (int)pos.shape[1], A = (int)act_idx.shape[1], K = (int)nbr.shape[2];
    sxpl_launch_ast_edge_feat(PIC(nbr), PIC(act_idx), P16C(pos), P16C(z), P16C(es), P16C(xq), B, A, N, K, k_g, k_s, P16(out), st_);
}
void HipBackend::ast_edge_feat_bwd(Tensor d_edge_feat, Tensor nbr, Tensor act_idx, Tensor pos, Tensor z, Tensor es, Tensor xq,
                                   Tensor rev_off, Tensor rev_edges, int n_nodes, int k_g, int k_s,
                                   Tensor dpos, Tensor dz, Tensor des, Tensor dxq) {
    int B = (int)pos.shape[0], N = n_nodes, A = (int)act_idx.shape[1], K = (int)nbr.shape[2];
    memset_raw(dpos.ptr, 0, dpos.nbytes());
    memset_raw(dz.ptr, 0, dz.nbytes());
    memset_raw(des.ptr, 0, des.nbytes());
    memset_raw(dxq.ptr, 0, dxq.nbytes());
    sxpl_launch_ast_edge_feat_bwd_i(P16C(d_edge_feat), PIC(nbr), PIC(act_idx), P16C(pos), P16C(z), P16C(es), P16C(xq),
                                    B, A, N, K, k_g, k_s, PF(dpos), PF(dz), PF(des), PF(dxq), st_);
    sxpl_launch_ast_edge_feat_bwd_j(P16C(d_edge_feat), PIC(nbr), PIC(act_idx), P16C(pos), P16C(z), P16C(es), P16C(xq),
                                    PIC(rev_off), PIC(rev_edges), B, A, N, K, k_g, k_s, PF(dpos), PF(dz), PF(des), PF(dxq), st_);
}
void HipBackend::ast_edge_curv(Tensor pos, Tensor act_idx, Tensor nbr, Tensor out) {
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], K = (int)nbr.shape[2];
    int N = (int)pos.shape[1];
    HIP_CHECK(hipSetDevice(dev_));
    sxpl_launch_ast_edge_curv(P16C(pos), PIC(act_idx), PIC(nbr), B, A, N, K, P16(out), st_);
}

void HipBackend::gate_residual_fwd(Tensor h, Tensor mr, Tensor rdn, Tensor trpre, Tensor out, float s, float rw) {
    int64_t D = h.shape.back(), M = h.numel() / D;
    if (tilelang_codegen_on()) {
        sxpl_launch_tl_gate_residual_fwd(P16C(h), P16C(mr), P16C(rdn), P16C(trpre), P16(out), M, D, s, rw, st_);
    } else {
        sxpl_launch_gate_residual_fwd(P16C(h), P16C(mr), P16C(rdn), P16C(trpre), P16(out), M, D, s, rw, st_);
    }
}
void HipBackend::gate_residual_bwd(Tensor dout, Tensor mr, Tensor rdn, Tensor trpre, Tensor dmr, Tensor drdn, Tensor dtrpre, float s, float rw) {
    int64_t D = dout.shape.back(), M = dout.numel() / D;
    sxpl_launch_gate_residual_bwd(P16C(dout), P16C(mr), P16C(rdn), P16C(trpre), P16(dmr), P16(drdn), P16(dtrpre), M, D, s, rw, st_);
}
void HipBackend::delta_lerp_fwd(Tensor h_old, Tensor h_k, Tensor pre, Tensor out) {
    sxpl_launch_delta_lerp_fwd(P16C(h_old), P16C(h_k), P16C(pre), P16(out), h_old.numel(), st_);
}
void HipBackend::delta_lerp_bwd(Tensor dout, Tensor h_old, Tensor h_k, Tensor pre, Tensor dh_old, Tensor dh_k, Tensor dpre) {
    sxpl_launch_delta_lerp_bwd(P16C(dout), P16C(h_old), P16C(h_k), P16C(pre), P16(dh_old), P16(dh_k), P16(dpre), dout.numel(), st_);
}
void HipBackend::curv_add_fwd(Tensor curv, Tensor w, Tensor x, Tensor out) {
    HIP_CHECK(hipSetDevice(dev_));
    int64_t D = x.shape.back(), E = x.numel() / D;
    if (tilelang_codegen_on()) {
        sxpl_launch_tl_curv_add_fwd(P16C(curv), P16C(w), P16C(x), P16(out), E, D, st_);
    } else {
        sxpl_launch_curv_add_fwd(P16C(curv), P16C(w), P16C(x), P16(out), E, D, st_);
    }
}
void HipBackend::curv_add_bwd(Tensor dout, Tensor curv, Tensor dw_acc) {
    HIP_CHECK(hipSetDevice(dev_));
    int64_t D = dout.shape.back(), E = dout.numel() / D;
    sxpl_launch_curv_add_bwd(P16C(dout), P16C(curv), PF(dw_acc), E, D, st_);
}
void HipBackend::dual_update_fwd(Tensor S_old, Tensor F_old, Tensor h_k, Tensor pre, Tensor v_split, Tensor a_slow,
                                 Tensor a_fast, Tensor outS, Tensor outF) {
    HIP_CHECK(hipSetDevice(dev_));
    int64_t D = h_k.shape.back(), M = h_k.numel() / D;
    sxpl_launch_dual_update_fwd(P16C(S_old), P16C(F_old), P16C(h_k), P16C(pre), PFC(v_split), PFC(a_slow), PFC(a_fast),
                                P16(outS), P16(outF), M, D, st_);
}
void HipBackend::dual_update_bwd(Tensor gS, Tensor gF, Tensor S_old, Tensor F_old, Tensor h_k, Tensor pre,
                                 Tensor v_split, Tensor a_slow, Tensor a_fast,
                                 Tensor dS, Tensor dF, Tensor dhk, Tensor dpre, Tensor dw_v, Tensor dw_as, Tensor dw_af) {
    HIP_CHECK(hipSetDevice(dev_));
    int64_t D = h_k.shape.back(), M = h_k.numel() / D;
    sxpl_launch_dual_update_bwd(P16C(gS), P16C(gF), P16C(S_old), P16C(F_old), P16C(h_k), P16C(pre),
                                PFC(v_split), PFC(a_slow), PFC(a_fast), P16(dS), P16(dF), P16(dhk), P16(dpre),
                                PF(dw_v), PF(dw_as), PF(dw_af), M, D, st_);
}
void HipBackend::ast_build_reverse_csr(Tensor nbr, int n_nodes, Tensor rev_off, Tensor rev_edges) {
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], K = (int)nbr.shape[2];
    int A_K = A * K, total_edges = B * A_K;
    memset_raw(rev_off.ptr, 0, (size_t)B * (n_nodes + 1) * 4);
    int32_t* cursor = (int32_t*)get_scratch_raw("csr_cursor", (size_t)B * (n_nodes + 2) * 4);
    sxpl_launch_ast_csr_count(PIC(nbr), total_edges, A_K, n_nodes, PI(rev_off), st_);
    sxpl_launch_ast_csr_scan_copy(B, n_nodes, A_K, PI(rev_off), cursor, st_);
    // fill expects cursor_mut as per-(b,g) running offset starting at rev_off[b*(N+1)+g]: copy rev_off to cursor_mut area? scan_copy already wrote cursor!
    sxpl_launch_ast_csr_fill(PIC(nbr), B, A_K, n_nodes, cursor, PI(rev_edges), st_);
}
void HipBackend::ast_agg_fwd(Tensor h_all, Tensor nbr, Tensor w_edge, Tensor w_rel, Tensor d_rel, Tensor agg_cat, int k_g, int k_s) {
    int B = (int)nbr.shape[0], N = (int)h_all.shape[1], A = (int)nbr.shape[1], Ds = (int)h_all.shape[2], K = (int)nbr.shape[2];
    sxpl_launch_ast_agg_fwd(P16C(h_all), PIC(nbr), P16C(w_edge), P16C(w_rel), P16C(d_rel), P16(agg_cat), B, A, N, Ds, K, k_g, k_s, st_);
}
void HipBackend::ast_agg_bwd(Tensor dagg_cat, Tensor h_all, Tensor nbr, Tensor w_edge, Tensor w_rel, Tensor d_rel,
                             Tensor rev_off, Tensor rev_edges, int n_nodes, int k_g, int k_s,
                             Tensor dh_all_f32, Tensor dw_edge, Tensor dw_rel, Tensor dd_rel_f32) {
    int B = (int)nbr.shape[0], A = (int)nbr.shape[1], Ds = (int)h_all.shape[2], K = (int)nbr.shape[2];
    int E = B * A * K;
    // v0.2 P1-2 profiling: env-gated stage timers for the dominant backward node (shape [B*A, 3*Ds]).
    static bool agg_timing = (std::getenv("SXPL_AGG_TIMING") != nullptr);
    static int agg_timing_calls = 0;
    if (agg_timing) { hipStreamSynchronize(st_); ++agg_timing_calls; } // drain prior queued work BEFORE timing stage 1
    auto tprev = std::chrono::steady_clock::now();
    auto tmark = [&](const char* stage) {
        if (!agg_timing) return;
        hipStreamSynchronize(st_);
        auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - tprev).count();
        printf("[AGG-TIMING] call=%d E=%d Ds=%d stage=%-18s %.3f ms\n", agg_timing_calls, E, Ds, stage, ms);
        fflush(stdout);
        tprev = now;
    };
    // v0.4 FFE Stage-B AST-FP (default ON; SXPL_AST_FP=0 falls back to the legacy 6-stage chain for A/B).
    static int ast_fp_mode = []() {
        const char* e = std::getenv("SXPL_AST_FP");
        return (e && std::atoi(e) == 0) ? 0 : 1;
    }();
    if (ast_fp_mode) {
        sxpl_launch_ast_fp_bwd(P16C(dagg_cat), P16C(h_all), PIC(nbr), P16C(w_edge), P16C(w_rel), P16C(d_rel),
                               PIC(rev_off), PIC(rev_edges), PF(dh_all_f32), P16(dw_edge), P16(dw_rel), PF(dd_rel_f32),
                               B, A, n_nodes, Ds, K, k_g, k_s, st_);
        tmark("fp_all3");
        return;
    }
    uint16_t* M_edge = (uint16_t*)get_scratch_raw("ast_M_edge", (size_t)E * Ds * 2);
    uint16_t* K_edge = (uint16_t*)get_scratch_raw("ast_K_edge", (size_t)E * Ds * 2);
    uint16_t* V_edge = (uint16_t*)get_scratch_raw("ast_V_edge", (size_t)E * Ds * 2);
    Tensor t_M(M_edge, DType::BF16, {E, Ds});
    Tensor t_K(K_edge, DType::BF16, {E, Ds});
    // v0.2 P1-2 A/B result: rocBLAS skinny-K path is FASTER in steady state (0.31 ms) than the custom fused kernel (0.62 ms).
    // Default = old rocBLAS path; set SXPL_AGG_NEW_DGRAD=1 to use the fused k_ast_M_edge kernel (kept for A/B).
    static bool agg_new_dgrad = (std::getenv("SXPL_AGG_NEW_DGRAD") != nullptr);
    if (agg_new_dgrad) sxpl_launch_ast_M_edge(P16C(w_rel), P16C(d_rel), (uint16_t*)t_M.ptr, E, Ds, st_);
    else linear_dgrad(w_rel, d_rel, t_M);
    tmark("1_linear_dgrad");
    // v0.2 P1-2 A/B: fused single kernel measured 6.66 ms/chunk vs old 3-kernel path 6.25 ms (per-edge block reduces
    // outweigh the saved V_edge traffic) -> default = old 3-kernel path; SXPL_AGG_FUSED_KV=1 opts into the fused kernel.
    static bool agg_fused_kv = (std::getenv("SXPL_AGG_FUSED_KV") != nullptr);
    if (agg_fused_kv) {
        sxpl_launch_ast_kv_dwedge_dwrel(P16C(dagg_cat), P16C(w_edge), P16C(h_all), PIC(nbr), P16C(t_M), P16C(d_rel),
                                        K_edge, P16(dw_edge), P16(dw_rel), B, A, Ds, K, k_g, k_s, n_nodes, st_);
        tmark("2_fused_kv_dwedge_dwrel");
    } else {
        uint16_t* V_edge = (uint16_t*)get_scratch_raw("ast_V_edge", (size_t)E * Ds * 2);
        sxpl_launch_ast_compute_KV(P16C(dagg_cat), P16C(w_edge), P16C(h_all), PIC(nbr), K_edge, V_edge, B, A, Ds, K, k_g, k_s, n_nodes, st_);
        tmark("2_compute_KV");
        sxpl_launch_ast_dw_edge_VM(V_edge, M_edge, P16(dw_edge), E, Ds, st_);
        tmark("3_dw_edge_VM");
        Tensor t_dwr(dw_rel.ptr, DType::BF16, {E, 7});
        linear_fwd(t_K, d_rel, t_dwr); // dw_rel[e,r] = sum_d K_edge[e,d] * d_rel[r,d] = t_K @ d_rel^T ([E,Ds]@[7,Ds]^T)
        tmark("4_linear_fwd_dwrel");
    }
    // v0.2 P1-2: fused split-K atomic kernel for dd_rel (was rocBLAS F32-out wgrad 5.27 ms/chunk).
    sxpl_launch_ast_ddrel(P16C(w_rel), K_edge, (float*)dd_rel_f32.ptr, E, Ds, st_); // dd_rel[r,d] += sum_e w_rel[e,r] * K_edge[e,d]
    tmark("5_wgrad_ddrel");
    sxpl_launch_ast_dh_exact(M_edge, P16C(dagg_cat), P16C(w_edge), PIC(rev_off), PIC(rev_edges), k_g, k_s,
                             PF(dh_all_f32), B, n_nodes, A, Ds, K, st_); // overwrites dh_all_f32
    tmark("6_dh_exact");
}

void HipBackend::age_select_active(Tensor scores, int A, Tensor out) {
    int B = (int)scores.shape[0], N = (int)scores.shape[1];
    sxpl_launch_age_select_active(P16C(scores), PI(out), B, N, A, st_);
}
void HipBackend::gather_nodes(Tensor full, Tensor idx, Tensor out) {
    int B = (int)full.shape[0], N = (int)full.shape[1], M = (int)idx.shape[1], Ds = (int)full.shape[2];
    sxpl_launch_gather_nodes(P16C(full), PIC(idx), P16(out), B, N, M, Ds, st_);
}
void HipBackend::scatter_set_nodes(Tensor full, Tensor idx, Tensor vals) {
    int B = (int)full.shape[0], N = (int)full.shape[1], M = (int)idx.shape[1], Ds = (int)full.shape[2];
    sxpl_launch_scatter_set_nodes(P16(full), PIC(idx), P16C(vals), B, N, M, Ds, st_);
}

// Doc 10.3 named structural interface
void HipBackend::rational_sxpl(Tensor input, Tensor ast, Tensor overlap, Tensor output) {
    Tensor u = input; // expects preallocated BF16 buffers from caller's pool via temporary views? We allocate temporary device tensors (external API, not inner loop)
    int64_t M = input.numel() / input.shape.back(), C = input.shape.back();
    Tensor t_u(nullptr, DType::BF16, {M, C});
    Tensor t_o(nullptr, DType::BF16, {M, C});
    t_u.ptr = malloc_raw(t_u.nbytes()); t_o.ptr = malloc_raw(t_o.nbytes());
    Tensor t_tmp = t_u; Tensor t_u2 = t_u;
    add(input, ast, t_u); add_(t_u, overlap);
    // normalize u -> x in [-1,1]: reuse rational builtin normalization by feeding t_u directly (rational_fwd normalizes input internally!)
    float* a = (float*)malloc_raw(5 * 4 * 4); float* b = (float*)malloc_raw(5 * 4 * 4);
    float* g = (float*)malloc_raw(C * 4); float* sh = (float*)malloc_raw(C * 4);
    std::vector<float> ha(20, 0.0f), hb(20, 0.0f), hg(C, 1.0f), hsh(C, 0.0f);
    for (int gg = 0; gg < 4; ++gg) { ha[gg * 5 + 1] = 1.0f; hb[gg * 5 + 0] = 0.46f; }
    copy_h2d(a, ha.data(), ha.size() * 4); copy_h2d(b, hb.data(), hb.size() * 4);
    copy_h2d(g, hg.data(), hg.size() * 4); copy_h2d(sh, hsh.data(), hsh.size() * 4);
    Tensor ta(a, DType::F32, {4, 5}), tb(b, DType::F32, {4, 5}), tg(g, DType::F32, {C}), tsh(sh, DType::F32, {C});
    rational_fwd(t_u, ta, tb, tg, tsh, t_o, 0.05f);
    copy_d2d(output.ptr, t_o.ptr, t_o.nbytes());
    free_raw(t_u.ptr); free_raw(t_o.ptr);
    free_raw(a); free_raw(b); free_raw(g); free_raw(sh);
}
void HipBackend::folding_map(Tensor coordinates, Tensor latent, Tensor folded) {
    sphere_project(coordinates, folded, 1e-6f);
}
void HipBackend::overlap_reduce(Tensor states, Tensor groups, Tensor output) {
    int B = (int)states.shape[0], N = (int)states.shape[1], Ds = (int)states.shape[2], G = (int)output.shape[1];
    sxpl_launch_overlap_reduce(P16C(states), PIC(groups), P16(output), B, N, G, Ds, st_);
}
void HipBackend::propagate(Tensor states, Tensor topology, Tensor output) {
    int B = (int)states.shape[0], N = (int)states.shape[1], Ds = (int)states.shape[2], K = (int)topology.shape[2];
    sxpl_launch_propagate_mean(P16C(states), PIC(topology), P16(output), B, N, K, Ds, st_);
}

} // namespace sxpl

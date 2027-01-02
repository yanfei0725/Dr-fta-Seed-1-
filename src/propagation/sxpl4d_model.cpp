#include "propagation/sxpl4d_model.hpp"
#include "core/sxw.hpp"
#include "hip/hip_backend.hpp"
#include "core/hip_kernel_api.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <set>

namespace sxpl {

namespace {

using Var = ModelAutograd::Var;

static std::vector<float> randn_vec(int64_t n, uint64_t seed, float stdv) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, stdv);
    std::vector<float> v((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = nd(rng);
    return v;
}

static void upload_param_f32(Backend* b, ParamTensor* p, const std::vector<float>& vals) {
    if (b->type() == DeviceType::CPU) std::memcpy(p->w_f32, vals.data(), (size_t)p->numel * 4);
    else b->upload_f32(Tensor(p->w_f32, DType::F32, p->shape), vals.data());
}

static ParamTensor* add_mat_p(TensorPool& pool, const std::string& name, int R, int C, int gid, const std::string& mod) {
    return pool.add_param(name, {(int64_t)R, (int64_t)C}, gid, mod, 1, R, C);
}
static ParamTensor* add_vec_p(TensorPool& pool, const std::string& name, int64_t n, const std::string& mod, int gid = 4) {
    return pool.add_param(name, {n}, gid, mod, 0, 1, 1024);
}
static ParamTensor* add_small_p(TensorPool& pool, const std::string& name, std::vector<int64_t> shp, const std::string& mod, int gid = 4) {
    return pool.add_param(name, shp, gid, mod, 0, 1, 1024);
}

struct RatParams {
    ParamTensor *a, *b, *g, *s;
    int G, C;
    float floor_v;
};

static RatParams find_rat(const SXPLModel& m, const std::string& prefix, int G, int C, float floor_v) {
    return {m.p(prefix + "_a"), m.p(prefix + "_b"), m.p(prefix + "_g"), m.p(prefix + "_s"), G, C, floor_v};
}
static void add_rat_params(TensorPool& pool, const std::string& prefix, int G, int C, const std::string& mod) {
    add_small_p(pool, prefix + "_a", {G, 5}, mod);
    add_small_p(pool, prefix + "_b", {G, 5}, mod);
    add_vec_p(pool, prefix + "_g", C, mod);
    add_vec_p(pool, prefix + "_s", C, mod);
}
static Var run_rat(ModelAutograd& ag, Var u, const RatParams& r) {
    return ag.rational(u, r.a, r.b, r.g, r.s, r.G, r.C, r.floor_v);
}

static void fib_sphere(std::vector<float>& out, int count, int denom) {
    for (int i = 0; i < count; ++i) {
        float y = 1.0f - 2.0f * (i + 0.5f) / (float)denom;
        float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
        float phi = i * 2.399963229728653f;
        out[(size_t)i * 3 + 0] = r * std::cos(phi);
        out[(size_t)i * 3 + 1] = y;
        out[(size_t)i * 3 + 2] = r * std::sin(phi);
    }
}

static Tensor slice_chunk_3d(Tensor base, int chunk_idx, int B, int S, int cols) {
    size_t off_bytes = (size_t)chunk_idx * (size_t)B * (size_t)S * (size_t)cols * dtype_size(base.dtype);
    void* ptr = (void*)((const char*)base.ptr + off_bytes);
    return Tensor(ptr, base.dtype, {B, S, cols}, false);
}
static Tensor slice_chunk_flat(Tensor base, int chunk_idx, int B, int S) {
    size_t off_bytes = (size_t)chunk_idx * (size_t)B * (size_t)S * dtype_size(base.dtype);
    void* ptr = (void*)((const char*)base.ptr + off_bytes);
    return Tensor(ptr, base.dtype, {B * S}, false);
}

struct EventOut {
    Var v_t, ev_msg, tau_t, r_logits, p_str;
};

// v0.3 FFE Stage-A: persistent private arenas + flat gradient buffers for the step-level batched Event Encoder.
// Allocating/freeing ~1.7GB via hipMalloc every step cost ~40ms/step (measured: 'other' 12.5ms -> 53.6ms),
// so the buffers are created once and reset per step (3 memsetAsync of ~93MB to zero the grad buffers).
struct FfeEvCache {
    std::unique_ptr<Arena> act, grad;
    Tensor g_vt, g_msg, g_rl;
    void reset_arenas(Backend* b, ModelAutograd& ag) {
        if (!act) { act = std::make_unique<Arena>(); act->init(768ULL << 20, false, b->hip_device_id()); }
        if (!grad) { grad = std::make_unique<Arena>(); grad->init(1536ULL << 20, false, b->hip_device_id()); }
        act->reset(); grad->reset();
        ag.init(b, act.get(), grad.get());
        ag.enabled = true;
    }
    void prepare_grads(Backend* b, Tensor v, Tensor m, Tensor r) {
        auto need = [&](Tensor& t, Tensor like) {
            if (!t.ptr) { t = Tensor(nullptr, DType::BF16, like.shape, false); t.ptr = b->malloc_raw((size_t)t.nbytes()); }
            b->memset_raw(t.ptr, 0, (size_t)t.nbytes());
        };
        need(g_vt, v); need(g_msg, m); need(g_rl, r);
    }
};
static FfeEvCache g_ffe_ev;

static EventOut encode_chunk_events(const SXPLModel& m, ModelAutograd& ag, Tensor ids_BS) {
    const ModelConfig& c = m.cfg;
    int64_t B = ids_BS.shape[0], S = ids_BS.shape[1];
    int64_t D_tok = c.token_width, C_ev = c.d_ev, Ds = c.state_width, D_scan = c.d_state_scan;

    Var e0 = ag.reshape(ag.embedding(ids_BS.view({B * S}), m.p("w_emb")), {B, S, D_tok});
    Var ev1 = ag.silu(ag.linear(e0, m.p("w_ev_in"), m.p("b_ev_in")));
    // N5: optional carry-aware dwconv + causal scan (SXPL_EVENT_CARRY=1).
    // B is n_chunks*B_seq in the batched training path; C = B / B_seq chunks share one carry chain.
    const bool carry = m.event_carry_enabled() && B > 0 && (B % m.ev_carry_B == 0)
                       && (B / m.ev_carry_B <= 32) && S <= 64;
    Var dw, m_s;
    if (carry) {
        int64_t C = B / m.ev_carry_B, Bs = m.ev_carry_B;
        Tensor dw_out = ag.alloc_out({B, S, C_ev}, DType::BF16).t;
        Tensor tail_out = ag.alloc_out({Bs, m.ev_carry_T}, DType::BF16).t;
        ParamTensor* kw = m.p("kw_ev"); ParamTensor* bd = m.p("bdw_ev");
        const uint16_t* tail_init = (const uint16_t*)m.ev_tail_init;
        sxpl_launch_dwconv_carry_fwd((const uint16_t*)ev1.t.ptr, (const uint16_t*)kw->w_bf16, bd->w_f32,
                                     tail_init, (uint16_t*)dw_out.ptr, (uint16_t*)tail_out.ptr,
                                     C, Bs, S, C_ev, 4, 1, hipStreamDefault);
        m.b->copy_d2d(m.ev_tail_next, tail_out.ptr, tail_out.nbytes());
        int e1i = ev1.idx;
        dw = ag.push(dw_out, [&ag, e1i, kw, bd, tail_init, C, Bs, S, C_ev, ev1_t = ev1.t](TapeNode& self) {
            Tensor dx = ag.alloc_out({C * Bs, S, C_ev}, DType::BF16).t;
            sxpl_launch_dwconv_carry_dx((const uint16_t*)self.grad.ptr, (const uint16_t*)kw->w_bf16,
                                        (uint16_t*)dx.ptr, C, Bs, S, C_ev, 4, 1, hipStreamDefault);
            ag.acc_at_offset(e1i, 0, dx);
            sxpl_launch_dwconv_carry_dkw((const uint16_t*)self.grad.ptr, (const uint16_t*)ev1_t.ptr,
                                         tail_init, kw->dw_f32, bd->dw_f32,
                                         C, Bs, S, C_ev, 4, 1, hipStreamDefault);
        });
    } else {
        dw = ag.dwconv_causal(ev1, m.p("kw_ev"), m.p("bdw_ev"), 4, 1);
    }

    Var u_s = ag.linear(dw, m.p("w_u_scan"), m.p("b_u_scan"));
    Var lam = ag.sigmoid(ag.linear(dw, m.p("w_lam_scan"), m.p("b_lam_scan")));
    if (carry) {
        int64_t C = B / m.ev_carry_B, Bs = m.ev_carry_B;
        Tensor m_out = ag.alloc_out({B, S, D_scan}, DType::BF16).t;
        Tensor m_final = ag.alloc_out({Bs, D_scan}, DType::F32).t;
        const float* m_init = (const float*)m.ev_m_init;
        sxpl_launch_causal_scan_carry_fwd((const uint16_t*)lam.t.ptr, (const uint16_t*)u_s.t.ptr,
                                          m_init, (uint16_t*)m_out.ptr, (float*)m_final.ptr,
                                          C, Bs, S, D_scan, hipStreamDefault);
        m.b->copy_d2d(m.ev_m_next, m_final.ptr, m_final.nbytes());
        int li = lam.idx, ui = u_s.idx;
        float* d_m_init = (float*)m.ev_d_m_init;
        m_s = ag.push(m_out, [&ag, li, ui, m_init, d_m_init, C, Bs, S, D_scan,
                              lam_t = lam.t, u_t = u_s.t](TapeNode& self) {
            Tensor dlam = ag.alloc_out({C * Bs, S, D_scan}, DType::BF16).t;
            Tensor du = ag.alloc_out({C * Bs, S, D_scan}, DType::BF16).t;
            sxpl_launch_causal_scan_carry_bwd((const uint16_t*)self.grad.ptr,
                                              (const uint16_t*)lam_t.ptr, (const uint16_t*)u_t.ptr,
                                              m_init, (uint16_t*)dlam.ptr, (uint16_t*)du.ptr, d_m_init,
                                              C, Bs, S, D_scan, hipStreamDefault);
            ag.acc_at_offset(li, 0, dlam);
            ag.acc_at_offset(ui, 0, du);
        });
    } else {
        m_s = ag.causal_scan(lam, u_s);
    }
    Var m_up = ag.linear(m_s, m.p("w_m_up"), nullptr);
    Var ev2 = ag.add(dw, m_up);

    Var v_pre = ag.linear(ev2, m.p("w_ev_fuse"), m.p("b_ev_fuse"));
    Var v_t = run_rat(ag, v_pre, find_rat(m, "rat_ev", c.rat_groups_ev, (int)C_ev, c.rat_den_floor));

    Var tau_t = ag.linear(v_t, m.p("w_ev_tau"), m.p("b_ev_tau"));
    Var p_str = ag.sigmoid(ag.linear(v_t, m.p("w_ev_str"), m.p("b_ev_str")));
    Var r_logits = ag.linear(v_t, m.p("w_rel_head"), m.p("b_rel_head"));

    Var ev_cat = ag.concat({v_t, tau_t});
    Var ev_msg_lin = ag.linear(ev_cat, m.p("w_ev_msg"), m.p("b_ev_msg"));
    Var ev_msg = ag.mul_rows(ev_msg_lin, ag.reshape(p_str, {B * S}));

    (void)Ds; (void)D_scan;
    return {v_t, ev_msg, tau_t, r_logits, p_str};
}

static bool fast_slow_env_on() {
    static const bool v = []() { const char* e = std::getenv("SXPL_FAST_SLOW"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
    return v;
}
static bool delta_gate_env_on() {
    static const bool v = []() { const char* e = std::getenv("SXPL_DELTA_GATE"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
    return v;
}
// E1 DAR: differentiable active routing (sparse hard Top-A forward + dense utility credit loss).
static bool dar_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_DAR"); return !(e && std::atoi(e) == 0); }();
    return v;
}
// R1-AGE CSMPS A: event-conditioned SoftTopK differentiable sparse routing.
// SXPL_SOFT_AGE=0 restores E1 DAR / Seed1-ORIG AGE scoring bitwise.
static bool soft_age_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_SOFT_AGE"); return !(e && std::atoi(e) == 0); }();
    return v;
}
static float age_ev_scale() {
    static const float v = []() { const char* e = std::getenv("SXPL_AGE_EV_SCALE"); return e ? (float)std::atof(e) : 0.5f; }();
    return v;
}
static float age_soft_tau() {
    static const float v = []() { const char* e = std::getenv("SXPL_AGE_TAU"); return e ? (float)std::atof(e) : 1.0f; }();
    return v;
}
// E3 conditional stability: overflow-only state norm penalty instead of unconditional mean(H^2).
static bool stable_overflow_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_STABLE_MODE"); return !(e && std::atoi(e) == 0); }();
    return v;
}
static float stable_rmax() {
    static const float v = []() { const char* e = std::getenv("SXPL_STABLE_RMAX"); return e ? (float)std::atof(e) : 200.0f; }();
    return v;
}
// E2 D-AST: differentiable AST candidate-edge topology credit (sparse hard top-k forward unchanged).
static bool dast_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_DAST"); return !(e && std::atoi(e) == 0); }();
    return v;
}
// v0.4 G3 active: fast/slow dual-bank state enabled AND the G2 delta gate (which produces `pre`) enabled.
static bool g3_state_active() {
    static const bool v = fast_slow_env_on() && delta_gate_env_on();
    return v;
}

static bool ugd_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_UGD"); return e && std::atoi(e) != 0; }();
    return v; // default off until A/B verified
}
static inline float ugd_bf2f(uint16_t u) {
    uint32_t f = ((uint32_t)u) << 16;
    float v; std::memcpy(&v, &f, 4); return v;
}
static inline uint16_t ugd_f2bf(float v) {
    uint32_t f; std::memcpy(&f, &v, 4); return (uint16_t)(f >> 16);
}
static Tensor ones_like_rows(ModelAutograd& ag, int64_t rows, int64_t cols) {
    Tensor t = ag.alloc_out({rows, cols}, DType::BF16).t;
    ag.b->fill(t, 1.0f);
    return t;
}
// Safe row-broadcast constant: avoids degenerate [M,1]x[1,N] GEMM (rocBLAS tuned-table
// hazard on tiny shapes) by materialising the [rows,cols] BF16 tensor on host once.
static Var const_row_broadcast(ModelAutograd& ag, const void* row_bf16, int64_t rows, int64_t cols) {
    std::vector<uint16_t> row((size_t)cols);
    ag.b->copy_d2h(row.data(), const_cast<void*>(row_bf16), (size_t)cols * 2);
    std::vector<uint16_t> full((size_t)rows * cols);
    for (int64_t r = 0; r < rows; ++r)
        std::memcpy(full.data() + (size_t)r * cols, row.data(), (size_t)cols * 2);
    Tensor t = ag.alloc_out({rows, cols}, DType::BF16).t;
    ag.b->copy_h2d(t.ptr, full.data(), full.size() * 2);
    return ag.constant(t);
}
// Differentiable parameter row-broadcast [1,cols] (or row slice) -> [rows,cols].
// Forward uses the fused device kernel (no D2H/H2D sync); backward accumulates into
// ParamTensor::dw_f32 so gate/potential/metric parameters actually receive gradients.
static Var param_broadcast_rows(ModelAutograd& ag, ParamTensor* p, int64_t row_off, int64_t rows, int64_t cols) {
    const uint16_t* src = (const uint16_t*)p->w_bf16 + (size_t)row_off * cols;
    float* dw = p->dw_f32 + (size_t)row_off * cols;
    Tensor out = ag.alloc_out({rows, cols}, DType::BF16).t;
    // k_broadcast_rows maps [B,cols] -> [B,M,cols]; here B=1, M=rows gives [1,rows,cols] == [rows,cols].
    sxpl_launch_broadcast_rows(src, (uint16_t*)out.ptr, 1, rows, cols, hipStreamDefault);
    return ag.push(out, [&ag, dw, rows, cols](TapeNode& self) {
        if (!ag.enabled) return;
        sxpl_launch_broadcast_param_bwd((const uint16_t*)self.grad.ptr, dw, rows, cols, hipStreamDefault);
    });
}
// Differentiable single scalar parameter Var: [1,1] with grad accumulating into dw_f32[idx].
static Var scalar_param_var(ModelAutograd& ag, ParamTensor* p, int64_t idx) {
    const uint16_t* src = (const uint16_t*)p->w_bf16 + idx;
    float* dw = p->dw_f32 + idx;
    Tensor out = ag.alloc_out({1, 1}, DType::BF16).t;
    sxpl_launch_broadcast_rows(src, (uint16_t*)out.ptr, 1, 1, 1, hipStreamDefault); // B=1,M=1,cols=1
    return ag.push(out, [&ag, dw](TapeNode& self) {
        if (!ag.enabled) return;
        sxpl_launch_broadcast_param_bwd((const uint16_t*)self.grad.ptr, dw, 1, 1, hipStreamDefault);
    });
}
// Differentiable elementwise reciprocal with denominator floor (for Jacobi metric D^{-1}).
static Var param_reciprocal(ModelAutograd& ag, Var x, float floor_v) {
    Tensor y = ag.alloc_out(x.t.shape, DType::BF16).t;
    sxpl_launch_reciprocal((const uint16_t*)x.t.ptr, (uint16_t*)y.ptr, x.t.numel(), hipStreamDefault);
    int xi = x.idx;
    return ag.push(y, [&ag, xi, floor_v, x_t = x.t, y_t = y](TapeNode& self) {
        if (xi < 0 || !ag.enabled) return;
        Tensor dx = ag.alloc_out(x_t.shape, DType::BF16).t;
        // d(1/x)/dx = -1/x^2; floor applied on forward via clamp below.
        size_t n = (size_t)x_t.numel();
        std::vector<uint16_t> yv = ag.b->to_host_vec<uint16_t>(y_t);
        std::vector<uint16_t> gv = ag.b->to_host_vec<uint16_t>(self.grad);
        std::vector<uint16_t> dv(n);
        for (size_t i = 0; i < n; ++i) {
            float yi = ugd_bf2f(yv[i]);
            float v = -ugd_bf2f(gv[i]) * yi * yi;
            dv[i] = ugd_f2bf(std::max(-floor_v, std::min(floor_v, v)));
        }
        ag.b->copy_h2d(dx.ptr, dv.data(), dv.size() * 2);
        ag.acc_at_offset(xi, 0, dx);
    });
}
// Differentiable [B,1] -> [B,cols] broadcast (used for sigmoid(Phi) and surprise field).
static Var col_scalar_broadcast(ModelAutograd& ag, Var x, int64_t B, int64_t cols) {
    Tensor out = ag.alloc_out({B, cols}, DType::BF16).t;
    sxpl_launch_broadcast_col_scalar((const uint16_t*)x.t.ptr, (uint16_t*)out.ptr, B, cols, hipStreamDefault);
    int xi = x.idx;
    return ag.push(out, [&ag, xi, B, cols](TapeNode& self) {
        if (xi < 0 || !ag.enabled) return;
        Tensor dx_f = ag.alloc_out({B, 1}, DType::F32).t;
        sxpl_launch_broadcast_col_scalar_bwd((const uint16_t*)self.grad.ptr, (float*)dx_f.ptr, B, cols, hipStreamDefault);
        Tensor dx = ag.alloc_out({B, 1}, DType::BF16).t;
        sxpl_launch_cast_f32_bf16((const float*)dx_f.ptr, (uint16_t*)dx.ptr, B, hipStreamDefault);
        ag.acc_at_offset(xi, 0, dx);
    });
}
// Differentiable [1,cols] -> [rows,cols] row broadcast (B=1, M=rows).
// Distinct from const_batch_row_broadcast which expects input [B,cols] with matching B.
static Var row_broadcast_b1(ModelAutograd& ag, Var row_1cols, int64_t rows, int64_t cols) {
    Tensor out = ag.alloc_out({rows, cols}, DType::BF16).t;
    sxpl_launch_broadcast_rows((const uint16_t*)row_1cols.t.ptr, (uint16_t*)out.ptr,
                               1, rows, cols, hipStreamDefault);
    int pi = row_1cols.idx;
    return ag.push(out, [&ag, pi, rows, cols, src_t = row_1cols.t](TapeNode& self) {
        if (pi < 0 || !ag.enabled) return;
        Tensor dx_f = ag.alloc_out({1, cols}, DType::F32).t;
        sxpl_launch_broadcast_rows_bwd((const uint16_t*)self.grad.ptr, (float*)dx_f.ptr,
                                       1, rows, cols, hipStreamDefault);
        Tensor dx = ag.alloc_out({1, cols}, DType::BF16).t;
        sxpl_launch_cast_f32_bf16((const float*)dx_f.ptr, (uint16_t*)dx.ptr, cols, hipStreamDefault);
        ag.acc_at_offset(pi, 0, dx);
    });
}
// Differentiable [1,1] -> [rows,cols] scalar broadcast for ugd_tau retention scales.
static Var scalar_to_matrix(ModelAutograd& ag, Var x, int64_t rows, int64_t cols) {
    int64_t n = rows * cols;
    Tensor out = ag.alloc_out({rows, cols}, DType::BF16).t;
    sxpl_launch_scalar_to_matrix((const uint16_t*)x.t.ptr, (uint16_t*)out.ptr, n, hipStreamDefault);
    int xi = x.idx;
    return ag.push(out, [&ag, xi, n](TapeNode& self) {
        if (xi < 0 || !ag.enabled) return;
        Tensor dx_f = ag.alloc_out({1}, DType::F32).t;
        ag.b->zero(dx_f);
        sxpl_launch_scalar_to_matrix_bwd((const uint16_t*)self.grad.ptr, (float*)dx_f.ptr, n, hipStreamDefault);
        Tensor dx = ag.alloc_out({1, 1}, DType::BF16).t;
        sxpl_launch_cast_f32_bf16((const float*)dx_f.ptr, (uint16_t*)dx.ptr, 1, hipStreamDefault);
        ag.acc_at_offset(xi, 0, dx);
    });
}
static Var const_row_broadcast_var(ModelAutograd& ag, Var row_var, int64_t rows, int64_t cols) {
    return const_row_broadcast(ag, row_var.t.ptr, rows, cols);
}
static Var const_scalar_broadcast(ModelAutograd& ag, float val, int64_t rows, int64_t cols) {
    uint16_t v; uint32_t f; std::memcpy(&f, &val, 4); v = (uint16_t)(f >> 16);
    std::vector<uint16_t> full((size_t)rows * cols, v);
    Tensor t = ag.alloc_out({rows, cols}, DType::BF16).t;
    ag.b->copy_h2d(t.ptr, full.data(), full.size() * 2);
    return ag.constant(t);
}
static Var const_batch_row_broadcast(ModelAutograd& ag, Var row_bvar, int64_t B, int64_t M, int64_t cols);

// SXPL-UGD: shared rational basis B_theta(x) -> scalar potential Phi, Jacobi metric
// G=D+UU^T, independent erase/write fields (eps/omega/delta), 3 time scales (L0/L1/L2).
// One basis computation feeds all fields (P0), no external module.
// UGD-F full form: exact Woodbury action G^{-1}g = D^{-1}g - D^{-1}U (I+U^T D^{-1} U)^{-1} U^T D^{-1} g,
// potential with 5 learnable components (geometry/binding/relation/retention/query-compat) and
// learnable memory value I_t = Rat_theta(B_theta(x)) gating write strength.
struct UgdFields { Var eps, omega, delta, grad_phi, tau0_v, tau1_v, tau2_v; };
static UgdFields ugd_compute_fields(ModelAutograd& ag, const SXPLModel& m, Var x, const char* eps_bias) {
    int64_t B = x.t.shape[0], Ds = m.cfg.state_width;
    Var b_mid = ag.silu(ag.linear(x, m.p("w_ugd_basis_a"), nullptr));        // [B,64]
    Var b_lin = ag.linear(b_mid, m.p("w_ugd_basis_b"), nullptr);             // [B,Ds]
    Var basis = run_rat(ag, b_lin, find_rat(m, "rat_ugd", 8, (int)Ds, m.cfg.rat_den_floor)); // [B,Ds]
    // Five potential components share B_theta(x) with independent scalar readouts.
    // \Phi = sum_k <basis, w_phi_k>; non-primary readouts are zero-init so legacy checkpoints
    // start from the exact original field until trained.
    Var phi_sum;
    const char* phi_names[5] = {"w_ugd_phi", "w_ugd_phi_geom", "w_ugd_phi_bind",
                                "w_ugd_phi_rel", "w_ugd_phi_compat"};
    for (int k = 0; k < 5; ++k) {
        ParamTensor* pw = m.p(phi_names[k]);
        if (!pw) continue;
        Var pw_row = param_broadcast_rows(ag, pw, 0, B, Ds); // [B,Ds]
        Var ones_k = ag.reshape(ones_like_rows(ag, B, Ds), {B, Ds, 1});
        Var pk = ag.reshape(ag.bmm_nn(ag.reshape(ag.mul(basis, pw_row), {B, 1, Ds}), ones_k), {B, 1});
        phi_sum = phi_sum.valid() ? ag.add(phi_sum, pk) : pk;
    }
    Var phi_s = ag.sigmoid(phi_sum);                                        // [B,1], bounded (0,1)
    // Jacobi metric G = D + U U^T, D = diag(d) with d>=1, U in R^{Ds x 8}.
    // Exact Woodbury action: G^{-1} g = Dinv*g - Dinv*U (I + U^T Dinv U)^{-1} (U^T Dinv g).
    auto mv = m.b->to_host_vec<uint16_t>(Tensor(m.p("w_ugd_metric")->w_bf16, DType::BF16, {Ds}, false));
    auto lv = m.b->to_host_vec<uint16_t>(Tensor(m.p("w_ugd_lowrank")->w_bf16, DType::BF16, {8 * Ds}, false));
    std::vector<float> dinv((size_t)Ds);
    for (int64_t d = 0; d < Ds; ++d)
        dinv[(size_t)d] = 1.0f / std::max(0.25f, ugd_bf2f(mv[(size_t)d]) + 1.0f);
    float Mm[8][8], Minv[8][8];
    for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) {
        double s = (r == c) ? 1.0 : 0.0;
        for (int64_t d = 0; d < Ds; ++d)
            s += (double)ugd_bf2f(lv[(size_t)(r * Ds + d)]) * dinv[(size_t)d] * ugd_bf2f(lv[(size_t)(c * Ds + d)]);
        Mm[r][c] = (float)s; Minv[r][c] = (float)(r == c ? 1.0 : 0.0);
    }
    for (int p = 0; p < 8; ++p) {
        int piv = p;
        for (int r = p + 1; r < 8; ++r) if (std::fabs(Mm[r][p]) > std::fabs(Mm[piv][p])) piv = r;
        if (piv != p) { for (int c = 0; c < 8; ++c) { std::swap(Mm[p][c], Mm[piv][c]); std::swap(Minv[p][c], Minv[piv][c]); } }
        float d0 = Mm[p][p]; if (std::fabs(d0) < 1e-6f) d0 = 1e-6f;
        for (int c = 0; c < 8; ++c) { Mm[p][c] /= d0; Minv[p][c] /= d0; }
        for (int r = 0; r < 8; ++r) if (r != p) {
            float f = Mm[r][p];
            for (int c = 0; c < 8; ++c) { Mm[r][c] -= f * Mm[p][c]; Minv[r][c] -= f * Minv[p][c]; }
        }
    }
    // Differentiable D^{-1} and D^{-1}U so w_ugd_metric / w_ugd_lowrank receive gradients.
    // The 8x8 inverse Minv is a detached small-matrix constant (second-order grad ignored).
    Var dinv_v = param_reciprocal(ag,
        ag.add(ag.sigmoid(param_broadcast_rows(ag, m.p("w_ugd_metric"), 0, 1, Ds)),
               const_scalar_broadcast(ag, 0.25f, 1, Ds)), 4.0f); // [1,Ds]
    Var u_v;
    ParamTensor* up = m.p("w_ugd_lowrank");
    for (int r = 0; r < 8; ++r) {
        Var ur = param_broadcast_rows(ag, up, r, 1, Ds); // [1,Ds], differentiable
        u_v = u_v.valid() ? ag.concat_all({u_v, ur}) : ur;
    }
    Var dinv_8 = row_broadcast_b1(ag, dinv_v, 8, Ds); // [8,Ds]
    Var du_v = ag.mul(u_v, dinv_8); // [8,Ds] differentiable
    std::vector<uint16_t> minv_bf(64);
    for (int i = 0; i < 64; ++i) minv_bf[(size_t)i] = ugd_f2bf(Minv[i / 8][i % 8]);
    Tensor minv_t = ag.alloc_out({8, 8}, DType::BF16).t;
    ag.b->copy_h2d(minv_t.ptr, minv_bf.data(), minv_bf.size() * 2);
    // Exact per-row broadcast of sigmoid(Phi) without tiny GEMM.
    Var ph_v = col_scalar_broadcast(ag, phi_s, B, Ds); // differentiable
    Var g = ag.mul(basis, ph_v);                                            // [B,Ds] raw grad Phi
    Var dinv_b = row_broadcast_b1(ag, dinv_v, B, Ds); // [B,Ds]
    Var d1 = ag.mul(g, dinv_b);                                             // [B,Ds] D^{-1} g
    Var z = ag.bmm_nt(ag.reshape(d1, {B, 1, Ds}), ag.reshape(du_v, {1, 8, Ds})); // [B,1,8]
    Var mc = ag.bmm_nt(ag.reshape(z, {B, 1, 8}), ag.reshape(ag.constant(minv_t), {1, 8, 8})); // [B,1,8]
    Var du_b = ag.reshape(row_broadcast_b1(ag, ag.reshape(du_v, {1, 8 * Ds}), B, 8 * Ds),
                          {B, 8, Ds}); // [B,8,Ds], differentiable
    Var corr = ag.reshape(ag.bmm_nn(ag.reshape(mc, {B, 1, 8}), du_b), {B, Ds});
    Var grad_phi = ag.sub(d1, corr);                                        // [B,Ds] exact G^{-1} grad Phi
    auto lowrank_field = [&](const char* a, const char* b_, const char* bias, bool sigmoid_gate) -> Var {
        Var h = ag.silu(ag.linear(x, m.p(a), nullptr));
        Var v = ag.linear(h, m.p(b_), nullptr);
        if (bias)
            v = ag.add(v, param_broadcast_rows(ag, m.p(bias), 0, B, Ds));
        return sigmoid_gate ? ag.sigmoid(v) : v;
    };
    Var eps = lowrank_field("w_ugd_eps_a", "w_ugd_eps_b", eps_bias, true);
    Var omg = lowrank_field("w_ugd_omg_a", "w_ugd_omg_b", "b_ugd_omg", true);
    Var delta = lowrank_field("w_ugd_delta_a", "w_ugd_delta_b", nullptr, false);
    ParamTensor* tp = m.p("ugd_tau");
    Var tau0_v = ag.sigmoid(scalar_param_var(ag, tp, 0));
    Var tau1_v = ag.sigmoid(scalar_param_var(ag, tp, 1));
    Var tau2_v = ag.sigmoid(scalar_param_var(ag, tp, 2));
    return {eps, omg, delta, grad_phi, tau0_v, tau1_v, tau2_v};
}
struct InnerOut {
    Var H_next, pos_next, z_next;
    Var F_next; // v0.4 G3 fast-bank state next (== Fv_in passthrough when G3 disabled)
    Tensor active_idx;
    Tensor s_fold, hard_anchor, w_edge, w_rel, nbr_idx, age_score;
    Tensor route_loss; // E1 DAR scalar F32 loss (empty when disabled)
    // v0.5 B4 bank-only tape inputs (values only; detached from the heavy inner graph)
    bool has_g3_vals = false;
    Tensor g3_sold, g3_fold, g3_hk, g3_pre;
    double min_den = 1e9;
};

static InnerOut build_inner_chunk(
    const SXPLModel& m, ModelAutograd& ag, Tensor H_in_t, Tensor pos_in_t, Tensor z_in_t, Tensor F_in_t, Tensor ev_in_t,
    Tensor active_idx_out, Tensor cand_s_t, Tensor cand_x_t, Arena& work_act,
    bool oasp_shared, bool gate_metrics, bool* oasp_unshared_flag_setter,
    Tensor route_loss_slot = Tensor(), Var* route_root_out = nullptr, Tensor nbr_idx_override = Tensor()) {
    (void)oasp_unshared_flag_setter;
    const ModelConfig& c = m.cfg;
    int B = (int)H_in_t.shape[0], N = (int)H_in_t.shape[1];
    int A = c.active_nodes, Ds = c.state_width, S = (int)ev_in_t.shape[1];
    int k_g = c.k_geom, k_s = c.k_struct, k_x = c.k_cross, K = c.k_neigh();
    int G_anc = c.n_anchors, prop_iters = c.prop_iters;
    int sx_w = c.sx_wide;

    Var Hv_in = ag.leaf(H_in_t);   // inner leaf 0
    Var pv_in = ag.leaf(pos_in_t); // inner leaf 1
    Var zv_in = ag.leaf(z_in_t);   // inner leaf 2
    Var ev_in = ag.leaf(ev_in_t);  // inner leaf 3
    Var Fv_in = ag.leaf(F_in_t);   // inner leaf 4 (v0.4 G3 fast bank)
    (void)Hv_in.idx;

    InnerOut out{};
    // AGE Top-A active selection (fixed capacity, distinct node ids per batch) — ablation switchable
    if (m.age_enabled_cfg) {
        Var age1 = ag.silu(ag.linear(ag.reshape(Hv_in, {B * N, Ds}), m.p("w_age1"), m.p("b_age1")));
        Var age_s = ag.linear(age1, m.p("w_age2"), m.p("b_age2")); // [B*N, 1]
        // R1-AGE (CSMPS A): event-conditioned SoftTopK score. Reuses w_age1/b_age1 (zero new params),
        // so token-level facts carried by the Event Encoder can change AGE node scores within the same
        // chunk. Candidate set C = top-(4A) detached scores (at N=512 this is the full N=512 set).
        // Forward is shared by train / eval / infer, preserving Teacher-Forcing == Autoregressive.
        float tau = soft_age_enabled() ? age_soft_tau() : 4.0f;
        if (m.dar_enabled_cfg && soft_age_enabled()) {
            const int64_t Hh = c.d_age_hid;
            Var ev_pool = ag.reshape(ag.mean_seq(ev_in), {B, Ds});
            Var ev1 = ag.silu(ag.linear(ev_pool, m.p("w_age1"), m.p("b_age1"))); // [B, Hh]
            float ev_sc = age_ev_scale() / std::sqrt((float)Hh);
            Var ev_node = ag.reshape(ag.scale(
                ag.bmm_nt(ag.reshape(ev1, {B, 1, Hh}), ag.reshape(age1, {B, N, Hh})), ev_sc),
                {B * N, 1});
            age_s = ag.add(age_s, ev_node);
        }
        m.b->age_select_active(age_s.t.view({B, N}), A, active_idx_out);
        out.age_score = age_s.t.view({B, N});
        // E1 DAR / R1 SoftTopK: hard Top-A execution unchanged; differentiable dense
        // routing-credit loss on p=softmax(age_s/tau) using detached task-trained utility estimates
        // from w_slp_k (which already receives LM gradients from the hard active path).
        if (m.dar_enabled_cfg && route_loss_slot.ptr && route_root_out) {
            const int D_q = c.d_slp_q;
            Var p_age = ag.softmax_rows(ag.scale(ag.reshape(age_s, {B, N}), 1.0f / tau));
            Var q_dar = ag.linear(ag.reshape(ev_in, {B * S, Ds}), m.p("w_slp_k"), m.p("b_slp_k"));
            Var q_det = ag.constant(q_dar.t);
            Var k_dar = ag.linear(ag.reshape(Hv_in, {B * N, Ds}), m.p("w_slp_k"), m.p("b_slp_k"));
            Var util = ag.constant(ag.scale(
                ag.softmax_rows(ag.reshape(
                    ag.mean_seq(ag.scale(ag.bmm_nt(ag.reshape(q_det.t, {B, S, D_q}),
                                                   ag.reshape(k_dar.t, {B, N, D_q})),
                                         1.0f / std::sqrt((float)D_q))), {B, N})),
                (float)N).t);
            float lam_util = 0.1f, lam_cov = 0.001f, lam_budget = 0.05f;
            *route_root_out = ag.dar_route_loss(p_age, util, lam_util, lam_cov, lam_budget,
                                                1.0f / (float)A, route_loss_slot);
            out.route_loss = route_loss_slot;
        }
    } else {
        m.b->copy_d2d(active_idx_out.ptr, const_cast<SXPLModel&>(m).fixed_act_ids_ptr(B), (size_t)B * A * 4);
        Tensor age_s_flat = work_act.alloc_shape({B, N}, DType::BF16);
        m.b->fill(age_s_flat, 0.0f);
        out.age_score = age_s_flat;
    }

    // AST G/S/X neighbor topology (computed once per chunk, shared across prop_iters)
    Var es_v = ag.reshape(ag.linear(ag.reshape(Hv_in, {B * N, Ds}), m.p("w_es"), m.p("b_es")), {B, N, c.d_rel_emb});
    Var xq_v = ag.reshape(ag.linear(ag.reshape(Hv_in, {B * N, Ds}), m.p("w_xq"), m.p("b_xq")), {B, N, c.d_xq});
    Tensor nbr_idx = work_act.alloc_shape({B, A, K}, DType::I32);
    if (nbr_idx_override.valid() && nbr_idx_override.numel() == (int64_t)B * A * K) {
        m.b->copy_d2d(nbr_idx.ptr, nbr_idx_override.ptr, nbr_idx.nbytes());
    } else {
        m.b->ast_select_neighbors(pv_in.t.view({B, N, 3}), es_v.t.view({B, N, c.d_rel_emb}), xq_v.t.view({B, N, c.d_xq}),
                                  active_idx_out, cand_s_t, cand_x_t, k_g, k_s, k_x, nbr_idx);
    }
    Tensor rev_off = work_act.alloc_shape({B * (N + 1)}, DType::I32);
    Tensor rev_edges = work_act.alloc_shape({B * A * K}, DType::I32);
    m.b->ast_build_reverse_csr(nbr_idx, N, rev_off, rev_edges);
    out.nbr_idx = nbr_idx;
    out.active_idx = active_idx_out;

    // FCPE: two-stage rational folding + sphere projection + anchor soft assignment
    Var h_act0 = ag.gather_distinct(Hv_in, active_idx_out); // [B, A, Ds]
    Var fc1 = run_rat(ag, ag.linear(ag.reshape(h_act0, {B * A, Ds}), m.p("w_fc1"), m.p("b_fc1")),
                      find_rat(m, "rat_fc1", c.rat_groups_f1, 512, c.rat_den_floor));
    Var fc2 = run_rat(ag, ag.linear(fc1, m.p("w_fc2"), m.p("b_fc2")),
                      find_rat(m, "rat_fc2", c.rat_groups_f2, 256, c.rat_den_floor));
    Var dp = ag.linear(fc2, m.p("w_pos_delta"), m.p("b_pos_delta")); // [B*A, 3]
    Var pos_prev_act = ag.reshape(ag.gather_distinct(pv_in, active_idx_out), {B * A, 3});
    Var x_tilde = ag.add(pos_prev_act, ag.scale(dp, 0.2f));
    Var x_hat_act = ag.sphere_proj(x_tilde, 1e-6f); // [B*A, 3] unit norm on S^2

    Tensor hard_anchor = work_act.alloc_shape({B * A}, DType::I32);
    Var S_fold_2d = ag.anchor_assign(x_hat_act, m.p("anchors_3d"), 20.0f, &hard_anchor);
    Var S_fold = ag.reshape(S_fold_2d, {B, A, G_anc});
    out.s_fold = S_fold_2d.t;
    out.hard_anchor = hard_anchor;

    Var pos_next_full = ag.scatter_set_distinct(pv_in, active_idx_out, ag.reshape(x_hat_act, {B, A, 3}));

    // OASP: shared anchor group context (rows B*G_anc vs B*A when unshared)
    Var C_node;
    if (oasp_shared) {
        Var G_sum = ag.bmm_tn(S_fold, h_act0); // {B, G_anc, Ds}
        Tensor ones_ba = work_act.alloc_shape({B, A, 1}, DType::BF16);
        m.b->fill(ones_ba, 1.0f);
        Tensor eps_c = work_act.alloc_shape({B, G_anc, 1}, DType::BF16);
        m.b->fill(eps_c, 0.05f);
        Var cnt = ag.bmm_tn(S_fold, ag.constant(ones_ba));
        Var inv_cnt = ag.recip(ag.add(cnt, ag.constant(eps_c)));
        Var mean_g = ag.mul_rows(ag.reshape(G_sum, {B * G_anc, Ds}), ag.reshape(inv_cnt, {B * G_anc}));
        Var C_g = run_rat(ag, ag.linear(mean_g, m.p("w_oa"), m.p("b_oa")),
                          find_rat(m, "rat_oa", c.rat_groups_oa, Ds, c.rat_den_floor));
        C_node = ag.bmm_nn(S_fold, ag.reshape(C_g, {B, G_anc, Ds})); // [B, A, Ds]
    } else {
        Var C_n_unshared = run_rat(ag, ag.linear(ag.reshape(h_act0, {B * A, Ds}), m.p("w_oa"), m.p("b_oa")),
                                   find_rat(m, "rat_oa", c.rat_groups_oa, Ds, c.rat_den_floor));
        C_node = ag.reshape(C_n_unshared, {B, A, Ds});
    }

    // AST edge features, relation weights & aggregation
    Var edge_feat = ag.ast_edge_feat_var(pv_in, zv_in, es_v, xq_v, nbr_idx, active_idx_out, rev_off, rev_edges, N, k_g, k_s);
    Var ef_pre = ag.linear(edge_feat, m.p("w_ef1"), m.p("b_ef1"));
    // v0.3 G1 curvature-aware AST: per-edge structural score c_e (dense cluster > 0, bridge < 0) modulates the
    // edge-feature hidden channels through a learnable row w_curv [64,1]. Warm start: w_curv = 0 -> identical
    // to the baseline graph; env SXPL_CURV_AST=0 disables.
    {
        static const int curv_on = []() { const char* e = std::getenv("SXPL_CURV_AST"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
        // v0.4: fused curv-add replaces skinny [E,1]x[64,1] GEMM + [E,64] add; SXPL_CURV_FUSE=0 falls back (A/B).
        static const int curv_fuse_on = []() { const char* e = std::getenv("SXPL_CURV_FUSE"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
        if (curv_on) {
            Tensor curv = work_act.alloc_shape({(int64_t)B * A * K, 1}, DType::BF16);
            m.b->ast_edge_curv(pv_in.t.view({B, N, 3}), active_idx_out, nbr_idx, curv);
            if (curv_fuse_on) {
                ef_pre = ag.curv_add(ef_pre, curv, m.p("w_curv"));
            } else {
                Var ef_c = ag.linear(ag.constant(curv), m.p("w_curv"), nullptr); // [B*A*K, 64]
                ef_pre = ag.add(ef_pre, ef_c);
            }
        }
    }
    Var ef_h = ag.silu(ef_pre);
    Var w_rel_flat = ag.softmax_rows(ag.linear(ef_h, m.p("w_ef_rel"), m.p("b_ef_rel"))); // [B*A*K, 7]
    Var w_edge_pm = ag.softmax_rows(ag.reshape(ag.linear(ef_h, m.p("w_ef_w"), m.p("b_ef_w")), {B * A, K}));
    out.w_edge = w_edge_pm.t;
    out.w_rel = w_rel_flat.t;

    Var agg_cat = ag.ast_agg_var(Hv_in, w_edge_pm, w_rel_flat, m.p("d_rel"), nbr_idx, rev_off, rev_edges, N, k_g, k_s);

    // Node-to-chunk-event context [B, A, S] (not token x token)
    Var node_q = ag.linear(ag.reshape(h_act0, {B * A, Ds}), m.p("w_nq"), nullptr); // [B*A, 64]
    Var ev_k = ag.linear(ag.reshape(ev_in, {B * S, Ds}), m.p("w_ek"), nullptr);   // [B*S, 64]
    Var attn_ns = ag.softmax_rows(ag.scale(ag.bmm_nt(ag.reshape(node_q, {B, A, 64}), ag.reshape(ev_k, {B, S, 64})), 0.125f));
    Var ev_node = ag.bmm_nn(attn_ns, ag.reshape(ev_in, {B, S, Ds}));
    Var h_start = ag.add(ag.reshape(h_act0, {B * A, Ds}), ag.scale(ag.reshape(ev_node, {B * A, Ds}), 0.5f));

    Var A_proj = ag.linear(ag.reshape(agg_cat, {B * A, 3 * Ds}), m.p("w_sx_a"), nullptr);
    // E2 D-AST: forward-zero dense soft candidate-edge residual. Backward delivers downstream LM
    // credit to w_es/w_xq for both selected and unselected S/X candidate edges, while the hard
    // sparse top-k_s/top-k_x topology, inference and all forward activations stay bitwise identical.
    if (m.dast_enabled_cfg && dast_enabled() && ag.enabled) {
        Tensor m_soft = work_act.alloc_shape({B, A, Ds}, DType::BF16);
        Var v_soft = ag.ast_dast_soft_agg(es_v, xq_v, Hv_in, active_idx_out, cand_s_t, cand_x_t, 4.0f, m_soft);
        A_proj = ag.add(A_proj, ag.sub(v_soft, ag.constant(v_soft.t)));
    }
    Var O_proj = ag.linear(ag.reshape(C_node, {B * A, Ds}), m.p("w_sx_o"), nullptr);

    Var h_k = h_start;
    double min_den_obs = 1e9;
    // v0.3 FFE Stage-A: fused RPU tail (gate-residual). Exact math of the unfused chain below; env SXPL_FFE_RPU=0 disables.
    static const int ffe_rpu_on = []() { const char* e = std::getenv("SXPL_FFE_RPU"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
    for (int it = 0; it < prop_iters; ++it) {
        Var u = ag.add(ag.add(ag.linear(h_k, m.p("w_sx_h"), nullptr), A_proj), O_proj);
        if (gate_metrics && m.b->type() == DeviceType::HIP) {
            float mn = 0.f, mean_d = 0.f;
            static_cast<HipBackend*>(m.b)->rational_den_stats(
                u.t.view({(int64_t)B * A, Ds}),
                Tensor(m.p("rat_sx_a")->w_f32, DType::F32, {m.p("rat_sx_a")->shape[0], 5}),
                Tensor(m.p("rat_sx_b")->w_f32, DType::F32, {m.p("rat_sx_b")->shape[0], 5}),
                c.rat_den_floor, mn, mean_d);
            min_den_obs = std::min(min_den_obs, (double)mn);
        }
        Var main_r = run_rat(ag, u, find_rat(m, "rat_sx", c.rat_groups_u, Ds, c.rat_den_floor));
        Var up = ag.linear(u, m.p("w_sx_up"), m.p("b_sx_up"));
        Var rA = run_rat(ag, up, find_rat(m, "rat_sxA", c.rat_groups_sxA, sx_w, c.rat_den_floor));
        Var rm = ag.linear(rA, m.p("w_sx_mid"), m.p("b_sx_mid"));
        Var rB = run_rat(ag, rm, find_rat(m, "rat_sxB", c.rat_groups_sxB, sx_w, c.rat_den_floor));
        Var rdn = ag.linear(rB, m.p("w_sx_dn"), m.p("b_sx_dn"));
        Var tr_pre = ag.linear(ag.silu(ag.linear(h_k, m.p("w_tr1"), m.p("b_tr1"))), m.p("w_tr2"), m.p("b_tr2"));
        if (ffe_rpu_on) {
            h_k = ag.gate_residual(h_k, main_r, rdn, tr_pre, 0.5f, 0.5f);
        } else {
            Var R = ag.add(main_r, ag.scale(rdn, 0.5f));
            Var tr = ag.sigmoid(tr_pre);
            h_k = ag.add(h_k, ag.scale(ag.mul_rows(R, tr), 0.5f));
        }
    }

    Var z_prev_act = ag.gather_distinct(zv_in, active_idx_out);
    Var dz = ag.scale(ag.linear(ag.reshape(h_k, {B * A, Ds}), m.p("w_fib"), m.p("b_fib")), 0.25f);
    Var z_next_act = ag.add(ag.reshape(z_prev_act, {B * A, 4}), dz);

    // v0.3 G2 Delta-Rule state correction (env SXPL_DELTA_GATE=0 disables → old behavior):
    //   h_old = gathered pre-state for active nodes; h_new = h_old + beta ⊙ (h_k − h_old)
    //   beta = sigmoid(h_k W_delta + b_delta); warm-start b_delta=6 → beta≈0.9975 → h_new ≈ h_k
    // v0.4 G3 Fast/Slow dual-bank state (env SXPL_FAST_SLOW=0 disables → G2 only):
    //   H = S + F (S slow bank read/written, F fast bank); e = h_k − (S_old+F_old); β=sigmoid(pre);
    //   γ=tanh(v_split), β_f=βγ, β_s=β(1−γ), λ=1−σ(a_*): S_new=λ_s S_old + β_s e, F_new=λ_f F_old + β_f e.
    //   Warm start: v_split=0 → β_f=0, F stays 0; a_slow=-12 → λ_s≈0.999994 → h_new ≈ G2 delta_lerp.
    Var h_state_out = h_k;
    out.F_next = Fv_in;
    {
        static const bool delta_gate_on = delta_gate_env_on();
        static const int ffe_delta_on = []() { const char* e = std::getenv("SXPL_FFE_DELTA"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
        static const bool fast_slow_on = fast_slow_env_on();
        if (delta_gate_on) {
            Var pre = ag.linear(h_k, m.p("w_delta"), m.p("b_delta")); // [B*A, Ds]
            Var h_old = ag.reshape(h_act0, {B * A, Ds});
            if (fast_slow_on) {
                int64_t M_ba = (int64_t)B * A;
                Var f_old = ag.reshape(ag.gather_distinct(Fv_in, active_idx_out), {M_ba, Ds});
                Var s_old = ag.sub(h_old, f_old);
                Var dual = ag.dual_update(s_old, f_old, h_k, pre, m.p("v_split"), m.p("a_decay_slow"), m.p("a_decay_fast"));
                out.has_g3_vals = true;
                out.g3_sold = s_old.t; out.g3_fold = f_old.t;
                out.g3_hk = h_k.t; out.g3_pre = pre.t;
                Var s_new = ag.slice_rows(dual, 0, M_ba);
                Var f_new = ag.slice_rows(dual, M_ba, M_ba);
                h_state_out = ag.add(s_new, f_new);
                out.F_next = ag.scatter_set_distinct(Fv_in, active_idx_out, ag.reshape(f_new, {B, A, Ds}));
            } else if (ffe_delta_on) {
                h_state_out = ag.delta_lerp(h_old, h_k, pre); // fused: h_old + sigmoid(pre)*(h_k - h_old)
            } else {
                Var beta = ag.sigmoid(pre);
                Var err = ag.sub(h_k, h_old);
                h_state_out = ag.add(h_old, ag.mul(beta, err));
            }
        }
    }
    Var h_state_final = h_state_out;
    Var f_state_final;
    if (ugd_enabled()) {
        // SXPL-UGD unified state dynamics on X_t=(H,Z,F,P,A,R):
        // X_{c+1} = (1 - eps*tau0)*X_c + omega*delta - eta*G^{-1}grad Phi
        // Applied to the main active-node geometry H (and fast bank F when G3 active),
        // so the scalar potential and Jacobi metric govern the whole state space, not just R_t.
        static const float eta_state = []() {
            const char* e = std::getenv("SXPL_UGD_STATE_ETA"); return e ? (float)std::atof(e) : 0.05f;
        }();
        UgdFields uf = ugd_compute_fields(ag, m, ag.reshape(h_state_out, {B * A, Ds}), "b_ugd_eps");
        Var h_flat = ag.reshape(h_state_out, {B * A, Ds});
        Var h_eps = ag.reshape(const_batch_row_broadcast(ag, uf.eps, B, A, Ds), {B * A, Ds});
        Var h_omg = ag.reshape(const_batch_row_broadcast(ag, uf.omega, B, A, Ds), {B * A, Ds});
        Var h_del = ag.reshape(const_batch_row_broadcast(ag, uf.delta, B, A, Ds), {B * A, Ds});
        Var h_gph = ag.reshape(const_batch_row_broadcast(ag, uf.grad_phi, B, A, Ds), {B * A, Ds});
        Var one_m_tau0 = ag.sub(const_scalar_broadcast(ag, 1.0f, B * A, Ds),
                                scalar_to_matrix(ag, uf.tau0_v, B * A, Ds));
        Var retain = ag.sub(ag.constant(ones_like_rows(ag, B * A, Ds)), ag.mul(h_eps, one_m_tau0));
        Var innov = ag.add(ag.mul(retain, h_flat), ag.mul(h_omg, h_del));
        h_state_final = ag.sub(innov, ag.scale(h_gph, eta_state));
        if (fast_slow_env_on() && out.has_g3_vals) {
            // F fast bank shares the same geometric potential correction on active nodes.
            Var f_flat = ag.reshape(ag.gather_distinct(out.F_next, active_idx_out), {B * A, Ds});
            Var f_inn = ag.add(ag.mul(retain, f_flat), ag.mul(h_omg, h_del));
            f_state_final = ag.sub(f_inn, ag.scale(h_gph, eta_state));
            out.F_next = ag.scatter_set_distinct(out.F_next, active_idx_out, ag.reshape(f_state_final, {B, A, Ds}));
        }
    }
    out.H_next = ag.scatter_set_distinct(Hv_in, active_idx_out, ag.reshape(h_state_final, {B, A, Ds}));
    out.pos_next = pos_next_full;
    // SXPL-UGD U6: Versor / conformal quaternion rotation on 3D geometric anchors.
    // Identity quaternion init keeps default path bitwise; enabled via SXPL_UGD_U6=1.
    static const bool u6_versor = []() {
        const char* e = std::getenv("SXPL_UGD_U6"); return e && std::atoi(e) != 0;
    }();
    if (u6_versor) {
        ParamTensor* qp = m.p("w_ugd_versor");
        Tensor pout = ag.alloc_out(out.pos_next.t.shape, DType::BF16).t;
        int64_t n3 = out.pos_next.t.numel() / 3;
        sxpl_launch_versor_rotate((const uint16_t*)out.pos_next.t.ptr, (const uint16_t*)qp->w_bf16,
                                  (uint16_t*)pout.ptr, n3, hipStreamDefault);
        int pi = out.pos_next.idx;
        out.pos_next = ag.push(pout, [&ag, pi, qp, n3, p_in = out.pos_next.t](TapeNode& self) {
            if (!ag.enabled) return;
            Tensor dv = ag.alloc_out(p_in.shape, DType::BF16).t;
            Tensor dq_f = ag.alloc_out({4}, DType::F32).t;
            ag.b->zero(dq_f);
            sxpl_launch_versor_rotate_bwd((const uint16_t*)p_in.ptr, (const uint16_t*)self.grad.ptr,
                                          (const uint16_t*)qp->w_bf16, (uint16_t*)dv.ptr,
                                          (float*)dq_f.ptr, n3, hipStreamDefault);
            if (pi >= 0) ag.acc_at_offset(pi, 0, dv);
            Tensor dq_bf = ag.alloc_out({4}, DType::BF16).t;
            auto hv = ag.b->to_host_vec<float>(dq_f);
            std::vector<uint16_t> hb(4);
            if (!hv.empty()) {
                // Project quaternion gradient onto unit-quaternion tangent space: dq -= q*(q·dq).
                float q[4]; auto qv = ag.b->to_host_vec<uint16_t>(Tensor(qp->w_bf16, DType::BF16, {4}, false));
                float nq = 0.0f;
                for (int k = 0; k < 4; ++k) { q[k] = ugd_bf2f(qv[(size_t)k]); nq += q[k] * q[k]; }
                nq = std::sqrt(std::max(1e-8f, nq));
                for (int k = 0; k < 4; ++k) q[k] /= nq;
                float dot = 0.0f; for (int k = 0; k < 4; ++k) dot += q[k] * hv[(size_t)k];
                for (int k = 0; k < 4; ++k) hb[(size_t)k] = ugd_f2bf(hv[(size_t)k] - q[k] * dot);
            } else {
                for (int k = 0; k < 4; ++k) hb[(size_t)k] = 0;
            }
            ag.b->copy_h2d(dq_bf.ptr, hb.data(), 8);
            sxpl_launch_broadcast_param_bwd((const uint16_t*)dq_bf.ptr, qp->dw_f32, 1, 4, hipStreamDefault);
        });
    }
    out.z_next = ag.scatter_set_distinct(zv_in, active_idx_out, ag.reshape(z_next_act, {B, A, 4}));
    out.min_den = min_den_obs;
    return out;
}

// R7-COND: same-chunk causal event-primed readout. On chunk 0 H_prev / act_prev are
// input-independent constants, so r_t alone cannot carry facts into the answer logits.
// Adding the causal event message ev_msg_t (same Ds basis as node states, already fed
// into the graph propagation) to r_t gives a zero-new-parameter, strictly causal
// fact->answer path. SXPL_R7_READOUT=0 restores R6 bitwise.
static bool r7_readout_enabled() {
    // Default OFF: with SXPL_R7_CAUSAL_ATTN=1 the extra 0.5*ev_msg residual reduces both
    // train-pair flip (19/30 -> 17/30) and holdout flip (6/27 -> 3/27).
    static const bool v = []() { const char* e = std::getenv("SXPL_R7_READOUT"); return (e && std::atoi(e) != 0); }();
    return v;
}
static bool r7_head_adapter_enabled() {
    // Default OFF: positive A/B gain (train 19/30, holdout 7/27) but adds 1.6M params
    // (44.8M -> 46.4M); held back pending explicit parameter-budget approval.
    static const bool v = []() { const char* e = std::getenv("SXPL_R7_HEAD_ADAPTER"); return (e && std::atoi(e) != 0); }();
    return v;
}
// R7-COND: causal token-level attention over the chunk's event states. Without this,
// the answer position only sees v_t[last] plus a lam~0.99 causal scan where a single
// fact token 9 positions back contributes <1%. Reuses w_slp_q/b_slp_q/w_q_norm (zero
// new params), fully differentiable, exact causal mask, Train/Eval/Infer identical.
static bool r7_causal_attn_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_R7_CAUSAL_ATTN"); return !(e && std::atoi(e) == 0); }();
    return v;
}
static Var causal_event_attn(const SXPLModel& m, ModelAutograd& ag, Var v_t) {
    const ModelConfig& c = m.cfg;
    int64_t B = v_t.t.shape[0], S = v_t.t.shape[1], C_ev = v_t.t.shape[2];
    int D_q = c.d_slp_q;
    Var q_c = ag.rmsnorm(ag.linear(ag.reshape(v_t, {B * S, C_ev}), m.p("w_slp_q"), m.p("b_slp_q")), m.p("w_q_norm"));
    Var k_c = ag.linear(ag.reshape(v_t, {B * S, C_ev}), m.p("w_slp_q"), m.p("b_slp_q"));
    Var sc = ag.scale(ag.bmm_nt(ag.reshape(q_c, {B, S, D_q}), ag.reshape(k_c, {B, S, D_q})),
                      1.0f / std::sqrt((float)D_q));
    sc = ag.add(sc, ag.constant(m.causal_mask_tensor((int)B, (int)S)));
    return ag.bmm_nn(ag.softmax_rows(sc), ag.reshape(v_t, {B, S, C_ev}));
}
// HGM-X E1: AR Core + Diffusive Manifold Refinement (causal block-parallel state propagation).
// Two parallel causal residual passes over the chunk; strictly causal, zero new parameters.
static bool hgmx_state_diff_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_HGMX_STATE_DIFF"); return e && std::atoi(e) != 0; }();
    return v; // default OFF: E1 2-pass residual changes readout values; enable explicitly for A/B
}
static Var hgmx_diffusive_refine(const SXPLModel& m, ModelAutograd& ag, Var v_t, float alpha) {
    Var cur = v_t;
    for (int it = 0; it < 2; ++it)
        cur = ag.add(cur, ag.scale(causal_event_attn(m, ag, cur), alpha));
    return cur;
}
static Var event_readout(const SXPLModel& m, ModelAutograd& ag, Var v_t) {
    if (hgmx_state_diff_enabled()) {
        static const float alpha = []() {
            const char* e = std::getenv("SXPL_HGMX_DIFF_ALPHA"); return e ? (float)std::atof(e) : 0.25f;
        }();
        return hgmx_diffusive_refine(m, ag, v_t, alpha);
    }
    return r7_causal_attn_enabled() ? causal_event_attn(m, ag, v_t) : v_t;
}
// B5 FIX: dual-channel readout gate. Detects MCQ option protocol ("A. " / "B. " / "C. " / "D. ")
// in the current chunk or the event carry state and separates format-token logits from
// fact-token logits into two orthogonal sub-spaces of the existing tied head, with zero new params.
static bool r8_dual_readout_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_R8_DUAL_READOUT"); return !(e && std::atoi(e) == 0); }();
    return v;
}
// CARM-X C2: causal addressable episodic memory read/write (zero new parameters).
// M = {K,V}: K [B,M,D_q] content address, V [B,M,Ds] fact value.
// Surprise-gated retention: only the slot best matching the current write key is updated,
// so unrelated new facts do not overwrite older unrelated facts.
static Var mean_seq(ModelAutograd& ag, Var x) { // x [B,S,C] -> [B,C]
    int64_t B = x.t.shape[0], S = x.t.shape[1], C = x.t.shape[2];
    Tensor ones = ag.alloc_out({B, 1, S}, DType::BF16).t;
    ag.b->fill(ones, 1.0f / (float)S);
    return ag.reshape(ag.bmm_nn(ag.constant(ones), x), {B, C});
}
// CARM-X C3/C4: learnable content-addressed relational memory write/read.
// Write uses dedicated w_carm_k (address) and low-rank w_carm_v_a/b (fact value);
// Read uses 4 learnable relational query heads (w_carm_head) over M slots and a
// zero-initialised answer-path gate (w_carm_gate) so legacy checkpoints load bitwise.
struct CarmMem { Var K, V; };
// Expand [B,cols] Var into a [B,M,cols] constant by host row replication (no K=1 GEMM).
static Var const_batch_row_broadcast(ModelAutograd& ag, Var row_bvar, int64_t B, int64_t M, int64_t cols) {
    // SXPL-UGD-F P0: fused device-side broadcast (no D2H/H2D sync, differentiable).
    Tensor out = ag.alloc_out({B, M, cols}, DType::BF16).t;
    sxpl_launch_broadcast_rows((const uint16_t*)row_bvar.t.ptr, (uint16_t*)out.ptr,
                               B, M, cols, hipStreamDefault);
    int pi = row_bvar.idx;
    return ag.push(out, [&ag, pi, B, M, cols, src_t = row_bvar.t](TapeNode& self) {
        if (pi < 0 || !ag.enabled) return;
        Tensor dx_f32 = ag.alloc_out({B, cols}, DType::F32).t;
        sxpl_launch_broadcast_rows_bwd((const uint16_t*)self.grad.ptr, (float*)dx_f32.ptr,
                                       B, M, cols, hipStreamDefault);
        Tensor dx_bf = ag.alloc_out({B, cols}, DType::BF16).t;
        sxpl_launch_cast_f32_bf16((const float*)dx_f32.ptr, (uint16_t*)dx_bf.ptr,
                                  (int64_t)B * cols, hipStreamDefault);
        ag.acc_at_offset(pi, 0, dx_bf);
    });
}
static CarmMem carm_write_chunk(ModelAutograd& ag, const SXPLModel& m, Var K_old, Var V_old,
                                Var v_t, Var ev_msg, float inv_sqrt_dq) {
    (void)v_t; // write key derives from ev_msg only; all four paths agree
    int64_t B = K_old.t.shape[0], M = K_old.t.shape[1];
    int64_t Dq = K_old.t.shape[2], Ds = V_old.t.shape[2];
    Var msg_mean = ag.scale(mean_seq(ag, ev_msg), 16.0f); // [B,Ds] compensate p_str gating
    Var k_w = ag.rmsnorm(ag.linear(msg_mean, m.p("w_carm_k"), m.p("b_carm_k")), m.p("w_q_norm")); // [B,D_q]
    Var v_mid = ag.silu(ag.linear(msg_mean, m.p("w_carm_v_a"), nullptr)); // [B,64]
    Var v_w = ag.linear(v_mid, m.p("w_carm_v_b"), nullptr);               // [B,Ds]
    UgdFields uf;
    if (ugd_enabled()) {
        // UGD: X_{t+1} = (1 - eps*tau)*X_t + omega*delta - eta*G^{-1}grad Phi
        uf = ugd_compute_fields(ag, m, msg_mean, "b_ugd_eps");
        static const float eta = []() { const char* e = std::getenv("SXPL_UGD_ETA"); return e ? (float)std::atof(e) : 0.05f; }();
        Var one_m_tau1 = ag.sub(const_scalar_broadcast(ag, 1.0f, B, Ds),
                                scalar_to_matrix(ag, uf.tau1_v, B, Ds));
        Var retain = ag.sub(ag.constant(ones_like_rows(ag, B, Ds)), ag.mul(uf.eps, one_m_tau1));
        Var diff = ag.add(ag.mul(retain, v_w), ag.mul(uf.omega, uf.delta));
        v_w = ag.sub(diff, ag.scale(uf.grad_phi, eta));
    }
    Var sim = ag.scale(ag.bmm_nt(ag.reshape(k_w, {B, 1, Dq}), K_old), inv_sqrt_dq); // [B,1,M]
    Var p_slot = ag.softmax_rows(ag.scale(ag.reshape(sim, {B, M}), 16.0f)); // [B,M] sharp slot selection
    // CARM-X Surprise-Gated Retention: surprise = 1 - max_j p_slot[j] (novel input vs all slots).
    // alpha = sigmoid(<v_w, w_carm_surp> + b_carm_surp) gates the write strength so novel facts
    // update without indiscriminately overwriting unrelated old slots. Zero w_carm_surp and
    // b_carm_surp=-4 give alpha~0.018; gated by an explicit env default ON.
    static const bool surp_on = []() {
        const char* e = std::getenv("SXPL_CARM_SURPRISE"); return !(e && std::atoi(e) == 0);
    }();
    if (surp_on && m.p("w_carm_surp") && m.p("b_carm_surp")) {
        Var sw = ag.reshape(ag.linear(v_w, m.p("w_carm_surp"), nullptr), {B, 1}); // [B,1]
        sw = ag.add(sw, param_broadcast_rows(ag, m.p("b_carm_surp"), 0, B, 1));
        Var alpha = ag.sigmoid(sw);                                    // [B,1]
        Tensor st = ag.alloc_out({B, 1}, DType::BF16).t;
        sxpl_launch_slot_surprise((const uint16_t*)p_slot.t.ptr, (uint16_t*)st.ptr, B, M, hipStreamDefault);
        int pi = p_slot.idx;
        Var surp_v = ag.push(st, [&ag, pi, B, M, p_t = p_slot.t](TapeNode& self) {
            if (pi < 0 || !ag.enabled) return;
            Tensor dp = ag.alloc_out({B, M}, DType::BF16).t;
            sxpl_launch_slot_surprise_bwd((const uint16_t*)self.grad.ptr, (const uint16_t*)p_t.ptr,
                                          (uint16_t*)dp.ptr, B, M, hipStreamDefault);
            ag.acc_at_offset(pi, 0, dp);
        });
        Var surp_row = ag.reshape(const_batch_row_broadcast(ag, surp_v, B, M, 1), {B, M});
        Var alpha_row = ag.reshape(const_batch_row_broadcast(ag, alpha, B, M, 1), {B, M});
        Var boost = ag.add(const_scalar_broadcast(ag, 1.0f, B, M),
                           ag.mul(surp_row, alpha_row));
        p_slot = ag.mul(p_slot, boost); // [B,M]
    }
    // P1 affine-composable update: K_{c+1} = A_c*K_c + B_c, V_{c+1} = A_c*V_c + B_c,
    // where A_c = 1 - p_slot*(1-tau), B_c = p_slot*w_new. Associative across chunks
    // ((A2*A1, A2*B1+B2)) -> eligible for chunkwise prefix scan.
    Var wk, wv;
    if (ugd_enabled()) {
        // L2 persistent address (tau2), L1 episodic value (tau1) -- differentiable scalars.
        wk = ag.mul(ag.reshape(p_slot, {B * M}),
                    ag.reshape(scalar_to_matrix(ag, ag.sub(const_scalar_broadcast(ag, 1.0f, 1, 1), uf.tau2_v), B * M, 1), {B * M}));
        wv = ag.mul(ag.reshape(p_slot, {B * M}),
                    ag.reshape(scalar_to_matrix(ag, ag.sub(const_scalar_broadcast(ag, 1.0f, 1, 1), uf.tau1_v), B * M, 1), {B * M}));
    } else {
        wk = ag.reshape(p_slot, {B * M});
        wv = ag.reshape(p_slot, {B * M});
    }
    Var kw_rep = const_batch_row_broadcast(ag, k_w, B, M, Dq); // [B,M,Dq], no K=1 GEMM
    Var vw_rep = const_batch_row_broadcast(ag, v_w, B, M, Ds); // [B,M,Ds]
    Var dK = ag.mul_rows(ag.reshape(ag.sub(kw_rep, K_old), {B * M, Dq}), wk);
    Var dV = ag.mul_rows(ag.reshape(ag.sub(vw_rep, V_old), {B * M, Ds}), wv);
    return {ag.add(K_old, ag.reshape(dK, {B, M, Dq})), ag.add(V_old, ag.reshape(dV, {B, M, Ds}))};
}
static Var carm_read(ModelAutograd& ag, const SXPLModel& m, Var v_t, Var K, Var V,
                     int64_t B, int64_t S, float inv_sqrt_dq) {
    int64_t Dq = K.t.shape[2], Ds = V.t.shape[2], M = K.t.shape[1];
    Var q_carm = ag.rmsnorm(ag.linear(ag.reshape(v_t, {B * S, v_t.t.shape[2]}),
                                      m.p("w_carm_q"), m.p("b_carm_q")), m.p("w_q_norm")); // [B*S,D_q]
    // 4 relational heads via learnable query bias; zero-init head makes heads identical at start.
    Var heads_sum;
    for (int h = 0; h < 4; ++h) {
        Var bias_rep = param_broadcast_rows(ag, m.p("w_carm_head"), h, B * S, Dq); // [B*S,Dq], differentiable
        Var qh = ag.add(q_carm, bias_rep);
        Var sc = ag.scale(ag.bmm_nt(ag.reshape(qh, {B, S, Dq}), K), inv_sqrt_dq); // [B,S,M]
        static const bool geom_dist = []() {
            const char* e = std::getenv("SXPL_UGD_GEOM_DIST"); return e && std::atoi(e) != 0;
        }();
        // Detached address coordinates (used by U1 geometric distance and P3 coarse centroids).
        auto kh = ag.b->to_host_vec<uint16_t>(K.t);
        if (geom_dist) {
            // U1 geometric query anchor: s = -||a - r_i||^2 + b = 2 a·r_i - ||r_i||^2 (+const), detached address norm.
            std::vector<uint16_t> norm2((size_t)B * M, 0);
            for (int64_t i = 0; i < (int64_t)B * M; ++i) {
                double s = 0;
                for (int64_t d = 0; d < Dq; ++d) {
                    float u = ugd_bf2f(kh[(size_t)(i * Dq + d)]);
                    s += u * u;
                }
                float v = (float)(s * inv_sqrt_dq);
                uint32_t f; std::memcpy(&f, &v, 4);
                norm2[(size_t)i] = (uint16_t)(f >> 16);
            }
            std::vector<uint16_t> n2_full((size_t)B * S * M);
            for (int64_t b = 0; b < B; ++b)
                for (int64_t s = 0; s < S; ++s)
                    std::memcpy(n2_full.data() + ((size_t)b * S + s) * M,
                                norm2.data() + (size_t)b * M, (size_t)M * 2);
            Tensor n2t3 = ag.alloc_out({B, S, M}, DType::BF16).t;
            ag.b->copy_h2d(n2t3.ptr, n2_full.data(), n2_full.size() * 2);
            sc = ag.sub(ag.scale(sc, 2.0f), ag.constant(n2t3)); // [B,S,M]
        }
        // UGD-F P3: two-level geometric addressing. Coarse region centroids (R=8, 8 slots/region)
        // score all regions with the same detached-norm geometric distance; TopK regions are
        // retained by masking the fine-level score before softmax. Oracle (all M slots) stays
        // available via SXPL_UGD_TWOLEVEL=0. No new parameters, no K=1 GEMM.
        static const bool twolevel = []() {
            const char* e = std::getenv("SXPL_UGD_TWOLEVEL"); return e && std::atoi(e) != 0;
        }();
        static const int top_regions = []() {
            const char* e = std::getenv("SXPL_UGD_TOP_REGIONS");
            int v = e ? std::atoi(e) : 2;
            return std::max(1, std::min(8, v));
        }();
        if (twolevel && M >= 16) {
            const int R = 8, per = (int)(M / R); // M=64 -> 8 slots/region
            // Coarse centroids from detached current address coordinates K (host-side mean).
            std::vector<uint16_t> cent((size_t)B * R * Dq, 0);
            std::vector<uint16_t> cent_n2((size_t)B * R, 0);
            for (int64_t b = 0; b < B; ++b) {
                for (int r = 0; r < R; ++r) {
                    double n2 = 0;
                    for (int64_t d = 0; d < Dq; ++d) {
                        double acc = 0;
                        for (int j = 0; j < per; ++j)
                            acc += ugd_bf2f(kh[(size_t)((b * M + r * per + j) * Dq + d)]);
                        float v = (float)(acc / per);
                        uint32_t f; std::memcpy(&f, &v, 4);
                        cent[((size_t)b * R + r) * Dq + d] = (uint16_t)(f >> 16);
                        n2 += v * v;
                    }
                    uint32_t fn; float nn = (float)n2; std::memcpy(&fn, &nn, 4);
                    cent_n2[(size_t)b * R + r] = (uint16_t)(fn >> 16);
                }
            }
            // Materialize centroids on device (rocBLAS requires device pointers, not host).
            Tensor cent_dev = ag.alloc_out({B, R, Dq}, DType::BF16).t;
            ag.b->copy_h2d(cent_dev.ptr, cent.data(), cent.size() * 2);
            // Coarse score: 2*qh·centroid - ||centroid||^2 (same scale as fine score).
            Var sc_c = ag.scale(ag.bmm_nt(ag.reshape(qh, {B, S, Dq}),
                                          ag.constant(cent_dev)), 2.0f * inv_sqrt_dq);
            std::vector<uint16_t> cn_full((size_t)B * S * R);
            for (int64_t b = 0; b < B; ++b)
                for (int64_t s = 0; s < S; ++s)
                    std::memcpy(cn_full.data() + ((size_t)b * S + s) * R,
                                cent_n2.data() + (size_t)b * R, (size_t)R * 2);
            Tensor cnt = ag.alloc_out({B, S, R}, DType::BF16).t;
            ag.b->copy_h2d(cnt.ptr, cn_full.data(), cn_full.size() * 2);
            sc_c = ag.sub(sc_c, ag.constant(cnt)); // [B,S,R]
            auto coarse = ag.b->to_host_vec<uint16_t>(sc_c.t);
            // Fine score on the selected top_regions only; unselected slots get -1e4.
            std::vector<uint16_t> mask((size_t)B * S * M);
            uint16_t one, zero;
            uint32_t f1 = 0x3F800000u; std::memcpy(&one, &f1, 4);
            uint32_t f0 = 0x00000000u; std::memcpy(&zero, &f0, 4);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    int order[8]; float val[8];
                    for (int r = 0; r < R; ++r) {
                        order[r] = r;
                        val[r] = ugd_bf2f(coarse[((size_t)b * S + s) * R + r]);
                    }
                    for (int a = 0; a < R; ++a)
                        for (int c = a + 1; c < R; ++c)
                            if (val[c] > val[a]) { std::swap(val[a], val[c]); std::swap(order[a], order[c]); }
                    for (int m = 0; m < M; ++m) mask[((size_t)b * S + s) * M + m] = zero;
                    for (int a = 0; a < top_regions; ++a)
                        for (int j = 0; j < per; ++j)
                            mask[((size_t)b * S + s) * M + order[a] * per + j] = one;
                }
            }
            Tensor mt = ag.alloc_out({B, S, M}, DType::BF16).t;
            ag.b->copy_h2d(mt.ptr, mask.data(), mask.size() * 2);
            // (1-mask)*(-1e4) = mask*(+1e4) - 1e4; softmax is shift-invariant so -1e4 drops.
            sc = ag.add(sc, ag.mul(ag.constant(mt), const_scalar_broadcast(ag, 1e4f, B * S, M)
                                                     .t.view({B, S, M})));
        }
        // CARM-X relational retrieval: s_{t,i} = -d(a_t,r_i)^2 + b_theta(Q_t, r_i)
        // Slot relation bias b_theta is zero-init so legacy checkpoints stay bitwise.
        if (ParamTensor* sb = m.p("w_carm_slot_bias")) {
            Var sb_row = param_broadcast_rows(ag, sb, 0, B * S, M);
            sc = ag.add(sc, ag.reshape(sb_row, {B, S, M}));
        }
        Var p = ag.softmax_rows(sc);
        Var vh = ag.bmm_nn(p, V); // [B,S,Ds]
        heads_sum = heads_sum.valid() ? ag.add(heads_sum, vh) : vh;
    }
    Var r_mem = ag.scale(heads_sum, 0.25f); // [B,S,Ds]
    Var gate = ag.silu(param_broadcast_rows(ag, m.p("w_carm_gate"), 0, B * S, Ds)); // differentiable, zero-init => bitwise legacy
    Var r_flat = ag.reshape(r_mem, {B * S, Ds});
    // CARM-X multi-layer read re-entry: G^{(l)}(H^{(l-1)}, R_t) with rational SXPL fusion.
    // Lets language / reasoning / answer stages re-access memory, not only the SLP exit.
    // Zero-init w_carm_fuse_gate keeps legacy checkpoints bitwise.
    if (ParamTensor* fg = m.p("w_carm_fuse_gate")) {
        Var fg_rep = param_broadcast_rows(ag, fg, 0, B * S, Ds);
        Var fused = run_rat(ag, ag.linear(r_flat, m.p("w_carm_fuse"), nullptr),
                            find_rat(m, "rat_ugd", 8, (int)Ds, m.cfg.rat_den_floor));
        r_flat = ag.add(r_flat, ag.mul(fused, fg_rep));
    }
    return ag.mul(r_flat, gate);
}
// CARM-X C1: independent Read Router over the full N-node manifold H_{t-1},
// decoupled from the write/active-node set act_idx_prev (A nodes). Zero new params.
static bool carm_read_router_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_CARM_READ_ROUTER"); return !(e && std::atoi(e) == 0); }();
    return v;
}
// Broadcast [1,N,M] -> [rows,N,M] with differentiable gradient sum-back.
// bmm_* in this backend does NOT support batch-dimension broadcasting, so all
// single-batch tensors must be materialised to the full batch before bmm.
static Var batch_broadcast_b1(ModelAutograd& ag, Var x, int64_t rows) {
    int64_t cols = x.t.numel(); // [1,N,M] flattened
    Tensor out = ag.alloc_out({rows, cols}, DType::BF16).t;
    sxpl_launch_broadcast_rows((const uint16_t*)x.t.ptr, (uint16_t*)out.ptr, 1, rows, cols, hipStreamDefault);
    int xi = x.idx;
    return ag.push(out, [&ag, xi, rows, cols, src_t = x.t](TapeNode& self) {
        if (xi < 0 || !ag.enabled) return;
        Tensor dx_f = ag.alloc_out({1, cols}, DType::F32).t;
        sxpl_launch_broadcast_rows_bwd((const uint16_t*)self.grad.ptr, (float*)dx_f.ptr, 1, rows, cols, hipStreamDefault);
        Tensor dx = ag.alloc_out({1, cols}, DType::BF16).t;
        sxpl_launch_cast_f32_bf16((const float*)dx_f.ptr, (uint16_t*)dx.ptr, cols, hipStreamDefault);
        ag.acc_at_offset(xi, 0, dx.view(src_t.shape));
    });
}

// SXPL-DFR: Direct Fact-to-Response decision operator.
// F_theta(q,R,o_i) = rational( silu(W_q q) * silu(W_r R) * (W_o emb[o_i]) ),
// s_i = s_base(o_i) + lambda_i * F_theta(q,R,o_i), applied ONLY to option columns A/B/C/D.
// Zero-init w_dfr_lambda => exact legacy logits; gradients reach w_emb[fact] via R and
// w_emb[option] via emb[o_i], giving a short direct supervision path that bypasses
// act_idx_prev routing and the long SLP chain.
// FCR P0 fix: `cand_ids` is the ANSWER CANDIDATE token list [B, K], NOT context fact tokens.
// F_theta(q,f,a_i) scores how well candidate a_i matches (question, fact), and the fused
// kernel adds the increment to logits[:, cand_ids] only.
static Var dfr_direct_logits(ModelAutograd& ag, const SXPLModel& m, Var logits, Var v_t_c, Var R_c,
                             int64_t B, int64_t S, Tensor oracle_ids = Tensor(), Tensor cand_ids = Tensor(),
                             Var* fact_score_out = nullptr) {
    const int V = m.cfg.vocab;
    const std::vector<int32_t> opt_ids = {'A', 'B', 'C', 'D'};
    const int64_t D_dfr = m.p("w_dfr_q")->shape[0];
    Var qf;
    Var rf;
    if (oracle_ids.valid() && oracle_ids.numel() == B * S) {
        // Oracle distillation: gold fact is the ONLY factor that varies between A/B rows.
        // Use a fixed answer-prompt query embedding so q does not leak the answer token
        // at ans_pos; this isolates the decision operator's true fact-conditioning ceiling.
        Tensor q_ids = ag.alloc_out({B * S}, DType::I32).t;
        std::vector<int32_t> pq((size_t)(B * S), 14); // 14 = <ans>
        ag.b->copy_h2d(q_ids.ptr, pq.data(), (size_t)(B * S) * 4);
        Var qe = ag.embedding(q_ids, m.p("w_emb"));
        qf = ag.silu(ag.linear(qe, m.p("w_dfr_q"), nullptr));
        Var oe_gold = ag.embedding(oracle_ids, m.p("w_emb")); // [B*S,D_tok]
        rf = ag.silu(ag.linear(oe_gold, m.p("w_dfr_r"), nullptr));
    } else {
        qf = ag.silu(ag.linear(ag.reshape(v_t_c, {B * S, v_t_c.t.shape[2]}), m.p("w_dfr_q"), nullptr));
        rf = ag.silu(ag.linear(ag.reshape(R_c, {B * S, R_c.t.shape[2]}), m.p("w_dfr_r"), nullptr));
    }
    // Entity/Relation/Source explicit record modulation: zero-init gate => exact legacy.
    if (m.carm_E && m.carm_Src && m.carm_B == B && m.p("w_dfr_ers_gate")) {
        int Dq = m.cfg.d_slp_q, Ms = m.carm_M;
        auto eh = ag.b->to_host_vec<uint16_t>(Tensor(m.carm_E, DType::BF16, {B, Ms, Dq}, false));
        auto sh = ag.b->to_host_vec<uint16_t>(Tensor(m.carm_Src, DType::BF16, {B, Ms, 1}, false));
        if ((int)eh.size() == B * Ms * Dq && (int)sh.size() == B * Ms) {
            std::vector<uint16_t> esum((size_t)B * 4, 0);
            for (int64_t b = 0; b < B; ++b) {
                double e0 = 0, e1 = 0, s0 = 0;
                for (int j = 0; j < Ms; ++j) {
                    size_t off = (size_t)(b * Ms + j) * Dq;
                    // Entity half vs Relation half of the explicit address key.
                    for (int d = 0; d < Dq; ++d) {
                        float v = ugd_bf2f(eh[off + d]);
                        if (d < Dq / 2) e0 += v; else e1 += v;
                    }
                    s0 += ugd_bf2f(sh[(size_t)(b * Ms + j)]);
                }
                float v[4] = {(float)(e0 / Ms * 0.25f), (float)(e1 / Ms * 0.25f),
                              (float)(s0 / Ms * 0.25f), 1.0f};
                for (int c = 0; c < 4; ++c) esum[(size_t)b * 4 + c] = ugd_f2bf(v[c]);
            }
            Tensor et = ag.alloc_out({B * S, 4}, DType::BF16).t;
            std::vector<uint16_t> et_full((size_t)B * S * 4);
            for (int64_t b2 = 0; b2 < B; ++b2)
                for (int64_t s = 0; s < S; ++s)
                    std::memcpy(et_full.data() + ((size_t)b2 * S + s) * 4, esum.data() + (size_t)b2 * 4, 8);
            ag.b->copy_h2d(et.ptr, et_full.data(), et_full.size() * 2);
            Var gate = param_broadcast_rows(ag, m.p("w_dfr_ers_gate"), 0, B * S, 4);
            Var esc = ag.mul(et, gate); // [B*S,4]
            Tensor ones = ag.alloc_out({B * S, D_dfr}, DType::BF16).t;
            ag.b->fill(ones, 1.0f);
            rf = ag.add(rf, ag.mul(esc, ag.constant(ones))); // [B*S,D_dfr]
        }
    }
    Var qr = ag.mul(qf, rf); // [B*S,D_dfr]
    // Persistent device-side option token ids (must NOT live in act_arena: arena resets
    // during chunked train_step would corrupt ids before the embedding backward reads them).
    static std::unordered_map<void*, Tensor> opt_id_cache;
    auto it = opt_id_cache.find(ag.b);
    if (it == opt_id_cache.end()) {
        Tensor t(ag.b->malloc_raw(4 * 4), DType::I32, {4}, false);
        ag.b->copy_h2d(t.ptr, opt_ids.data(), 4 * 4);
        it = opt_id_cache.emplace(ag.b, t).first;
    }
    Tensor ids4 = it->second;
    Var oe = ag.embedding(ids4, m.p("w_emb")); // [4,D_tok]
    Var of = ag.linear(oe, m.p("w_dfr_o"), nullptr); // [4,D_dfr]
    Var of_rep = batch_broadcast_b1(ag, ag.reshape(of, {1, 4 * D_dfr}), B); // [B,4,D_dfr]
    Var qrr = run_rat(ag, qr, find_rat(m, "rat_dfr", 4, (int)D_dfr, m.cfg.rat_den_floor)); // [B*S,D_dfr]
    Var F = ag.reshape(ag.bmm_nt(ag.reshape(qrr, {B, S, D_dfr}), ag.reshape(of_rep, {B, 4, D_dfr})),
                       {B * S, 4}); // [B*S,4] fact-option compatibility score
    // DFR direct decision: linear 0.05 scaling keeps the branch small without introducing
    // saturating sigmoid derivatives (which would turn Inf*0 from the CE backward into NaN).
    // Zero-init w_dfr_lambda => exact legacy logits.
    Var lam = param_broadcast_rows(ag, m.p("w_dfr_lambda"), 0, B * S, 4);
    Var Fs = ag.scale(ag.mul(F, lam), 0.5f); // [B*S,4]
    (void)fact_score_out;
    // Fused 4-column option add: avoids a [B*S,4,V] GEMM (which would allocate ~400MB
    // in the backward grad arena) and passes dlogits straight through to the parent.
    int64_t M = B * S;
    Tensor out = ag.alloc_out({M, V}, DType::BF16).t;
    sxpl_launch_dfr_option_add((const uint16_t*)logits.t.ptr, (const uint16_t*)Fs.t.ptr,
                               (uint16_t*)out.ptr, M, V, opt_ids[0], opt_ids[1], opt_ids[2], opt_ids[3],
                               hipStreamDefault);
    int li = logits.idx, fi = Fs.idx;
    Tensor lt = logits.t;
    logits = ag.push(out, [&ag, li, fi, lt, M, V, o0 = opt_ids[0], o1 = opt_ids[1], o2 = opt_ids[2], o3 = opt_ids[3]](TapeNode& self) {
        if (li >= 0) ag.acc_at_offset(li, 0, self.grad.view(lt.shape));
        if (fi >= 0) {
            Tensor df = ag.alloc_out({M, 4}, DType::BF16).t;
            sxpl_launch_dfr_option_bwd((const uint16_t*)self.grad.ptr, (uint16_t*)df.ptr,
                                       M, V, o0, o1, o2, o3, hipStreamDefault);
            ag.acc_at_offset(fi, 0, df);
        }
    });
    // Answer-candidate compatibility branch: F_theta(q, f, a_i) for every candidate a_i in
    // cand_ids [B,K]. Increments are scattered ONLY to logits[:, cand_ids[a_i]], so fact
    // conditioning directly changes the relative advantage of competing ANSWER candidates.
    if (cand_ids.valid() && cand_ids.numel() >= B && m.p("w_dfr_ctx_lambda")) {
        int64_t S_q = M / B, K_cand = cand_ids.numel() / B;
        Tensor cand_t = cand_ids.view({B, K_cand});
        Var oe_cand = ag.embedding(cand_t, m.p("w_emb")); // [B*K_cand,D_tok]
        Var of_cand = ag.linear(oe_cand, m.p("w_dfr_o"), nullptr); // [B*K_cand,D_dfr]
        Var f_cand = ag.bmm_nt(ag.reshape(qrr, {B, S_q, D_dfr}), ag.reshape(of_cand, {B, K_cand, D_dfr}));
        // [B,S_q,K_cand] answer-candidate compatibility scores
        if (fact_score_out) *fact_score_out = f_cand;
        Var lam_c = ag.reshape(param_broadcast_rows(ag, m.p("w_dfr_ctx_lambda"), 0, B * S_q * K_cand, 1),
                               {B, S_q, K_cand});
        Var fc = ag.scale(ag.mul(f_cand, lam_c), 0.5f);
        Tensor cand_out = ag.alloc_out({M, V}, DType::BF16).t;
        sxpl_launch_dfr_ctx_add((const uint16_t*)logits.t.ptr, (const uint16_t*)fc.t.ptr,
                                (const int32_t*)cand_t.ptr, (uint16_t*)cand_out.ptr,
                                (int)B, (int)S_q, V, (int)K_cand, hipStreamDefault);
        int lgi = logits.idx, fci = fc.idx;
        Tensor lgt = logits.t;
        logits = ag.push(cand_out, [&ag, lgi, fci, lgt, cand_t, B, S_q, V, K_cand](TapeNode& self) {
            if (lgi >= 0) ag.acc_at_offset(lgi, 0, self.grad.view(lgt.shape));
            if (fci >= 0) {
                Tensor df = ag.alloc_out({B, S_q, K_cand}, DType::BF16).t;
                sxpl_launch_dfr_ctx_bwd((const uint16_t*)self.grad.ptr, (const int32_t*)cand_t.ptr,
                                        (uint16_t*)df.ptr, (int)B, (int)S_q, V, (int)K_cand, hipStreamDefault);
                ag.acc_at_offset(fci, 0, df);
            }
        });
    }
    return logits;
}
static Var compute_slp_logits(const SXPLModel& m, ModelAutograd& ag, Var H_prev_outer, Tensor act_idx_prev, Var v_t_c,
                              Var* r_out = nullptr, Var ev_msg_c = Var(), Tensor ids_c = Tensor(), int last_pos = -1,
                              Var mem_K = Var(), Var mem_V = Var(), Tensor oracle_ids = Tensor(),
                              Tensor cand_ids = Tensor(), Var* fact_score_out = nullptr) {
    const ModelConfig& c = m.cfg;
    int64_t B = H_prev_outer.t.shape[0], S = v_t_c.t.shape[1];
    int A = c.active_nodes, Ds = c.state_width, C_ev = c.d_ev, D_q = c.d_slp_q, V = c.vocab;
    int64_t D_slp = c.d_slp_hid, D_tok = c.token_width;

    Var h_prev_act = ag.gather_distinct(H_prev_outer, act_idx_prev); // [B, A, Ds]
    // E1 DAR: Dense Backpropagation straight-through path. Forward adds exact zero (h + (x-detach(x)) = h),
    // so hard Top-A inference/logits are bitwise unchanged; backward sends LM-loss gradient through the
    // dense softmax(AGE) readout directly into w_age1/w_age2.
    if (m.dar_enabled_cfg && dar_enabled() && ag.enabled) {
        int64_t N = H_prev_outer.t.shape[1];
        Var a1 = ag.silu(ag.linear(ag.reshape(H_prev_outer, {B * N, Ds}), m.p("w_age1"), m.p("b_age1")));
        Var as = ag.linear(a1, m.p("w_age2"), m.p("b_age2"));
        Var pc = ag.reshape(ag.softmax_rows(ag.scale(ag.reshape(as, {B, N}), 0.25f)), {B, 1, N}); // tau=4
        Var hd = ag.bmm_nn(pc, ag.reshape(H_prev_outer, {B, N, Ds})); // [B, 1, Ds]
        Tensor ones_t = ag.alloc_out({B, A, 1}, DType::BF16).t;
        ag.b->fill(ones_t, 1.0f);
        Var hd_rep = ag.bmm_nn(ag.constant(ones_t), hd); // [B, A, Ds]
        h_prev_act = ag.add(h_prev_act, ag.sub(hd_rep, ag.constant(hd_rep.t)));
    }
    Var q_n = ag.rmsnorm(ag.linear(ag.reshape(v_t_c, {B * S, C_ev}), m.p("w_slp_q"), m.p("b_slp_q")), m.p("w_q_norm"));
    Var r_t;
    if (carm_read_router_enabled()) {
        // CARM-X C1: read over ALL N nodes of H_{t-1}, not only the A nodes selected by the
        // previous chunk's write routing. Reuses w_slp_k/b_slp_k (zero new params) and keeps
        // strict causality (H_{t-1} only) in train / eval / infer.
        int64_t N = H_prev_outer.t.shape[1];
        Var k_all = ag.linear(ag.reshape(H_prev_outer, {B * N, Ds}), m.p("w_slp_k"), m.p("b_slp_k"));
        Var sc_all = ag.scale(ag.bmm_nt(ag.reshape(q_n, {B, S, D_q}), ag.reshape(k_all, {B, N, D_q})),
                              1.0f / std::sqrt((float)D_q));
        Var p_all = ag.softmax_rows(sc_all); // [B, S, N]
        r_t = ag.bmm_nn(p_all, ag.reshape(H_prev_outer, {B, N, Ds})); // [B, S, Ds]
    } else {
        Var k_n = ag.linear(ag.reshape(h_prev_act, {B * A, Ds}), m.p("w_slp_k"), m.p("b_slp_k"));
        Var scores_tn = ag.scale(ag.bmm_nt(ag.reshape(q_n, {B, S, D_q}), ag.reshape(k_n, {B, A, D_q})), 1.0f / std::sqrt((float)D_q));
        Var p_tn = ag.softmax_rows(scores_tn); // [B, S, A] (token x node, never token x token)
        r_t = ag.bmm_nn(p_tn, ag.reshape(h_prev_act, {B, A, Ds})); // [B, S, Ds]
    }
    if (r7_readout_enabled() && ev_msg_c.t.valid()) {
        // Same-chunk causal event residual in node-state basis (zero new params).
        r_t = ag.add(r_t, ag.scale(ev_msg_c, 0.5f));
    }
    if (mem_K.t.valid() && mem_V.t.valid()) {
        // CARM-X C4: learnable 4-head relational retrieval, gated into the answer readout path.
        Var r_mem = carm_read(ag, m, v_t_c, mem_K, mem_V, B, S, 1.0f / std::sqrt((float)D_q));
        r_t = ag.add(r_t, ag.reshape(r_mem, {B, S, Ds}));
    }
    if (r_out) *r_out = r_t;

    Var cat = ag.concat({v_t_c, r_t}); // [B, S, C_ev + Ds]
    Var u_slp = ag.linear(cat, m.p("w_slp_in"), m.p("b_slp_in"));
    Var h_slp = run_rat(ag, u_slp, find_rat(m, "rat_slp", c.rat_groups_slp, (int)D_slp, c.rat_den_floor));
    Var h_slp_n = ag.rmsnorm(h_slp, m.p("w_slp_norm"));
    Var q_lm = ag.rmsnorm(ag.linear(h_slp_n, m.p("w_slp_out"), m.p("b_slp_out")), m.p("w_lm_norm"));
    // Fact-Option direct alignment: r_t (retrieved fact residual) -> LM head query space.
    // Zero-init w_align_gate => exact legacy q_lm; once trained, gradient flows into
    // w_emb[fact] and w_emb[option] through the tied head to close the orthogonal gap.
    static const bool fact_align_on = []() {
        const char* e = std::getenv("SXPL_FACT_ALIGN"); return !(e && std::atoi(e) == 0);
    }();
    if (fact_align_on && m.p("w_align_r") && m.p("w_align_q") && m.p("w_align_gate")) {
        Var r_proj = ag.linear(ag.reshape(r_t, {B * S, Ds}), m.p("w_align_r"), nullptr); // [B*S,D_tok]
        Var q_delta = ag.linear(ag.silu(r_proj), m.p("w_align_q"), nullptr);             // [B*S,D_tok]
        Var agate = ag.silu(param_broadcast_rows(ag, m.p("w_align_gate"), 0, B * S, D_tok));
        q_lm = ag.add(q_lm, ag.mul(q_delta, agate));
    }
    static const float logit_scale = []() {
        const char* e = std::getenv("SXPL_LOGIT_SCALE");
        return e ? (float)std::atof(e) : 1.0f;
    }();
    Var q_lm_s = (logit_scale == 1.0f) ? q_lm : ag.scale(q_lm, logit_scale);
    // R6 diagnostic-only stage dump (env SXPL_R6_DIAG_DIR, default off, zero cost in normal runs)
    static const std::string r6_dir = []() { const char* e = std::getenv("SXPL_R6_DIAG_DIR"); return e ? std::string(e) : std::string(); }();
    if (!r6_dir.empty() && !ag.enabled) {
        static int r6_call = 0;
        int tag = r6_call++;
        auto dump = [&](const char* nm, Tensor t) {
            std::string path = r6_dir + "/" + std::to_string(tag) + "_" + nm + ".u16";
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            auto v = ag.b->to_host_vec<uint16_t>(t);
            if (v.size()) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * 2));
        };
        dump("v_t", v_t_c.t); dump("r_t", r_t.t); dump("u_slp", u_slp.t);
        dump("h_slp", h_slp.t); dump("q_lm", q_lm.t);
        Var lg_chk = ag.linear(ag.reshape(q_lm_s, {B * S, D_tok}), m.p("w_emb"), nullptr);
        dump("logits", lg_chk.t);
        return lg_chk;
    }
    Var logits = ag.linear(ag.reshape(q_lm_s, {B * S, D_tok}), m.p("w_emb"), nullptr); // [B*S, V] tied w_emb
    if (r8_dual_readout_enabled() && ids_c.valid() && ids_c.numel() >= (int64_t)B * S) {
        // B5 FIX: per-row protocol gate. Rows containing the MCQ option protocol
        // ("A. "/"B. "/"C. "/"D. ") route their final answer logits through the
        // option-letter sub-space (w_emb[48..51] + <end>), while non-MCQ rows keep
        // the full fact vocabulary. Zero new parameters; gate is derived strictly
        // from the input tokens, identical in train / eval / infer.
        Tensor gate_t, inv_t, opt_mask_t;
        m.dual_gate_tensor((int)B, (int)S, ids_c, last_pos, gate_t, inv_t, opt_mask_t);
        Var gate = ag.constant(gate_t);
        Var gate_inv = ag.constant(inv_t);
        Var logits_base = logits;
        Var logits_opt = ag.add(logits_base, ag.constant(opt_mask_t));
        logits = ag.add(ag.mul_rows(logits_opt, ag.reshape(gate, {B * S})),
                        ag.mul_rows(logits_base, ag.reshape(gate_inv, {B * S})));
    }
    if (r7_head_adapter_enabled()) {
        Var mid = ag.linear(ag.reshape(q_lm_s, {B * S, D_tok}), m.p("w_lm_adapt_a"), nullptr);
        logits = ag.add(logits, ag.linear(mid, m.p("w_lm_adapt_b"), nullptr));
    }
    static const bool dfr_on = []() {
        const char* e = std::getenv("SXPL_DFR"); return !(e && std::atoi(e) == 0);
    }();
    if (dfr_on && m.p("w_dfr_lambda") && m.p("w_dfr_q") && m.p("w_dfr_r") && m.p("w_dfr_o")) {
        logits = dfr_direct_logits(ag, m, logits, v_t_c, r_t, B, S, oracle_ids, cand_ids, fact_score_out);
    }
    return logits;
}

struct BridgeCtl {
    bool ran = false;
    ModelAutograd* iag = nullptr;
    Var rH, rP, rZ, rF;
    Var rRoute;                       // E1 DAR route-loss root (optional)
    bool has_route = false;
    float route_seed = 0.0f;
    int oH = -1, oP = -1, oZ = -1, oF = -1;
    int pH = -1, pP = -1, pZ = -1, pEV = -1, pF = -1;
    size_t* ig_peak_ptr = nullptr;
};

static void run_bridge_once(ModelAutograd* outer_ag, Arena* inner_grad_arena, BridgeCtl* ctl) {
    if (ctl->ran) return;
    ctl->ran = true;
    static bool prof_on = (getenv("SXPL_TIMING") != nullptr);
    static bool skip_inner = (getenv("SXPL_SKIP_INNER_BWD") != nullptr);
    std::chrono::steady_clock::time_point p0, p1, p2;
    if (prof_on) { outer_ag->b->synchronize(); p0 = std::chrono::steady_clock::now(); }
    auto grad_at = [&](int oidx) -> Tensor {
        if (oidx >= 0 && oidx < (int)outer_ag->nodes.size() && outer_ag->nodes[oidx].has_grad)
            return outer_ag->nodes[oidx].grad;
        return Tensor();
    };
    std::vector<Var> iroots = {ctl->rH, ctl->rP, ctl->rZ};
    std::vector<Tensor> grads = {grad_at(ctl->oH), grad_at(ctl->oP), grad_at(ctl->oZ)};
    if (ctl->oF >= 0) { iroots.push_back(ctl->rF); grads.push_back(grad_at(ctl->oF)); }
    if (ctl->has_route && ctl->rRoute.idx >= 0) {
        Tensor rseed = inner_grad_arena->alloc_shape({1}, DType::BF16);
        outer_ag->b->fill(rseed, ctl->route_seed);
        iroots.push_back(ctl->rRoute); grads.push_back(rseed);
    }
    static bool prof_node = (getenv("SXPL_NODE_PROF") != nullptr);
    static bool prof_node_done = false;
    static int prof_skip = getenv("SXPL_NODE_PROF_SKIP") ? atoi(getenv("SXPL_NODE_PROF_SKIP")) : 0;
    static int bridge_seen = 0;
    ++bridge_seen;
    if (prof_node && !prof_node_done && bridge_seen > prof_skip) {
        prof_node_done = true;
        ctl->iag->backward_profiled(iroots, grads);
    } else if (!skip_inner) {
        ctl->iag->backward_from_many(iroots, grads);
    }
    if (prof_on) { outer_ag->b->synchronize(); p1 = std::chrono::steady_clock::now(); }
    const int out_p[5] = {ctl->pH, ctl->pP, ctl->pZ, ctl->pEV, ctl->pF};
    for (int k = 0; k < 5; ++k) {
        if (out_p[k] >= 0 && k < (int)ctl->iag->nodes.size() && ctl->iag->nodes[k].has_grad) {
            outer_ag->acc(out_p[k], ctl->iag->nodes[k].grad);
        }
    }
    if (ctl->ig_peak_ptr) *ctl->ig_peak_ptr = std::max(*ctl->ig_peak_ptr, inner_grad_arena->peak_bytes());
    inner_grad_arena->reset();
    if (prof_on) {
        outer_ag->b->synchronize();
        p2 = std::chrono::steady_clock::now();
        printf("  [BRIDGE] inner_bwd=%.2f ms acc_to_outer=%.2f ms\n",
               std::chrono::duration<double, std::milli>(p1 - p0).count(),
               std::chrono::duration<double, std::milli>(p2 - p1).count());
    }
}

} // namespace

// N5 Event Encoder Carry State: optional persistent dwconv tail + FP32 causal scan state.
// N5: default ON (boundary CE 10.4216 -> 10.3844, boundary-interior gap +0.0086 -> -0.0354);
// SXPL_EVENT_CARRY=0 restores ORIG reset-per-chunk Event Encoder bitwise.
static bool event_carry_env_on() {
    static const bool v = []() { const char* e = std::getenv("SXPL_EVENT_CARRY"); return !(e && std::atoi(e) == 0); }();
    return v;
}
void SXPLModel::init_event_carry(int B) {
    release_event_carry();
    if (!event_carry_env_on() || !b || b->type() != DeviceType::HIP || B <= 0 || cfg.chunk_size > 64) return;
    ev_carry_B = B;
    ev_carry_D = cfg.d_state_scan;
    ev_carry_T = (4 - 1) * 1 * cfg.d_ev; // kw_ev=4, dil=1
    size_t mb = (size_t)ev_carry_B * ev_carry_D * 4;
    size_t tb = (size_t)ev_carry_B * ev_carry_T * 2;
    ev_m_init = b->malloc_raw(mb); ev_m_next = b->malloc_raw(mb);
    ev_d_m_init = b->malloc_raw(mb);
    ev_tail_init = b->malloc_raw(tb); ev_tail_next = b->malloc_raw(tb);
    reset_event_carry();
}
void SXPLModel::reset_event_carry() {
    if (!b) return;
    if (ev_m_init) b->memset_raw(ev_m_init, 0, (size_t)ev_carry_B * ev_carry_D * 4);
    if (ev_d_m_init) b->memset_raw(ev_d_m_init, 0, (size_t)ev_carry_B * ev_carry_D * 4);
    if (ev_tail_init) b->memset_raw(ev_tail_init, 0, (size_t)ev_carry_B * ev_carry_T * 2);
}
void SXPLModel::commit_event_carry() {
    if (!b || !ev_m_init) return;
    b->copy_d2d(ev_m_init, ev_m_next, (size_t)ev_carry_B * ev_carry_D * 4);
    b->copy_d2d(ev_tail_init, ev_tail_next, (size_t)ev_carry_B * ev_carry_T * 2);
}
void SXPLModel::release_event_carry() {
    if (b) {
        for (void** p : {&ev_m_init, &ev_m_next, &ev_d_m_init, &ev_tail_init, &ev_tail_next}) {
            if (*p) { b->free_raw(*p); *p = nullptr; }
        }
    }
    ev_carry_B = ev_carry_D = ev_carry_T = 0;
}

void SXPLModel::release() {
    release_event_carry();
    release_carm_memory();
    for (void** ptr : {&cand_s_dev_, &cand_x_dev_, &init_ids_dev_, &default_act_dev_, &fixed_act_dev_,
                       &pack_i32_dev_, &pack_f32_dev_, &causal_mask_dev_,
                       &dual_gate_dev_, &dual_gate_inv_dev_, &dual_opt_mask_dev_}) {
        if (*ptr) {
            if (b) b->free_raw(*ptr);
            *ptr = nullptr;
        }
    }
    pack_i32_cap_ = 0; pack_f32_cap_ = 0;
    causal_mask_B_ = 0; causal_mask_S_ = 0;
    dual_gate_B_ = 0; dual_gate_S_ = 0; dual_opt_V_ = 0; dual_opt_rows_ = 0;
    cand_built_N_ = -1; cached_ids_B_ = -1; cached_ids_N_ = -1; fixed_act_B_ = -1;
    if (outer_act_) outer_act_->release();
    if (outer_grad_) outer_grad_->release();
    if (inner_act_) inner_act_->release();
    if (inner_grad_) inner_grad_->release();
    if (snap_arena_) snap_arena_->release();
    if (bank_act_) bank_act_->release();
    if (bank_grad_) bank_grad_->release();
}

void SXPLModel::release_arenas() {
    if (outer_act_) outer_act_->release();
    if (outer_grad_) outer_grad_->release();
    if (inner_act_) inner_act_->release();
    if (inner_grad_) inner_grad_->release();
    if (bank_act_) bank_act_->release();
    if (bank_grad_) bank_grad_->release();
}

Tensor SXPLModel::causal_mask_tensor_impl(int B, int S) {
    if (B > causal_mask_B_ || S > causal_mask_S_) {
        if (causal_mask_dev_) { b->free_raw(causal_mask_dev_); causal_mask_dev_ = nullptr; }
        int nb = std::max(B, causal_mask_B_), ns = std::max(S, causal_mask_S_);
        causal_mask_dev_ = b->malloc_raw((size_t)nb * ns * ns * 2);
        std::vector<uint16_t> host((size_t)nb * ns * ns, 0);
        uint16_t neg = 0xC200; // BF16 exact -32.0 (0xFA00 was -1.66e35, misdocumented as -32768)
        for (int bi = 0; bi < nb; ++bi)
            for (int t = 0; t < ns; ++t)
                for (int j = t + 1; j < ns; ++j)
                    host[((size_t)bi * ns + t) * ns + j] = neg;
        b->copy_h2d(causal_mask_dev_, host.data(), host.size() * 2);
        causal_mask_B_ = nb; causal_mask_S_ = ns;
    }
    return Tensor(causal_mask_dev_, DType::BF16, {B, S, S}, false);
}

void SXPLModel::dual_gate_tensor_impl(int B, int S, const Tensor& ids_BS, int last_pos,
                                      Tensor& gate_out, Tensor& inv_out, Tensor& opt_mask_out) {
    int64_t S_ids = ids_BS.shape[1];
    if (B > dual_gate_B_ || S > dual_gate_S_) {
        for (void** p : {&dual_gate_dev_, &dual_gate_inv_dev_}) {
            if (*p) { b->free_raw(*p); *p = nullptr; }
        }
        int nb = std::max(B, dual_gate_B_), ns = std::max(S, dual_gate_S_);
        dual_gate_dev_ = b->malloc_raw((size_t)nb * ns * 2);
        dual_gate_inv_dev_ = b->malloc_raw((size_t)nb * ns * 2);
        dual_gate_B_ = nb; dual_gate_S_ = ns;
    }
    int64_t rows = (int64_t)B * S;
    if (cfg.vocab > dual_opt_V_ || rows > dual_opt_rows_) {
        if (dual_opt_mask_dev_) { b->free_raw(dual_opt_mask_dev_); dual_opt_mask_dev_ = nullptr; }
        int nv = cfg.vocab;
        dual_opt_mask_dev_ = b->malloc_raw((size_t)rows * nv * 2);
        std::vector<uint16_t> om((size_t)nv, 0xC200); // BF16 exact -32.0
        for (int id : {14, 48, 49, 50, 51}) om[(size_t)id] = 0;
        std::vector<uint16_t> full((size_t)rows * nv);
        for (int64_t r = 0; r < rows; ++r)
            std::memcpy(full.data() + (size_t)r * nv, om.data(), (size_t)nv * 2);
        b->copy_h2d(dual_opt_mask_dev_, full.data(), full.size() * 2);
        dual_opt_V_ = nv; dual_opt_rows_ = rows;
    }
    std::vector<int32_t> host((size_t)B * S_ids);
    b->copy_d2h(host.data(), ids_BS.ptr, host.size() * 4);
    std::vector<uint16_t> mval((size_t)B * S, 0), ival((size_t)B * S, 0x3F80);
    const uint16_t one = 0x3F80; // BF16 exact 1.0 (0x3C00 is FP16 1.0 = BF16 2^-7)
    for (int64_t bi = 0; bi < B; ++bi) {
        bool is_mcq = false;
        for (int64_t t = 0; t + 1 < S_ids; ++t) {
            int32_t id = host[(size_t)bi * S_ids + t], nxt = host[(size_t)bi * S_ids + t + 1];
            if (id >= 48 && id <= 51 && (nxt == 29 || nxt == 30)) { is_mcq = true; break; }
        }
        if (is_mcq) {
            for (int64_t t = 0; t < S; ++t) {
                mval[(size_t)bi * S + t] = one;
                ival[(size_t)(bi * S + t)] = 0;
            }
        }
    }
    b->copy_h2d(dual_gate_dev_, mval.data(), mval.size() * 2);
    b->copy_h2d(dual_gate_inv_dev_, ival.data(), ival.size() * 2);
    gate_out = Tensor(dual_gate_dev_, DType::BF16, {B, S}, false);
    inv_out = Tensor(dual_gate_inv_dev_, DType::BF16, {B, S}, false);
    opt_mask_out = Tensor(dual_opt_mask_dev_, DType::BF16, {rows, cfg.vocab}, false);
}

void SXPLModel::ensure_pack_bufs(size_t i32_elems, size_t f32_elems) {
    if (i32_elems > pack_i32_cap_) {
        if (pack_i32_dev_) { b->free_raw(pack_i32_dev_); pack_i32_dev_ = nullptr; }
        size_t nc = std::max<size_t>(i32_elems + i32_elems / 2, 4096);
        pack_i32_dev_ = b->malloc_raw(nc * sizeof(int32_t));
        pack_i32_cap_ = nc;
    }
    if (f32_elems > pack_f32_cap_) {
        if (pack_f32_dev_) { b->free_raw(pack_f32_dev_); pack_f32_dev_ = nullptr; }
        size_t nc = std::max<size_t>(f32_elems + f32_elems / 2, 4096);
        pack_f32_dev_ = b->malloc_raw(nc * sizeof(float));
        pack_f32_cap_ = nc;
    }
}

void SXPLModel::build_params() {
    const ModelConfig& c = cfg;
    const int64_t Ds = c.state_width, D_tok = c.token_width, C_ev = c.d_ev, D_scan = c.d_state_scan;
    const int G_anc = c.n_anchors, sx_w = c.sx_wide, D_slp = c.d_slp_hid, D_q = c.d_slp_q;

    add_mat_p(pool, "w_emb", c.vocab, (int)D_tok, 0, "embed");
    // R7-COND: low-rank untied LM-head residual adapter (rank 64, +1.6M params).
    // w_lm_adapt_b is zero-initialised, so forward is bitwise identical to the tied head
    // at init and old checkpoints load compatibly; classifier prototypes can then learn
    // answer-token contrast directions without corrupting input embeddings.
    add_mat_p(pool, "w_lm_adapt_a", 64, (int)D_tok, 0, "embed");
    add_mat_p(pool, "w_lm_adapt_b", c.vocab, 64, 0, "embed");

    add_mat_p(pool, "w_ev_in", C_ev, (int)D_tok, 2, "event_enc"); add_vec_p(pool, "b_ev_in", C_ev, "event_enc");
    add_small_p(pool, "kw_ev", {C_ev, 4}, "event_enc"); add_vec_p(pool, "bdw_ev", C_ev, "event_enc");
    add_mat_p(pool, "w_u_scan", D_scan, C_ev, 2, "event_enc"); add_vec_p(pool, "b_u_scan", D_scan, "event_enc");
    add_mat_p(pool, "w_lam_scan", D_scan, C_ev, 2, "event_enc"); add_vec_p(pool, "b_lam_scan", D_scan, "event_enc");
    add_mat_p(pool, "w_m_up", C_ev, D_scan, 2, "event_enc");
    add_mat_p(pool, "w_ev_fuse", C_ev, C_ev, 2, "event_enc"); add_vec_p(pool, "b_ev_fuse", C_ev, "event_enc");
    add_rat_params(pool, "rat_ev", c.rat_groups_ev, C_ev, "event_enc");
    add_mat_p(pool, "w_ev_tau", c.d_rel_emb, C_ev, 2, "event_enc"); add_vec_p(pool, "b_ev_tau", c.d_rel_emb, "event_enc");
    add_small_p(pool, "w_ev_str", {1, C_ev}, "event_enc"); add_vec_p(pool, "b_ev_str", 1, "event_enc");
    // v0.2 P1-1: AST relation head gets its own BLAPO group (gid=5) so its LR can be set independently of norm/bias (gid=4).
    add_small_p(pool, "w_rel_head", {7, C_ev}, "event_enc", 5); add_vec_p(pool, "b_rel_head", 7, "event_enc", 5);
    add_mat_p(pool, "w_ev_msg", Ds, C_ev + c.d_rel_emb, 2, "event_enc"); add_vec_p(pool, "b_ev_msg", Ds, "event_enc");

    add_mat_p(pool, "node_id_emb", c.n_max, Ds, 1, "manifold_base");
    add_small_p(pool, "base_pos", {c.n_max, 3}, "manifold_base");
    add_small_p(pool, "init_z", {c.n_max, c.fiber_dim}, "manifold_base");
    add_small_p(pool, "anchors_3d", {G_anc, 3}, "manifold_base");

    add_mat_p(pool, "w_age1", c.d_age_hid, Ds, 1, "age_ast"); add_vec_p(pool, "b_age1", c.d_age_hid, "age_ast");
    add_small_p(pool, "w_age2", {1, c.d_age_hid}, "age_ast"); add_vec_p(pool, "b_age2", 1, "age_ast");
    add_mat_p(pool, "w_es", c.d_rel_emb, Ds, 1, "age_ast"); add_vec_p(pool, "b_es", c.d_rel_emb, "age_ast");
    add_mat_p(pool, "w_xq", c.d_xq, Ds, 1, "age_ast"); add_vec_p(pool, "b_xq", c.d_xq, "age_ast");
    add_small_p(pool, "w_ef1", {c.d_edge_hid, c.d_edge_in}, "age_ast"); add_vec_p(pool, "b_ef1", c.d_edge_hid, "age_ast");
    // v0.3 G1 curvature-aware AST: zero-init row so warm start == baseline forward.
    add_small_p(pool, "w_curv", {c.d_edge_hid, 1}, "age_ast");
    add_small_p(pool, "w_ef_rel", {7, c.d_edge_hid}, "age_ast"); add_vec_p(pool, "b_ef_rel", 7, "age_ast");
    add_small_p(pool, "w_ef_w", {1, c.d_edge_hid}, "age_ast"); add_vec_p(pool, "b_ef_w", 1, "age_ast");
    add_small_p(pool, "d_rel", {7, Ds}, "age_ast");
    add_small_p(pool, "w_nq", {64, Ds}, "age_ast");
    add_small_p(pool, "w_ek", {64, Ds}, "age_ast");

    add_mat_p(pool, "w_fc1", 512, Ds, 1, "fcpe"); add_vec_p(pool, "b_fc1", 512, "fcpe");
    add_rat_params(pool, "rat_fc1", c.rat_groups_f1, 512, "fcpe");
    add_mat_p(pool, "w_fc2", 256, 512, 1, "fcpe"); add_vec_p(pool, "b_fc2", 256, "fcpe");
    add_rat_params(pool, "rat_fc2", c.rat_groups_f2, 256, "fcpe");
    add_small_p(pool, "w_pos_delta", {3, 256}, "fcpe"); add_vec_p(pool, "b_pos_delta", 3, "fcpe");

    add_mat_p(pool, "w_oa", Ds, Ds, 1, "oasp"); add_vec_p(pool, "b_oa", Ds, "oasp");
    add_rat_params(pool, "rat_oa", c.rat_groups_oa, Ds, "oasp");

    add_mat_p(pool, "w_sx_h", Ds, Ds, 1, "sxpl");
    add_mat_p(pool, "w_sx_a", Ds, 3 * Ds, 1, "sxpl");
    add_mat_p(pool, "w_sx_o", Ds, Ds, 1, "sxpl");
    add_rat_params(pool, "rat_sx", c.rat_groups_u, Ds, "sxpl");
    add_mat_p(pool, "w_sx_up", sx_w, Ds, 1, "sxpl"); add_vec_p(pool, "b_sx_up", sx_w, "sxpl");
    add_rat_params(pool, "rat_sxA", c.rat_groups_sxA, sx_w, "sxpl");
    add_mat_p(pool, "w_sx_mid", sx_w, sx_w, 1, "sxpl"); add_vec_p(pool, "b_sx_mid", sx_w, "sxpl");
    add_rat_params(pool, "rat_sxB", c.rat_groups_sxB, sx_w, "sxpl");
    add_mat_p(pool, "w_sx_dn", Ds, sx_w, 1, "sxpl"); add_vec_p(pool, "b_sx_dn", Ds, "sxpl");
    add_mat_p(pool, "w_tr1", 32, Ds, 1, "sxpl"); add_vec_p(pool, "b_tr1", 32, "sxpl");
    add_small_p(pool, "w_tr2", {1, 32}, "sxpl"); add_vec_p(pool, "b_tr2", 1, "sxpl");
    add_small_p(pool, "w_fib", {c.fiber_dim, Ds}, "sxpl"); add_vec_p(pool, "b_fib", c.fiber_dim, "sxpl");
    // v0.3 G2 Delta-Rule gate: h_new = h_old + beta ⊙ (h_k − h_old), beta = sigmoid(h_k W_delta + b_delta).
    // Warm-start: W_delta = 0, b_delta = +6 → beta ≈ 0.9975 → h_new ≈ h_k (identical to v0.2 behavior at init).
    add_mat_p(pool, "w_delta", Ds, Ds, 1, "sxpl"); add_vec_p(pool, "b_delta", Ds, "sxpl");
    // v0.4 G3 Fast/Slow dual-bank state (H = S + F): split gate γ=tanh(v_split), slow/fast decay λ=1−sigmoid(a_*).
    // Warm start: v_split=0 → fast share β_f=βγ=0 (F stays 0); a_decay_slow=-12 → λ_s≈0.999994; a_decay_fast=-2.5 → λ_f≈0.924.
    add_vec_p(pool, "v_split", Ds, "sxpl");
    add_vec_p(pool, "a_decay_slow", Ds, "sxpl");
    add_vec_p(pool, "a_decay_fast", Ds, "sxpl");

    add_mat_p(pool, "w_slp_q", D_q, C_ev, 3, "slp"); add_vec_p(pool, "b_slp_q", D_q, "slp");
    add_mat_p(pool, "w_slp_k", D_q, Ds, 3, "slp"); add_vec_p(pool, "b_slp_k", D_q, "slp");
    add_vec_p(pool, "w_q_norm", D_q, "slp");
    add_mat_p(pool, "w_slp_in", D_slp, C_ev + Ds, 3, "slp"); add_vec_p(pool, "b_slp_in", D_slp, "slp");
    add_rat_params(pool, "rat_slp", c.rat_groups_slp, D_slp, "slp");
    add_vec_p(pool, "w_slp_norm", D_slp, "slp");
    add_mat_p(pool, "w_slp_out", D_tok, D_slp, 3, "slp"); add_vec_p(pool, "b_slp_out", D_tok, "slp");
    add_vec_p(pool, "w_lm_norm", D_tok, "slp");
    // CARM-X C3/C4: causal addressable relational memory (492,896 new params, within 450K-950K budget).
    // Dedicated read-query / write-key / low-rank value projections + 4-head relational bias + answer-path gate.
    // Zero-init gate/w_bias preserves legacy checkpoint behaviour bitwise until trained.
    add_mat_p(pool, "w_carm_q", D_q, Ds, 3, "carm"); add_vec_p(pool, "b_carm_q", D_q, "carm");
    add_mat_p(pool, "w_carm_k", D_q, Ds, 3, "carm"); add_vec_p(pool, "b_carm_k", D_q, "carm");
    add_small_p(pool, "w_carm_v_a", {64, Ds}, "carm"); add_mat_p(pool, "w_carm_v_b", Ds, 64, 3, "carm");
    add_small_p(pool, "w_carm_head", {4, D_q}, "carm");
    add_vec_p(pool, "w_carm_gate", Ds, "carm");
    // CARM-X extended: multi-layer read fusion, semantic 4-channel relation bias,
    // surprise-gated retention, and memory value I_t. Zero-init gates keep legacy bitwise.
    add_vec_p(pool, "w_carm_slot_bias", 64, "carm"); // b_theta(Q,r_i)
    add_small_p(pool, "w_carm_surp", {1, Ds}, "carm"); // surprise gate readout
    add_vec_p(pool, "b_carm_surp", 1, "carm"); // init -4 -> alpha~0.018
    add_mat_p(pool, "w_carm_fuse", Ds, Ds, 3, "carm"); // multi-layer read fusion G^{(l)}
    add_vec_p(pool, "w_carm_fuse_gate", Ds, "carm"); // zero-init => legacy bitwise
    // SXPL-UGD: Unified Geometric Dynamics native fields (shared rational basis,
    // independent erase/write, Chunk-level scalar potential + Jacobi metric, 3 time scales).
    // All parameters belong to SXPL's own pool; no external module. Zero-init gates keep
    // legacy checkpoints bitwise until trained.
    add_rat_params(pool, "rat_ugd", 8, Ds, "ugd");
    add_small_p(pool, "w_ugd_basis_a", {64, Ds}, "ugd");
    add_mat_p(pool, "w_ugd_basis_b", Ds, 64, 3, "ugd");
    add_small_p(pool, "w_ugd_eps_a", {32, Ds}, "ugd"); add_mat_p(pool, "w_ugd_eps_b", Ds, 32, 3, "ugd");
    add_small_p(pool, "w_ugd_omg_a", {32, Ds}, "ugd"); add_mat_p(pool, "w_ugd_omg_b", Ds, 32, 3, "ugd");
    add_small_p(pool, "w_ugd_delta_a", {32, Ds}, "ugd"); add_mat_p(pool, "w_ugd_delta_b", Ds, 32, 3, "ugd");
    add_vec_p(pool, "b_ugd_eps", Ds, "ugd"); add_vec_p(pool, "b_ugd_omg", Ds, "ugd");
    add_vec_p(pool, "w_ugd_phi", Ds, "ugd"); // scalar potential readout (primary)
    add_vec_p(pool, "w_ugd_phi_geom", Ds, "ugd"); // geometric consistency potential
    add_vec_p(pool, "w_ugd_phi_bind", Ds, "ugd"); // entity-attribute binding potential
    add_vec_p(pool, "w_ugd_phi_rel", Ds, "ugd"); // relation structure consistency potential
    add_vec_p(pool, "w_ugd_phi_compat", Ds, "ugd"); // query-condition compatibility potential
    add_vec_p(pool, "w_ugd_metric", Ds, "ugd"); // diagonal Jacobi metric D (init 1)
    add_small_p(pool, "w_ugd_lowrank", {8, Ds}, "ugd"); // low-rank U for G=D+UU^T
    add_small_p(pool, "ugd_tau", {3}, "ugd"); // L0/L1/L2 retention scales
    add_vec_p(pool, "w_ugd_versor", 4, "ugd"); // U6 Versor quaternion (init [1,0,0,0] = identity)
    // Fact-Option direct alignment path: projects the retrieved fact residual r_t into the
    // LM head query space so fact-conditioned direction can align with option embeddings.
    // Zero-init gate keeps legacy checkpoints bitwise until trained.
    add_mat_p(pool, "w_align_r", (int)c.token_width, (int)c.state_width, 4, "align");
    add_mat_p(pool, "w_align_q", (int)c.token_width, (int)c.token_width, 4, "align");
    add_vec_p(pool, "w_align_gate", (int)c.token_width, "align");
    // SXPL-DFR (Direct Fact-to-Response): explicit fact-option compatibility operator.
    // q_feat = silu(linear(v_t, w_dfr_q)), r_feat = silu(linear(R, w_dfr_r)),
    // o_feat = linear(w_emb[A/B/C/D], w_dfr_o), F_theta = rational(q*r*o),
    // s_i = s_base(o_i) + w_dfr_lambda * F_theta(q,R,o_i).
    // w_dfr_lambda zero-init => exact legacy logits until trained.
    const int D_dfr = D_q;
    add_mat_p(pool, "w_dfr_q", D_dfr, C_ev, 4, "dfr");
    add_mat_p(pool, "w_dfr_r", D_dfr, Ds, 4, "dfr");
    add_mat_p(pool, "w_dfr_o", D_dfr, D_tok, 4, "dfr");
    add_rat_params(pool, "rat_dfr", 4, D_dfr, "dfr");
    add_vec_p(pool, "w_dfr_lambda", 4, "dfr"); // zero-init per-option gate => legacy bitwise
    add_vec_p(pool, "w_dfr_ctx_lambda", 1, "dfr"); // zero-init context-fact gate => legacy bitwise
    add_vec_p(pool, "w_dfr_ers_gate", 4, "dfr"); // zero-init Entity/Relation/Source provenance gate

    P_.clear();
    for (auto* p : pool.params()) P_[p->name] = p;
    cur_N = c.n_base;
}

void SXPLModel::init(Backend* backend, const ModelConfig& c, uint64_t seed, bool init_w) {
    b = backend;
    cfg = c;
    cfg.validate_hard_spec();
    bool is_cpu = (b->type() == DeviceType::CPU);
    pool.init(is_cpu, b->hip_device_id());
    build_params();
    outer_act_ = std::make_unique<Arena>();
    outer_grad_ = std::make_unique<Arena>();
    inner_act_ = std::make_unique<Arena>();
    inner_grad_ = std::make_unique<Arena>();
    configure_arenas(512ULL << 20, 128ULL << 20, 2ULL << 30, 256ULL << 20);
    init_event_carry(1); // N5: default ON; callers with B>1 re-init to exact batch size
    if (init_w) init_weights(seed);
}

void SXPLModel::configure_arenas(size_t outer_act_bytes, size_t outer_grad_bytes,
                                size_t inner_act_bytes, size_t inner_grad_bytes) {
    bool is_cpu = (b->type() == DeviceType::CPU);
    int dev = b->hip_device_id();
    outer_act_->init(outer_act_bytes, is_cpu, dev, b);
    outer_grad_->init(outer_grad_bytes, is_cpu, dev, b);
    inner_act_->init(inner_act_bytes, is_cpu, dev, b);
    inner_grad_->init(inner_grad_bytes, is_cpu, dev, b);
    // v0.5 B4 bank-only tape arenas: small fixed budget (only G3 bank states/grads, not full chunk activations).
    if (!bank_act_) bank_act_ = std::make_unique<Arena>();
    if (!bank_grad_) bank_grad_ = std::make_unique<Arena>();
    bank_act_->init(896ULL << 20, is_cpu, dev, b);
    bank_grad_->init(800ULL << 20, is_cpu, dev, b);
    if (std::getenv("SXPL_ARENA_DBG"))
        printf("[arena] oa=%zu og=%zu ia=%zu ig=%zu ba=%zu bg=%zu\n",
               outer_act_->capacity(), outer_grad_->capacity(), inner_act_->capacity(),
               inner_grad_->capacity(), bank_act_->capacity(), bank_grad_->capacity());
}

void SXPLModel::init_weights(uint64_t seed) {
    uint64_t s = seed;
    for (auto* p : pool.params()) {
        ++s;
        std::vector<float> vals((size_t)p->numel, 0.0f);
        bool is_2d_big = (p->shape.size() == 2 && p->shape[0] >= 32 && p->shape[1] >= 32);
        if (p->name == "w_emb") {
            vals = randn_vec(p->numel, s, 0.02f);
        } else if (p->name == "w_lm_adapt_b" || p->name == "w_carm_gate" || p->name == "w_carm_head" || p->name == "w_dfr_lambda" || p->name == "w_dfr_ctx_lambda" || p->name == "w_dfr_ers_gate") {
            vals.assign((size_t)p->numel, 0.0f); // zero-init residual => bitwise legacy at init
        } else if (p->name == "w_lm_adapt_a") {
            vals = randn_vec(p->numel, s, 0.02f);
        } else if (p->name == "base_pos") {
            fib_sphere(vals, cfg.n_max, cfg.n_max);
        } else if (p->name == "anchors_3d") {
            fib_sphere(vals, cfg.n_anchors, cfg.n_anchors);
        } else if (p->name == "init_z") {
            vals = randn_vec(p->numel, s, 0.05f);
        } else if (p->name == "kw_ev") {
            for (int64_t cc = 0; cc < p->shape[0]; ++cc) {
                auto v = randn_vec(p->shape[1], s + (uint64_t)cc, 0.08f);
                v[0] += 1.0f;
                for (int j = 0; j < p->shape[1]; ++j) vals[cc * p->shape[1] + j] = v[j];
            }
        } else if (p->name == "w_delta") {
            std::fill(vals.begin(), vals.end(), 0.0f); // delta gate: beta = sigmoid(b_delta) at warm start
        } else if (p->name == "w_curv") {
            std::fill(vals.begin(), vals.end(), 0.0f); // G1 curvature gate: 0 at warm start
        } else if (is_2d_big) {
            float sc = std::sqrt(1.0f / (float)p->shape[1]);
            if (p->name == "w_sx_h" || p->name == "w_sx_o") sc *= 0.7f;
            if (p->name == "w_sx_a") sc *= 0.5f;
            if (p->name == "w_sx_mid") sc *= 0.5f;
            vals = randn_vec(p->numel, s, sc);
        } else if (p->shape.size() == 2) {
            if (p->shape[1] == 5) {
                std::mt19937_64 rrng(900000u + s);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (int g = 0; g < (int)p->shape[0]; ++g) {
                    for (int k = 0; k < 5; ++k) {
                        size_t idx = (size_t)g * 5 + k;
                        if (p->name.back() == 'a') vals[idx] = (k == 1) ? (1.0f + 0.08f * nd(rrng)) : (0.02f * nd(rrng));
                        else vals[idx] = 0.02f * nd(rrng);
                    }
                }
            } else {
                vals = randn_vec(p->numel, s, std::sqrt(1.0f / (float)p->shape[1]));
            }
        } else {
            if (p->name.substr(0, 4) == "rat_") {
                std::fill(vals.begin(), vals.end(), (p->name.back() == 'g') ? 0.73f : 0.0f); // gamma/den ~ 0.73/0.743 ~ 0.98 unit gain
            } else if (p->name.find("norm") != std::string::npos || p->name == "w_q_norm") {
                std::fill(vals.begin(), vals.end(), 1.0f);
            } else if (p->name == "b_lam_scan") {
                std::fill(vals.begin(), vals.end(), -0.5f);
            } else if (p->name == "b_ev_str") {
                std::fill(vals.begin(), vals.end(), 1.0f);
            } else if (p->name == "b_tr2") {
                std::fill(vals.begin(), vals.end(), -1.0f);
            } else if (p->name == "b_delta") {
                std::fill(vals.begin(), vals.end(), 6.0f); // sigmoid(6)=0.9975 -> warm-start h_new≈h_k
            } else if (p->name == "v_split") {
                std::fill(vals.begin(), vals.end(), 0.0f); // G3: γ=tanh(0)=0 -> β_f=0 -> F≡0, warm start == G2
            } else if (p->name == "a_decay_slow") {
                // v0.5: init is configurable for the Round-5 gate (SXPL_A_DECAY_SLOW_INIT=-6);
                // default stays -12 for backwards compatibility with the Round-4 warm start.
                float a_slow_init = -12.0f;
                if (const char* e = std::getenv("SXPL_A_DECAY_SLOW_INIT")) a_slow_init = (float)std::atof(e);
                std::fill(vals.begin(), vals.end(), a_slow_init);
        } else if (p->name == "a_decay_fast") {
            std::fill(vals.begin(), vals.end(), -2.5f); // λ_f = 1−σ(−2.5) ≈ 0.9241 (fast bank ~9-chunk half-life)
        } else if (p->name == "b_carm_surp") {
            std::fill(vals.begin(), vals.end(), -4.0f); // surprise gate alpha ~0.018 warm start
        } else if (p->name == "w_ugd_versor") {
            vals[0] = 1.0f; vals[1] = vals[2] = vals[3] = 0.0f; // identity quaternion
        } else if (p->name == "w_ugd_metric") {
            std::fill(vals.begin(), vals.end(), 1.0f); // Jacobi diagonal D = I at init
        } else if (p->name == "ugd_tau") {
            vals[0] = -2.0f; vals[1] = -4.0f; vals[2] = -6.0f; // L0/L1/L2 retention logits
        } else {
                std::fill(vals.begin(), vals.end(), 0.0f);
            }
        }
        upload_param_f32(b, p, vals);
    }
    pool.refresh_bf16_shadows(b);
    b->synchronize();
}

void SXPLModel::ensure_cand_pools(int N) {
    if (cand_built_N_ == N && cand_s_dev_ && cand_x_dev_) return;
    if (cand_s_dev_) { b->free_raw(cand_s_dev_); cand_s_dev_ = nullptr; }
    if (cand_x_dev_) { b->free_raw(cand_x_dev_); cand_x_dev_ = nullptr; }
    std::vector<int32_t> cs((size_t)N * 64), cx((size_t)N * 48);
    for (int i = 0; i < N; ++i) {
        std::vector<int32_t> pool_ids;
        pool_ids.reserve(N - 1);
        for (int j = 0; j < N; ++j) if (j != i) pool_ids.push_back(j);
        std::mt19937 r(7000u + (uint32_t)i);
        std::shuffle(pool_ids.begin(), pool_ids.end(), r);
        for (int cc = 0; cc < 64; ++cc) cs[(size_t)i * 64 + cc] = pool_ids[(size_t)cc];
        int rem = std::max(1, (int)pool_ids.size() - 64);
        for (int cc = 0; cc < 48; ++cc) cx[(size_t)i * 48 + cc] = pool_ids[(size_t)(64 + (cc % rem))];
    }
    cand_s_dev_ = b->malloc_raw((size_t)N * 64 * 4);
    cand_x_dev_ = b->malloc_raw((size_t)N * 48 * 4);
    b->copy_h2d(cand_s_dev_, cs.data(), cs.size() * 4);
    b->copy_h2d(cand_x_dev_, cx.data(), cx.size() * 4);
    cand_built_N_ = N;
}

void SXPLModel::ensure_fixed_act(int B) {
    int A = cfg.active_nodes;
    if (fixed_act_dev_ && fixed_act_B_ == B) return;
    if (fixed_act_dev_) b->free_raw(fixed_act_dev_);
    std::vector<int32_t> act((size_t)B * A);
    for (int bb = 0; bb < B; ++bb)
        for (int a = 0; a < A; ++a) act[(size_t)bb * A + a] = a;
    fixed_act_dev_ = b->malloc_raw(act.size() * 4);
    b->copy_h2d(fixed_act_dev_, act.data(), act.size() * 4);
    fixed_act_B_ = B;
}

static bool carm_mem_enabled() {
    static const bool v = []() { const char* e = std::getenv("SXPL_CARM_MEM"); return !(e && std::atoi(e) == 0); }();
    return v;
}
void SXPLModel::ensure_static_dev(int B) {
    int N = cur_N, A = cfg.active_nodes;
    if (cached_ids_B_ == B && cached_ids_N_ == N && init_ids_dev_ && default_act_dev_) return;
    if (init_ids_dev_) { b->free_raw(init_ids_dev_); init_ids_dev_ = nullptr; }
    if (default_act_dev_) { b->free_raw(default_act_dev_); default_act_dev_ = nullptr; }
    std::vector<int32_t> ids((size_t)B * N), act((size_t)B * A);
    for (int bb = 0; bb < B; ++bb) {
        for (int i = 0; i < N; ++i) ids[(size_t)bb * N + i] = i;
        for (int a = 0; a < A; ++a) act[(size_t)bb * A + a] = a;
    }
    init_ids_dev_ = b->malloc_raw(ids.size() * 4);
    default_act_dev_ = b->malloc_raw(act.size() * 4);
    b->copy_h2d(init_ids_dev_, ids.data(), ids.size() * 4);
    b->copy_h2d(default_act_dev_, act.data(), act.size() * 4);
    cached_ids_B_ = B; cached_ids_N_ = N;
    if (carm_mem_enabled()) init_carm_memory(B);
}

void SXPLModel::init_carm_memory(int B) {
    // Ensure pending async copy_d2d from the previous step into carm_K/carm_V has
    // completed before freeing and reusing that device allocation.
    if (b) b->synchronize();
    release_carm_memory();
    if (!carm_mem_enabled() || !b || B <= 0) return;
    carm_B = B; carm_M = 64;
    carm_hot_slots = 16;
    size_t kb = (size_t)B * carm_M * cfg.d_slp_q * 2;
    size_t vb = (size_t)B * carm_M * cfg.state_width * 2;
    size_t sb = (size_t)B * carm_M * 2;
    carm_K = b->malloc_raw(kb);
    carm_V = b->malloc_raw(vb);
    carm_E = b->malloc_raw(kb);
    carm_Src = b->malloc_raw(sb);
    carm_K_cold.assign((size_t)B * carm_M * cfg.d_slp_q, 0.0f);
    carm_V_cold.assign((size_t)B * carm_M * cfg.state_width, 0.0f);
    carm_E_cold.assign((size_t)B * carm_M * cfg.d_slp_q, 0.0f);
    carm_Src_cold.assign((size_t)B * carm_M, 0.0f);
    carm_source_chunk = 0;
    reset_carm_memory();
}
void SXPLModel::reset_carm_memory() {
    if (!b) return;
    if (!carm_K && carm_mem_enabled()) init_carm_memory(1); // lazy init for inference/generator paths
    if (carm_K) { b->memset_raw(carm_K, 0, (size_t)carm_B * carm_M * cfg.d_slp_q * 2); b->memset_raw(carm_E, 0, (size_t)carm_B * carm_M * cfg.d_slp_q * 2); }
    if (carm_V) b->memset_raw(carm_V, 0, (size_t)carm_B * carm_M * cfg.state_width * 2);
    if (carm_Src) b->memset_raw(carm_Src, 0, (size_t)carm_B * carm_M * 2);
    std::fill(carm_K_cold.begin(), carm_K_cold.end(), 0.0f);
    std::fill(carm_V_cold.begin(), carm_V_cold.end(), 0.0f);
    std::fill(carm_E_cold.begin(), carm_E_cold.end(), 0.0f);
    std::fill(carm_Src_cold.begin(), carm_Src_cold.end(), 0.0f);
    carm_source_chunk = 0;
}
void SXPLModel::carm_tier_archive() {
    // Tier-2 (host) mirror of slots beyond the GPU hot tier; no impact on hot-tier forward.
    if (!b || !carm_K || !carm_V || !carm_E || !carm_Src) return;
    b->synchronize();
    int Dq = cfg.d_slp_q, Ds = cfg.state_width;
    int slot0 = std::max(0, carm_hot_slots - 2);
    int nslots = carm_M - slot0;
    size_t nk = (size_t)carm_B * nslots * Dq, nv = (size_t)carm_B * nslots * Ds;
    std::vector<uint16_t> hk(nk), hv(nv), he(nk), hs((size_t)carm_B * nslots);
    b->copy_d2h(hk.data(), (const char*)carm_K + (size_t)carm_B * slot0 * Dq * 2, nk * 2);
    b->copy_d2h(hv.data(), (const char*)carm_V + (size_t)carm_B * slot0 * Ds * 2, nv * 2);
    b->copy_d2h(he.data(), (const char*)carm_E + (size_t)carm_B * slot0 * Dq * 2, nk * 2);
    b->copy_d2h(hs.data(), (const char*)carm_Src + (size_t)carm_B * slot0 * 2, hs.size() * 2);
    for (size_t i = 0; i < nk; ++i) {
        carm_K_cold[(size_t)carm_B * slot0 * Dq + i] = ugd_bf2f(hk[i]);
        carm_E_cold[(size_t)carm_B * slot0 * Dq + i] = ugd_bf2f(he[i]);
    }
    for (size_t i = 0; i < nv; ++i) carm_V_cold[(size_t)carm_B * slot0 * Ds + i] = ugd_bf2f(hv[i]);
    for (size_t i = 0; i < hs.size(); ++i) carm_Src_cold[(size_t)carm_B * slot0 + i] = ugd_bf2f(hs[i]);
}
void SXPLModel::carm_tier_promote(int slot) {
    // Bring one archived tier-2 slot back into the GPU hot tier.
    if (!b || !carm_K || slot < 0 || slot >= carm_M) return;
    int Dq = cfg.d_slp_q, Ds = cfg.state_width;
    size_t nk = (size_t)carm_B * Dq, nv = (size_t)carm_B * Ds, ns = (size_t)carm_B;
    size_t base = (size_t)carm_B * slot;
    std::vector<uint16_t> hk(nk), hv(nv), he(nk), hs(ns);
    for (size_t i = 0; i < nk; ++i) {
        hk[i] = ugd_f2bf(carm_K_cold[base * Dq + i]);
        he[i] = ugd_f2bf(carm_E_cold[base * Dq + i]);
    }
    for (size_t i = 0; i < nv; ++i) hv[i] = ugd_f2bf(carm_V_cold[base * Ds + i]);
    for (size_t i = 0; i < ns; ++i) hs[i] = ugd_f2bf(carm_Src_cold[base + i]);
    b->copy_h2d((char*)carm_K + (size_t)slot * nk * 2, hk.data(), nk * 2);
    b->copy_h2d((char*)carm_V + (size_t)slot * nv * 2, hv.data(), nv * 2);
    b->copy_h2d((char*)carm_E + (size_t)slot * nk * 2, he.data(), nk * 2);
    b->copy_h2d((char*)carm_Src + (size_t)slot * ns * 2, hs.data(), ns * 2);
}
void SXPLModel::release_carm_memory() {
    if (b) {
        if (carm_K) { b->free_raw(carm_K); carm_K = nullptr; }
        if (carm_V) { b->free_raw(carm_V); carm_V = nullptr; }
        if (carm_E) { b->free_raw(carm_E); carm_E = nullptr; }
        if (carm_Src) { b->free_raw(carm_Src); carm_Src = nullptr; }
    }
    carm_K_cold.clear(); carm_V_cold.clear(); carm_E_cold.clear(); carm_Src_cold.clear();
    carm_B = 0;
}

static void compute_gate_pos_stats(Backend* b, Tensor pos_t, Tensor act_t, int B, int N, int A, int G_anc,
                                   Tensor hard_anchor_t, Tensor H_t,
                                   double& unit_err_out, double& cross_std_out,
                                   double& grp_mean_out, int& grp_max_out) {
    auto pos_h = b->to_host_vec<float>(pos_t.view({(int64_t)B * N, 3}));
    auto act_h = b->to_host_vec<int32_t>(act_t);
    double uerr = 0; int64_t uc = 0;
    for (int bb = 0; bb < B; ++bb) {
        for (int a = 0; a < A; ++a) {
            int nid = act_h[(size_t)bb * A + a];
            if (nid < 0 || nid >= N) continue;
            size_t base = ((size_t)bb * N + nid) * 3;
            double nrm = std::sqrt(pos_h[base] * pos_h[base] + pos_h[base+1] * pos_h[base+1] + pos_h[base+2] * pos_h[base+2]);
            uerr += std::abs(nrm - 1.0); ++uc;
        }
    }
    unit_err_out = uc > 0 ? uerr / uc : 0.0;

    auto H_h = b->to_host_vec<float>(H_t.view({(int64_t)B * N, (int64_t)H_t.shape[2]}));
    int Ds = (int)H_t.shape[2];
    std::vector<double> node_mean(B * N, 0.0);
    for (int i = 0; i < B * N; ++i) {
        double s = 0; for (int d = 0; d < Ds; ++d) s += H_h[(size_t)i * Ds + d];
        node_mean[i] = s / Ds;
    }
    double m = 0; for (double v : node_mean) m += v; m /= node_mean.size();
    double var = 0; for (double v : node_mean) var += (v - m) * (v - m);
    cross_std_out = std::sqrt(var / node_mean.size());

    auto ha_h = b->to_host_vec<int32_t>(hard_anchor_t.view({B * A}));
    std::vector<int> cnt(G_anc, 0);
    for (int x : ha_h) if (x >= 0 && x < G_anc) cnt[x]++;
    int mx = 0; double sum = 0;
    for (int g = 0; g < G_anc; ++g) { mx = std::max(mx, cnt[g]); sum += cnt[g]; }
    grp_mean_out = sum / G_anc;
    grp_max_out = mx;
}

StepOutput SXPLModel::train_step(const StepInputs& in, const LossWeights& lw, int seg_chunks,
                                 bool read_losses, bool compute_gate_metrics) {
    using Clock = std::chrono::steady_clock;
    auto wall0 = Clock::now();
    StepOutput out{};
    out.cur_N = cur_N;
    const ModelConfig& c = cfg;
    int B = in.B, N = cur_N, A = c.active_nodes, S = c.chunk_size, V = c.vocab, Ds = c.state_width;
    int n_chunks_total = in.n_chunks;
    if (event_carry_env_on() && (!event_carry_enabled() || ev_carry_B != B)) init_event_carry(B);
    static const bool launch_count = (std::getenv("SXPL_LAUNCH_COUNT") != nullptr);
    if (launch_count) { sxpl_klaunch_reset(); sxpl_gemm_reset(); }
    seg_chunks = std::max(1, std::min(seg_chunks, n_chunks_total));
    out.n_chunks_run = n_chunks_total;
    last_bmm_log.clear();
    last_oasp_enabled = oasp_enabled_cfg;
    last_oasp_rows_shared = (int64_t)B * c.n_anchors;
    last_oasp_rows_baseline = (int64_t)B * A;

    ensure_static_dev(B);
    ensure_cand_pools(N);
    reset_carm_memory();

    Tensor cand_s_t(cand_s_dev_, DType::I32, {N, 64}, false);
    Tensor cand_x_t(cand_x_dev_, DType::I32, {N, 48}, false);
    Tensor init_ids_t(init_ids_dev_, DType::I32, {B * N}, false);
    Tensor def_act_t(default_act_dev_, DType::I32, {B, A}, false);

    // Refresh counts for CE mean normalization: ONE packed D2D gather + ONE D2H copy (was 3*n_chunks sync D2H).
    // Exact per-batch normalization: also refresh on every step where AST or RECOVER supervision is active
    // (with mixed task subsets n_ast varies per batch; stale cached counts would mis-scale the loss).
    if (read_losses || cached_n_lm_ == 0 || (lw.ast > 0.0f && cached_n_ast_ == 0) || lw.ast > 0.0f || lw.recover > 0.0f) {
        size_t n_chunk_elems = (size_t)n_chunks_total * B * S;
        ensure_pack_bufs(3 * n_chunk_elems, 0);
        char* pbase = (char*)pack_i32_dev_;
        for (int cc = 0; cc < n_chunks_total; ++cc) {
            Tensor t_lm = slice_chunk_flat(in.targets_lm_i32, cc, B, S);
            Tensor t_ast = slice_chunk_flat(in.targets_ast_i32, cc, B, S);
            Tensor t_rec = slice_chunk_flat(in.targets_rec_i32, cc, B, S);
            size_t o = (size_t)cc * B * S;
            b->copy_d2d(pbase + o * 4, t_lm.ptr, (size_t)B * S * 4);
            b->copy_d2d(pbase + (n_chunk_elems + o) * 4, t_ast.ptr, (size_t)B * S * 4);
            b->copy_d2d(pbase + (2 * n_chunk_elems + o) * 4, t_rec.ptr, (size_t)B * S * 4);
        }
        std::vector<int32_t> all_h(3 * n_chunk_elems);
        b->copy_d2h(all_h.data(), pack_i32_dev_, all_h.size() * 4);
        int64_t n_lm = 0, n_ast = 0, n_rec = 0;
        for (size_t i = 0; i < n_chunk_elems; ++i) {
            int32_t xl = all_h[i], xa = all_h[n_chunk_elems + i], xr = all_h[2 * n_chunk_elems + i];
            if (xl >= 0 && xl < V) ++n_lm;
            if (xa >= 0 && xa < 7) ++n_ast;
            if (xr >= 0 && xr < V) ++n_rec;
        }
        cached_n_lm_ = n_lm; cached_n_ast_ = n_ast; cached_n_rec_ = n_rec;
    }
    double n_lm = std::max<int64_t>(1, cached_n_lm_), n_ast = std::max<int64_t>(1, cached_n_ast_), n_rec = std::max<int64_t>(1, cached_n_rec_);

    double tot_lm_sum = 0, tot_ast_sum = 0, tot_cons_sum = 0, tot_rec_sum = 0, tot_stab_sum = 0, tot_route_sum = 0, tot_cfd_sum = 0;
    double min_den_all = 1e9, unit_err = 0, cross_std = 0, grp_mean = 0;
    int grp_max = 0;
    int64_t tot_top1_ok = 0, tot_top1_cnt = 0;
    double fwd_ms_sum = 0, bwd_ms_sum = 0;
    int n_segs = (n_chunks_total + seg_chunks - 1) / seg_chunks;

    // Raw carry buffers for T-BPTT segments (null when single segment = full exact BPTT)
    void *carry_H = nullptr, *carry_P = nullptr, *carry_Z = nullptr, *carry_F = nullptr, *carry_act = nullptr;
    if (n_segs > 1) {
        carry_H = b->malloc_raw((size_t)B * N * Ds * 2);
        carry_P = b->malloc_raw((size_t)B * N * 3 * 2);
        carry_Z = b->malloc_raw((size_t)B * N * 4 * 2);
        carry_F = b->malloc_raw((size_t)B * N * Ds * 2);
        b->memset_raw(carry_F, 0, (size_t)B * N * Ds * 2);
        carry_act = b->malloc_raw((size_t)B * A * 4);
    }
    struct RawGuard {
        Backend* bb; std::vector<void*> ps;
        ~RawGuard() { for (void* p : ps) if (p) bb->free_raw(p); }
    } raw_guard{b, {}};
    if (n_segs > 1) raw_guard.ps = {carry_H, carry_P, carry_Z, carry_F, carry_act};
    static const bool g3_on = g3_state_active();
    // v0.5 B4: bank-only cross-chunk gradient tape. Heavy chunks still run with seg_chunks (default 1/2),
    // while G3 dual_update states are replayed on a small dedicated tape so v_split/a_decay_* receive
    // cross-chunk gradients without retaining full chunk activation graphs.
    static const bool bank_bptt = []() { const char* e = std::getenv("SXPL_BANK_BPTT"); return e && std::atoi(e) != 0; }();
    ModelAutograd bank_ag;
    bool bank_active = bank_bptt && g3_on && bank_act_ && bank_grad_;
    if (bank_active) {
        bank_act_->reset(); bank_grad_->reset();
        bank_ag.init(b, bank_act_.get(), bank_grad_.get());
        bank_ag.enabled = true;
    }
    std::vector<Var> bank_H_roots;
    std::vector<int> bank_root_chunk;
    std::vector<Tensor> bank_H_grads;  // indexed by global chunk id (seed = dLoss/dh_act at segment end)
    std::vector<Tensor> bank_idx_by_chunk;
    std::vector<int> bank_root_node;   // global chunk id -> bank_ag node index of packed dual root
    Var bank_prevP;
    bool bank_has_prev = false;
    auto bank_copy = [&](Tensor src) -> Var {
        Tensor dst = bank_ag.act_arena->alloc_shape(src.shape, src.dtype);
        b->copy_d2d(dst.ptr, src.ptr, (size_t)src.nbytes());
        return bank_ag.leaf(dst);
    };

    // Pair index tensors for consistency (constant for given B, S; rebuilt into each segment's outer_act)
    std::vector<int32_t> pi_h, pj_h;
    // E0 (v0.2): only `cons_pairs` row-pairs (rows [0,k) paired with rows [B/2, B/2+k)) carry CONS supervision.
    // Remaining rows keep their normal LM/AST labels so CONS can never wipe AST supervision for a whole batch.
    int P_half = in.has_cons_pairs ? (in.cons_pairs > 0 ? std::min(in.cons_pairs, B / 2) : (B / 2)) : 0;
    if (P_half > 0) {
        pi_h.resize((size_t)P_half * S); pj_h.resize((size_t)P_half * S);
        for (int p = 0; p < P_half; ++p)
            for (int s = 0; s < S; ++s) {
                pi_h[(size_t)p * S + s] = p * S + s;
                pj_h[(size_t)p * S + s] = (p + P_half) * S + s;
            }
    }

    // ---- v0.3 FFE Stage-A: cross-chunk batched Event Encoder (ONE pass over all chunks of the step) ----
    // Event encoder only depends on token ids (not manifold state), so the 16 chunk-sequential passes over
    // [B*64, ...] collapse into a single pass over [n_chunks*B, ...]. The encoder tape keeps its own arenas
    // alive for the whole step; per-chunk outer leaves point at row-slices of the batched outputs, and the
    // accumulated gradients are back-propagated once at the end of the step. Exact math; weights unchanged.
    struct EvBatch {
        bool on = false;
        ModelAutograd ag;
        EventOut out;
        Tensor g_vt, g_msg, g_rl;
    } evb;
    static const int ffe_batch_ev = []() { const char* e = std::getenv("SXPL_FFE_BATCH_EV"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
    if (ffe_batch_ev != 0 && n_chunks_total >= 2) {
        evb.on = true;
        g_ffe_ev.reset_arenas(b, evb.ag);
        Tensor tok_all(in.tokens_i32.ptr, DType::I32, {(int64_t)n_chunks_total * B, S}, false);
        long long k0 = sxpl_klaunch_total(), g0 = sxpl_gemm_total();
        evb.out = encode_chunk_events(*this, evb.ag, tok_all);
        if (launch_count) {
            printf("[FFE] batched encoder rows=%d kernels=%lld gemms=%lld act_mb=%.1f\n", n_chunks_total * B, sxpl_klaunch_total() - k0, sxpl_gemm_total() - g0, g_ffe_ev.act->peak_bytes() / 1048576.0);
            fflush(stdout);
        }
        g_ffe_ev.prepare_grads(b, evb.out.v_t.t, evb.out.ev_msg.t, evb.out.r_logits.t);
        evb.g_vt = g_ffe_ev.g_vt; evb.g_msg = g_ffe_ev.g_msg; evb.g_rl = g_ffe_ev.g_rl;
    }

    size_t ig_peak_obs = 0;
    static const float dar_route_w = []() {
        const char* e = std::getenv("SXPL_DAR_ROUTE_W");
        return e ? (float)std::atof(e) : 0.2f;
    }();
    const bool dar_on = dar_enabled() && dar_enabled_cfg && age_enabled_cfg && lw.route > 0.0f;
    const float route_seed = dar_on ? dar_route_w : 0.0f;

    for (int seg = 0; seg < n_segs; ++seg) {
        outer_act_->reset(); outer_grad_->reset(); inner_act_->reset(); inner_grad_->reset();

        std::vector<std::unique_ptr<ModelAutograd>> inner_tapes;
        std::vector<std::pair<ModelAutograd*, Var>> route_only_roots; // R1-AGE standalone route-loss roots
        ModelAutograd outer_ag;
        outer_ag.init(b, outer_act_.get(), outer_grad_.get());
        outer_ag.enabled = true;

        Tensor one_seed = outer_act_->alloc_shape({1}, DType::BF16);
        b->fill(one_seed, 1.0f);

        int seg_start_c = seg * seg_chunks;
        int seg_end_c = std::min(n_chunks_total, seg_start_c + seg_chunks);
        int n_c_seg = seg_end_c - seg_start_c;

        // Outer manifold starting state for this segment
        Tensor H_cur_t, P_cur_t, Z_cur_t, F_cur_t;
        int pH_outer = -1, pP_outer = -1, pZ_outer = -1, pF_outer = -1;
        Tensor act_prev_t;
        if (seg == 0) {
            Var H_emb = outer_ag.embedding(init_ids_t, p("node_id_emb"));
            Var P_emb = outer_ag.embedding(init_ids_t, p("base_pos"));
            Var Z_emb = outer_ag.embedding(init_ids_t, p("init_z"));
            Var Pv = outer_ag.sphere_proj(outer_ag.reshape(P_emb, {B, N, 3}), 1e-6f);
            H_cur_t = H_emb.t.view({B, N, Ds}); pH_outer = H_emb.idx;
            P_cur_t = Pv.t.view({B, N, 3});     pP_outer = Pv.idx;
            Z_cur_t = Z_emb.t.view({B, N, cfg.fiber_dim}); pZ_outer = Z_emb.idx;
            // v0.4 G3: fast-bank state starts at zero each step (no gradient path into it).
            F_cur_t = outer_act_->alloc_shape({B, N, Ds}, DType::BF16);
            b->fill(F_cur_t, 0.0f);
            act_prev_t = def_act_t;
        } else {
            H_cur_t = Tensor(carry_H, DType::BF16, {B, N, Ds}, false);
            P_cur_t = Tensor(carry_P, DType::BF16, {B, N, 3}, false);
            Z_cur_t = Tensor(carry_Z, DType::BF16, {B, N, 4}, false);
            F_cur_t = Tensor(carry_F, DType::BF16, {B, N, Ds}, false);
            act_prev_t = Tensor(carry_act, DType::I32, {B, A}, false);
        }
        int bank_leaf_idx = -1;
        if (bank_active && seg > 0) {
            Var Hleaf = outer_ag.leaf(H_cur_t);
            pH_outer = Hleaf.idx;
            bank_leaf_idx = Hleaf.idx;
        }

        std::vector<Var> loss_roots;
        struct LmLog { Tensor loss_sum, pred; int c_global; };
        struct SLabel { Tensor loss_sum; };
        std::vector<LmLog> lm_logs;
        std::vector<Tensor> ast_sums, rec_sums, cons_vals, stab_vals, route_vals, cfd_vals;

        auto ft0 = Clock::now();
        Var carm_K_var, carm_V_var;
        if (carm_memory_enabled() && carm_B == B) {
            carm_K_var = outer_ag.constant(Tensor(carm_K, DType::BF16, {B, carm_M, c.d_slp_q}, false));
            carm_V_var = outer_ag.constant(Tensor(carm_V, DType::BF16, {B, carm_M, Ds}, false));
        }
        Var last_bH_outer;
        bool has_last_bH = false;
        Tensor last_H_t = H_cur_t, last_pos_t = P_cur_t, last_F_t = F_cur_t, last_ha_t, last_act_for_h;
        std::vector<Var> ev_leaf_vt, ev_leaf_msg, ev_leaf_rl;

        for (int c_glob = seg_start_c; c_glob < seg_end_c; ++c_glob) {
            Tensor tok_c = slice_chunk_3d(in.tokens_i32, c_glob, B, S, 1);
            EventOut ev;
            Var ev_vt, ev_rlog;
            if (evb.on) {
                int64_t r0 = (int64_t)c_glob * B;
                ev_vt = outer_ag.leaf(evb.out.v_t.t.slice_rows(r0, B));
                ev.ev_msg = outer_ag.leaf(evb.out.ev_msg.t.slice_rows(r0, B));
                ev_rlog = outer_ag.leaf(evb.out.r_logits.t.slice_rows(r0, B));
                ev.tau_t = evb.out.tau_t; // only used inside encoder
                ev.p_str = evb.out.p_str; // only used inside encoder
                ev_leaf_vt.push_back(ev_vt); ev_leaf_msg.push_back(ev.ev_msg); ev_leaf_rl.push_back(ev_rlog);
            } else {
                ev = encode_chunk_events(*this, outer_ag, tok_c);
                commit_event_carry(); // N5: sequential carry path
                ev_vt = ev.v_t; ev_rlog = ev.r_logits;
            }
            ev_vt = event_readout(*this, outer_ag, ev_vt);

            Tensor active_idx_buf = outer_act_->alloc_shape({B, A}, DType::I32);
            inner_tapes.emplace_back(std::make_unique<ModelAutograd>());
            ModelAutograd* iag = inner_tapes.back().get();
            iag->init(b, inner_act_.get(), inner_grad_.get());
            iag->enabled = true;

            Tensor lroute_slot = dar_on ? outer_act_->alloc_shape({1}, DType::F32) : Tensor();
            Var route_root;
            InnerOut iout = build_inner_chunk(*this, *iag, H_cur_t, P_cur_t, Z_cur_t, F_cur_t,
                                              ev.ev_msg.t.view({B, S, Ds}), active_idx_buf,
                                              cand_s_t, cand_x_t, *inner_act_, oasp_enabled_cfg, compute_gate_metrics, nullptr,
                                              lroute_slot, &route_root);
            if (iout.route_loss.ptr) {
                route_vals.push_back(iout.route_loss);
                if (soft_age_enabled() && route_root.idx >= 0)
                    route_only_roots.push_back({iag, route_root});
            }
            min_den_all = std::min(min_den_all, iout.min_den);

            if (bank_active && iout.has_g3_vals) {
                auto bank_const_copy = [&](Tensor src) -> Var {
                    Tensor dst = bank_ag.act_arena->alloc_shape(src.shape, src.dtype);
                    b->copy_d2d(dst.ptr, src.ptr, (size_t)src.nbytes());
                    return Var(dst, -1);
                };
                Var hk_v = bank_const_copy(iout.g3_hk);
                static const bool bank_g2 = []() { const char* e = std::getenv("SXPL_BANK_G2"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
                Var pre_v = bank_g2 ? bank_ag.linear(hk_v, p("w_delta"), p("b_delta")) : bank_const_copy(iout.g3_pre);
                Var dual_b;
                if (bank_has_prev) {
                    dual_b = bank_ag.dual_update_chain(bank_prevP, Var(), Var(), hk_v, pre_v,
                                                       p("v_split"), p("a_decay_slow"), p("a_decay_fast"));
                } else {
                    Var s_old_v = bank_copy(iout.g3_sold);
                    Var f_old_v = bank_copy(iout.g3_fold);
                    dual_b = bank_ag.dual_update_chain(Var(), s_old_v, f_old_v, hk_v, pre_v,
                                                       p("v_split"), p("a_decay_slow"), p("a_decay_fast"));
                }
                bank_prevP = dual_b; bank_has_prev = true;
                // Only segment-end chunks need a root: their packed H=(S,F) becomes the next segment's H leaf.
                if (c_glob == seg_end_c - 1 && seg_end_c < n_chunks_total) {
                    Tensor act_copy = bank_ag.act_arena->alloc_shape({B, A}, DType::I32);
                    b->copy_d2d(act_copy.ptr, active_idx_buf.ptr, (size_t)active_idx_buf.nbytes());
                    if ((int)bank_idx_by_chunk.size() <= c_glob) bank_idx_by_chunk.resize((size_t)c_glob + 1);
                    bank_idx_by_chunk[(size_t)c_glob] = act_copy;
                    bank_H_roots.push_back(dual_b);
                    bank_root_chunk.push_back(c_glob);
                    if ((int)bank_root_node.size() <= c_glob) bank_root_node.resize((size_t)c_glob + 1, -1);
                    bank_root_node[(size_t)c_glob] = dual_b.idx;
                }
            }

            // 3 consecutive outer bridge nodes (bP, bZ, bH) sharing ctl->ran guard (+ bF when G3 dual-bank active)
            auto ctl = std::make_shared<BridgeCtl>();
            ctl->ig_peak_ptr = &ig_peak_obs;
            ctl->iag = iag; ctl->rH = iout.H_next; ctl->rP = iout.pos_next; ctl->rZ = iout.z_next;
            if (iout.route_loss.ptr && route_root.idx >= 0) {
                ctl->rRoute = route_root; ctl->has_route = true; ctl->route_seed = route_seed;
            }
            ctl->pH = pH_outer; ctl->pP = pP_outer; ctl->pZ = pZ_outer; ctl->pEV = ev.ev_msg.idx;
            ModelAutograd* oag_ptr = &outer_ag;
            Arena* igrad_ptr = inner_grad_.get();
            auto bfn = [ctl, oag_ptr, igrad_ptr](TapeNode&) { run_bridge_once(oag_ptr, igrad_ptr, ctl.get()); };
            Var bP = outer_ag.push(iout.pos_next.t, bfn);
            Var bZ = outer_ag.push(iout.z_next.t, bfn);
            Var bH = outer_ag.push(iout.H_next.t, bfn);
            ctl->oP = bP.idx; ctl->oZ = bZ.idx; ctl->oH = bH.idx;
            Var bF;
            bool has_bF = false;
            if (g3_on) {
                ctl->rF = iout.F_next; ctl->pF = pF_outer;
                bF = outer_ag.push(iout.F_next.t, bfn);
                ctl->oF = bF.idx;
                has_bF = true;
            }

            // SLP logits: reads previous committed manifold H_{c-1} + CARM episodic memory M_{c-1}.
            const bool r2_cf_on = (lw.cfd > 0.0f || lw.sens > 0.0f) && in.cfd_pairs > 0 && in.cfd_slots.valid();
            Var r_slp;
            Tensor oracle_c = in.dfr_oracle_ids.valid()
                ? slice_chunk_flat(in.dfr_oracle_ids, c_glob, B, S) : Tensor();
            Tensor cand_c;
            if (in.dfr_cand_ids.valid()) {
                int64_t Kc = in.dfr_cand_ids.numel() / (int64_t)(in.n_chunks * B);
                cand_c = Tensor((char*)in.dfr_cand_ids.ptr + (size_t)c_glob * B * Kc * 4,
                                DType::I32, {B, Kc}, false);
            }
            Var fact_score_c;
            Var logits_c = compute_slp_logits(*this, outer_ag, Var(H_cur_t, pH_outer), act_prev_t, ev_vt,
                                              r2_cf_on ? &r_slp : nullptr, ev.ev_msg.t.view({B, S, Ds}), tok_c,
                                              -1, carm_K_var, carm_V_var, oracle_c, cand_c,
                                              (lw.dfr_fact > 0.0f) ? &fact_score_c : nullptr);
            Tensor logits_2d = logits_c.t.view({B * S, V});

            if (r2_cf_on && c_glob == in.cfd_chunk) {
                Tensor lcfd = outer_act_->alloc_shape({1}, DType::F32);
                Tensor tgt_c = slice_chunk_flat(in.targets_lm_i32, c_glob, B, S);
                if (lw.sens < 0.0f) {
                    // FCR bidirectional CF negative regime: symmetric KL between A/B
                    // answer-position distributions (margin<0 selects consistency mode).
                    float gscale = lw.cfd / (float)(2 * in.cfd_pairs);
                    Var cr = outer_ag.pair_cfd_loss(Var(logits_2d, logits_c.idx), tgt_c, in.cfd_pairs, S, in.cfd_slot,
                                                    -1.0f, gscale, lcfd);
                    loss_roots.push_back(cr);
                    cfd_vals.push_back(lcfd);
                } else {
                    // R2-CSMPS C: strict per-pair answer slots + L_cf + L_sens on SLP readout only.
                    Var cr = outer_ag.pair_cf_sens_loss(Var(logits_2d, logits_c.idx),
                                                        r_slp, tgt_c, in.cfd_slots, in.cfd_pairs, S, V, Ds,
                                                        2.0f, 1.0f, lw.cfd, lw.sens, lcfd);
                    loss_roots.push_back(cr);
                    cfd_vals.push_back(lcfd);
                }
            } else if (lw.cfd > 0.0f && in.cfd_pairs > 0 && c_glob == in.cfd_chunk && in.cfd_slot >= 0 && in.cfd_slot < S) {
                // E4 CFD legacy path (single shared slot) preserved bitwise.
                Tensor lcfd = outer_act_->alloc_shape({1}, DType::F32);
                Tensor tgt_c = slice_chunk_flat(in.targets_lm_i32, c_glob, B, S);
                float gscale = lw.cfd / (float)(2 * in.cfd_pairs);
                Var cr = outer_ag.pair_cfd_loss(Var(logits_2d, logits_c.idx), tgt_c, in.cfd_pairs, S, in.cfd_slot,
                                                2.0f, gscale, lcfd);
                loss_roots.push_back(cr);
                cfd_vals.push_back(lcfd);
            }
            // LM CE
            if (lw.lm > 0.0f) {
                Tensor loss_s = outer_act_->alloc_shape({1}, DType::F32);
                Tensor pred_t = outer_act_->alloc_shape({B * S}, DType::I32);
                Var r = outer_ag.ce_push_node(Var(logits_2d, logits_c.idx), slice_chunk_flat(in.targets_lm_i32, c_glob, B, S),
                                              pred_t, loss_s, lw.lm / (float)n_lm);
                loss_roots.push_back(r);
                lm_logs.push_back({loss_s, pred_t, c_glob});
            }
            // SXPL-DFR L_decision: CE over ANSWER candidate scores F_theta(q,f,a_i),
            // supervising the correct answer against competing answer candidates.
            if (lw.dfr_fact > 0.0f && fact_score_c.t.valid() && in.dfr_fact_slots.valid()
                && in.dfr_fact_slots.numel() == B && c_glob == in.cfd_chunk) {
                Tensor loss_s = outer_act_->alloc_shape({1}, DType::F32);
                Tensor pred_t = outer_act_->alloc_shape({B}, DType::I32);
                Var r = outer_ag.ce_push_node(fact_score_c, in.dfr_fact_slots, pred_t, loss_s, lw.dfr_fact / (float)B);
                loss_roots.push_back(r);
            }
            // AST relation CE (7 classes, background target = -1 ignored by kernel)
            if (lw.ast > 0.0f && n_ast > 0.0) {
                Tensor loss_s = outer_act_->alloc_shape({1}, DType::F32);
                Tensor pred_t = outer_act_->alloc_shape({B * S}, DType::I32);
                Var r = outer_ag.ce_push_node(ev_rlog, slice_chunk_flat(in.targets_ast_i32, c_glob, B, S),
                                              pred_t, loss_s, lw.ast / (float)n_ast);
                loss_roots.push_back(r);
                ast_sums.push_back(loss_s);
            }
            // Masked relation/token recovery CE (reuses same logits Var, extra gradients via acc)
            if (lw.recover > 0.0f && n_rec > 0.0) {
                Tensor loss_s = outer_act_->alloc_shape({1}, DType::F32);
                Tensor pred_t = outer_act_->alloc_shape({B * S}, DType::I32);
                Var r = outer_ag.ce_push_node(Var(logits_2d, logits_c.idx), slice_chunk_flat(in.targets_rec_i32, c_glob, B, S),
                                              pred_t, loss_s, lw.recover / (float)n_rec);
                loss_roots.push_back(r);
                rec_sums.push_back(loss_s);
            }
            // Semantic paraphrase consistency on first chunk of segment (rows b and b+B/2 pairs)
            if (lw.cons > 0.0f && in.has_cons_pairs && P_half > 0 && c_glob == seg_start_c) {
                int64_t Pn = (int64_t)P_half * S;
                Tensor pit = outer_act_->alloc_shape({Pn}, DType::I32);
                Tensor pjt = outer_act_->alloc_shape({Pn}, DType::I32);
                b->copy_h2d(pit.ptr, pi_h.data(), pi_h.size() * 4);
                b->copy_h2d(pjt.ptr, pj_h.data(), pj_h.size() * 4);
                Tensor lcons = outer_act_->alloc_shape({1}, DType::F32);
                float gscale = lw.cons * 2.0f / (float)(Pn * c.d_ev);
                Var cr = outer_ag.pair_mse_cons(ev_vt, pit, pjt, lcons, gscale, 1.0f / (float)(Pn * c.d_ev));
                loss_roots.push_back(cr);
                cons_vals.push_back(lcons);
            }

            // Carry updates for next chunk (outer Var bridges + inner tensors)
            H_cur_t = iout.H_next.t; P_cur_t = iout.pos_next.t; Z_cur_t = iout.z_next.t;
            pH_outer = bH.idx; pP_outer = bP.idx; pZ_outer = bZ.idx;
            if (has_bF) { F_cur_t = iout.F_next.t; pF_outer = bF.idx; }
            act_prev_t = active_idx_buf;
            last_bH_outer = bH; has_last_bH = true;
            last_H_t = iout.H_next.t; last_pos_t = iout.pos_next.t; last_F_t = iout.F_next.t;
            last_ha_t = iout.hard_anchor; last_act_for_h = active_idx_buf;
            if (carm_K_var.t.valid()) {
                CarmMem cm = carm_write_chunk(outer_ag, *this, carm_K_var, carm_V_var, ev_vt, ev.ev_msg,
                                              1.0f / std::sqrt((float)c.d_slp_q));
                carm_K_var = cm.K; carm_V_var = cm.V;
            }
        }
        if (carm_K_var.t.valid()) {
            b->copy_d2d(carm_K, carm_K_var.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
            b->copy_d2d(carm_V, carm_V_var.t.ptr, (size_t)B * carm_M * Ds * 2);
            // SXPL-DFR explicit fact record: E = Entity/Relation address (from write-key),
            // Src = provenance chunk id; tier-2 host mirror archives older slots.
            if (carm_E && carm_Src) {
                b->copy_d2d(carm_E, carm_K_var.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
                std::vector<uint16_t> src_row((size_t)B * carm_M, ugd_f2bf((float)carm_source_chunk));
                b->copy_h2d(carm_Src, src_row.data(), src_row.size() * 2);
                ++carm_source_chunk;
                carm_tier_archive();
            }
        }

        if (lw.stable > 0.0f && has_last_bH) {
            Tensor lstab = outer_act_->alloc_shape({1}, DType::F32);
            if (stable_overflow_enabled()) {
                float gscale = lw.stable / (float)(B * std::max(1, n_c_seg));
                Var sr = outer_ag.stable_overflow(last_bH_outer, lstab, stable_rmax(), gscale);
                loss_roots.push_back(sr);
                stab_vals.push_back(lstab);
            } else {
                float gscale = lw.stable * 2.0f / (float)(B * N * Ds * std::max(1, n_c_seg));
                Var sr = outer_ag.stable_mean_sq(last_bH_outer, lstab, gscale, 1.0f / (float)(B * N * Ds));
                loss_roots.push_back(sr);
                stab_vals.push_back(lstab);
            }
        }

        b->synchronize();
        auto ft1 = Clock::now();

        if (!loss_roots.empty()) {
            std::vector<Tensor> seeds(loss_roots.size(), one_seed);
            outer_ag.backward_from_many(loss_roots, seeds);
        } else if (!route_only_roots.empty()) {
            // R1-AGE: standalone route-loss backward when no primary loss root exists.
            // Keeps the inner-tape route proxy independently trainable and measurable.
            for (auto& rr : route_only_roots) {
                inner_grad_->reset();
                Tensor rseed = inner_grad_->alloc_shape({1}, DType::BF16);
                b->fill(rseed, route_seed);
                std::vector<Var> rroots = {rr.second};
                std::vector<Tensor> rseeds = {rseed};
                rr.first->backward_from_many(rroots, rseeds);
            }
        }
        if (bank_active && bank_leaf_idx >= 0 && bank_leaf_idx < (int)outer_ag.nodes.size()
            && outer_ag.nodes[bank_leaf_idx].has_grad) {
            if (seg_start_c > 0) {
                int seed_chunk = seg_start_c - 1;  // h_act root at end of previous chunk
                Tensor gfull = outer_ag.nodes[bank_leaf_idx].grad;  // [B,N,Ds]
                int64_t M_pk = (int64_t)B * A;
                int rn = bank_root_node[(size_t)seed_chunk];
                auto& rnode = bank_ag.nodes[(size_t)rn];
                Tensor gpack = bank_ag.grad_arena->alloc_shape({2 * M_pk, Ds}, DType::BF16);
                Tensor aidx = bank_idx_by_chunk[(size_t)seed_chunk];
                Tensor gseed(gpack.ptr, DType::BF16, {B, A, Ds}, false);
                b->gather_nodes(gfull, aidx, gseed);
                b->copy_d2d((char*)gpack.ptr + (size_t)M_pk * (size_t)Ds * 2, gpack.ptr, (size_t)M_pk * (size_t)Ds * 2);
                rnode.grad = gpack;
                rnode.has_grad = true;
            }
        }
        // Collect per-chunk encoder-slice gradients into the flat step buffers (batched encoder bwd at step end).
        if (evb.on) {
            auto grab = [&](Var v, Tensor big, int64_t r0) {
                if (v.idx < 0 || !outer_ag.nodes[(size_t)v.idx].has_grad) return;
                size_t row_bytes = (size_t)big.nbytes() / (size_t)big.shape[0];
                b->copy_d2d((char*)big.ptr + (size_t)r0 * row_bytes, outer_ag.nodes[(size_t)v.idx].grad.ptr,
                            row_bytes * (size_t)B);
            };
            for (int k = 0; k < n_c_seg; ++k) {
                int64_t r0 = (int64_t)(seg_start_c + k) * B;
                grab(ev_leaf_vt[(size_t)k], evb.g_vt, r0);
                grab(ev_leaf_msg[(size_t)k], evb.g_msg, r0);
                grab(ev_leaf_rl[(size_t)k], evb.g_rl, r0);
            }
        }
        b->synchronize();
        auto ft2 = Clock::now();
        fwd_ms_sum += std::chrono::duration<double, std::milli>(ft1 - ft0).count();
        bwd_ms_sum += std::chrono::duration<double, std::milli>(ft2 - ft1).count();

        last_bmm_log.insert(last_bmm_log.end(), outer_ag.bmm_log.begin(), outer_ag.bmm_log.end());
        for (auto& t : inner_tapes) last_bmm_log.insert(last_bmm_log.end(), t->bmm_log.begin(), t->bmm_log.end());

        out.peak_outer_act = std::max(out.peak_outer_act, outer_act_->peak_bytes());
        out.peak_outer_grad = std::max(out.peak_outer_grad, outer_grad_->peak_bytes());
        out.peak_inner_act = std::max(out.peak_inner_act, inner_act_->peak_bytes());
        out.peak_inner_grad = std::max(out.peak_inner_grad, ig_peak_obs);

        if (read_losses) {
            // Pack all scalar losses into one F32 device buffer (1 D2H) and preds/targets into one I32 buffer (1 D2H).
            size_t n_f = lm_logs.size() + ast_sums.size() + rec_sums.size() + cons_vals.size() + stab_vals.size() + route_vals.size() + cfd_vals.size();
            size_t n_lgt = (size_t)lm_logs.size() * (size_t)B * S;
            ensure_pack_bufs(2 * n_lgt, n_f + 8);
            char* fp = (char*)pack_f32_dev_;
            size_t fi = 0;
            auto push_f32 = [&](Tensor t) { b->copy_d2d(fp + fi * 4, t.ptr, 4); ++fi; };
            for (auto& l : lm_logs) push_f32(l.loss_sum);
            for (auto& t : ast_sums) push_f32(t);
            for (auto& t : rec_sums) push_f32(t);
            for (auto& t : cons_vals) push_f32(t);
            for (auto& t : stab_vals) push_f32(t);
            for (auto& t : route_vals) push_f32(t);
            for (auto& t : cfd_vals) push_f32(t);
            std::vector<float> fh(fi > 0 ? fi : 1, 0.0f);
            if (fi > 0) b->copy_d2h(fh.data(), pack_f32_dev_, fi * 4);
            size_t idx = 0;
            double ls_lm = 0, ls_ast = 0, ls_rec = 0, ls_cons = 0, ls_stab = 0, ls_route = 0;
            for (size_t k = 0; k < lm_logs.size(); ++k) ls_lm += (double)fh[idx++];
            for (size_t k = 0; k < ast_sums.size(); ++k) ls_ast += (double)fh[idx++];
            for (size_t k = 0; k < rec_sums.size(); ++k) ls_rec += (double)fh[idx++];
            double csum = 0; for (size_t k = 0; k < cons_vals.size(); ++k) csum += (double)fh[idx++];
            double ssum = 0; for (size_t k = 0; k < stab_vals.size(); ++k) ssum += (double)fh[idx++];
            double rsum = 0; for (size_t k = 0; k < route_vals.size(); ++k) rsum += (double)fh[idx++];
            double fsum = 0; for (size_t k = 0; k < cfd_vals.size(); ++k) fsum += (double)fh[idx++];
            if (!cons_vals.empty()) ls_cons = csum;
            if (!stab_vals.empty()) ls_stab = ssum;
            if (!route_vals.empty()) ls_route = rsum;
            if (lm_logs.size() > 0) {
                char* ib = (char*)pack_i32_dev_;
                size_t nch1 = (size_t)lm_logs.size() * B * S;
                size_t off2 = 0;
                for (auto& l : lm_logs) {
                    b->copy_d2d(ib + off2 * 4, l.pred.ptr, (size_t)B * S * 4);
                    Tensor tl = slice_chunk_flat(in.targets_lm_i32, l.c_global, B, S);
                    b->copy_d2d(ib + (nch1 + off2) * 4, tl.ptr, (size_t)B * S * 4);
                    off2 += (size_t)B * S;
                }
                std::vector<int32_t> ih(2 * nch1);
                b->copy_d2h(ih.data(), pack_i32_dev_, ih.size() * 4);
                for (size_t i = 0; i < nch1; ++i) {
                    int32_t ph = ih[i], th = ih[nch1 + i];
                    if (th >= 0 && th < V) { ++tot_top1_cnt; if (ph == th) ++tot_top1_ok; }
                }
            }
            tot_lm_sum += ls_lm; tot_ast_sum += ls_ast; tot_rec_sum += ls_rec;
            if (!cons_vals.empty()) tot_cons_sum += ls_cons / (double)cons_vals.size();
            if (!stab_vals.empty()) tot_stab_sum += ls_stab / (double)stab_vals.size();
            if (!route_vals.empty()) tot_route_sum += ls_route / (double)route_vals.size();
            if (!cfd_vals.empty()) tot_cfd_sum += fsum / (double)cfd_vals.size();
        }
        if (compute_gate_metrics) {
            compute_gate_pos_stats(b, last_pos_t, last_act_for_h, B, N, A, c.n_anchors, last_ha_t, last_H_t,
                                   unit_err, cross_std, grp_mean, grp_max);
        }

        // Carry committed manifold to next segment (detach)
        if (seg + 1 < n_segs) {
            b->copy_d2d(carry_H, last_H_t.ptr, (size_t)B * N * Ds * 2);
            b->copy_d2d(carry_P, last_pos_t.ptr, (size_t)B * N * 3 * 2);
            b->copy_d2d(carry_Z, Z_cur_t.ptr, (size_t)B * N * 4 * 2);
            b->copy_d2d(carry_F, last_F_t.ptr, (size_t)B * N * Ds * 2);
            b->copy_d2d(carry_act, act_prev_t.ptr, (size_t)B * A * 4);
            b->synchronize();
        }
    }

    // v0.5 B4: one backward over the lightweight bank-only tape (accumulates cross-chunk grads into v_split/a_decay_*).
    if (bank_active && !bank_H_roots.empty()) {
        auto tb0 = Clock::now();
        bank_ag.backward_seeded();
        b->synchronize();
        bwd_ms_sum += std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();
    }

    // v0.3 FFE Stage-A: one batched backward for the whole-step Event Encoder.
    if (evb.on) {
        auto tb0 = Clock::now();
        std::vector<Var> eroots = {evb.out.v_t, evb.out.ev_msg, evb.out.r_logits};
        std::vector<Tensor> egrads = {evb.g_vt, evb.g_msg, evb.g_rl};
        evb.ag.backward_from_many(eroots, egrads);
        // B4 FIX: the carry gradient d_m_init accumulated during the scan backward is
        // injected into m_s's grad and back-propagated through the scan node so
        // w_u_scan / w_lam_scan / dw receive credit from earlier chunks.
        if (ev_d_m_init) {
            Tensor dmi = Tensor(ev_d_m_init, DType::F32, {ev_carry_B, ev_carry_D}, false);
            Tensor dmi_bf = g_ffe_ev.act->alloc_shape({ev_carry_B, ev_carry_D}, DType::BF16);
            b->copy_d2d(dmi_bf.ptr, dmi.ptr, dmi_bf.nbytes());
            int m_node = -1;
            for (size_t ni = 0; ni < evb.ag.nodes.size(); ++ni) {
                const auto& nd = evb.ag.nodes[ni];
                if (nd.val.dtype == DType::BF16 && nd.val.shape.size() == 3
                    && nd.val.shape[0] == (int64_t)evb.out.v_t.t.shape[0]
                    && nd.val.shape[1] == (int64_t)cfg.chunk_size
                    && nd.val.shape[2] == (int64_t)ev_carry_D) { m_node = (int)ni; break; }
            }
            if (m_node >= 0 && evb.ag.nodes[(size_t)m_node].has_grad) {
                Tensor g = evb.ag.nodes[(size_t)m_node].grad;
                size_t row_bytes = (size_t)ev_carry_D * 2;
                size_t stride_bytes = (size_t)cfg.chunk_size * row_bytes;
                for (int bi = 0; bi < ev_carry_B; ++bi)
                    for (int t = 0; t < cfg.chunk_size; ++t) {
                        Tensor slot((char*)g.ptr + (size_t)bi * stride_bytes + (size_t)t * row_bytes,
                                    DType::BF16, {ev_carry_D}, false);
                        b->add_(slot, dmi_bf);
                    }
                Var ms_var(evb.ag.nodes[(size_t)m_node].val, m_node);
                Tensor seed = g_ffe_ev.act->alloc_shape({1}, DType::BF16);
                b->fill(seed, 1.0f);
                evb.ag.backward_from_many({ms_var}, {seed});
            }
            b->memset_raw(ev_d_m_init, 0, (size_t)ev_carry_B * ev_carry_D * 4);
        }
        b->synchronize();
        bwd_ms_sum += std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();
        if (launch_count) {
            printf("[FFE] batched encoder bwd grad_peak_mb=%.1f\n", g_ffe_ev.grad->peak_bytes() / 1048576.0);
            fflush(stdout);
        }
    }

    out.min_den_rational = (min_den_all == 1e9) ? c.rat_den_floor : min_den_all;
    out.mean_unit_norm_err = unit_err;
    out.cross_node_std = cross_std;
    out.hard_group_mean_size = grp_mean;
    out.hard_group_max_size = grp_max;
    out.count_lm = cached_n_lm_; out.count_ast = cached_n_ast_; out.count_rec = cached_n_rec_;
    if (read_losses) {
        out.loss_lm = tot_lm_sum / n_lm;
        out.loss_ast = tot_ast_sum / n_ast;
        out.loss_cons = tot_cons_sum / std::max(1, n_segs);
        out.loss_recover = tot_rec_sum / n_rec;
        out.loss_stable = tot_stab_sum / std::max(1, n_segs);
        out.loss_route = tot_route_sum / std::max(1, n_segs);
        out.loss_cfd = tot_cfd_sum / std::max(1, n_segs);
        out.loss_total = lw.lm * out.loss_lm + lw.ast * out.loss_ast + lw.cons * out.loss_cons
                       + lw.recover * out.loss_recover + lw.stable * out.loss_stable
                       + (dar_on ? route_seed : 0.0f) * out.loss_route + lw.cfd * out.loss_cfd;
        out.top1_acc = tot_top1_cnt > 0 ? (double)tot_top1_ok / (double)tot_top1_cnt : 0.0;
    }
    out.forward_ms = fwd_ms_sum;
    out.backward_ms = bwd_ms_sum;
    if (launch_count) {
        printf("[LAUNCH] B=%d chunks=%d kernels=%lld gemms=%lld\n", B, n_chunks_total,
               sxpl_klaunch_total(), sxpl_gemm_total());
        fflush(stdout);
    }
    if (ModelAutograd::ir_on()) {
        const char* fp = std::getenv("SXPL_IR_DUMP_FILE");
        std::string path = fp ? fp : "K:/SXPL4D/scratch_lt/sxpl_ir/trace.json";
        FILE* f = std::fopen(path.c_str(), "w");
        if (f) {
            auto& tr = ModelAutograd::ir_trace();
            std::fprintf(f, "[");
            for (size_t i = 0; i < tr.size(); ++i) {
                std::fprintf(f, "%s{\"op\":\"%s\",\"out\":%llu,\"a\":%llu,\"b\":%llu}", i ? "," : "",
                             tr[i].kind, (unsigned long long)tr[i].out, (unsigned long long)tr[i].a, (unsigned long long)tr[i].b);
            }
            std::fprintf(f, "]\n");
            std::fclose(f);
            tr.clear();
        }
    }
    (void)wall0;
    commit_event_carry(); // N5: carry enters next step detached (T-BPTT cut at step boundary)
    return out;
}

// NoGrad evaluation loss (mean CE & top-1 accuracy). Constant memory per chunk.
StepOutput SXPLModel::eval_loss(const StepInputs& in, const LossWeights& lw) {
    StepOutput out{};
    out.cur_N = cur_N;
    out.n_chunks_run = in.n_chunks;
    const ModelConfig& c = cfg;
    int B = in.B, N = cur_N, A = c.active_nodes, S = c.chunk_size, V = c.vocab, Ds = c.state_width;
    ensure_static_dev(B);
    ensure_cand_pools(N);
    if (event_carry_env_on() && (!event_carry_enabled() || ev_carry_B != B)) init_event_carry(B);
    reset_event_carry();
    reset_carm_memory();

    outer_act_->reset(); inner_act_->reset();
    Tensor cand_s_t(cand_s_dev_, DType::I32, {N, 64}, false);
    Tensor cand_x_t(cand_x_dev_, DType::I32, {N, 48}, false);
    Tensor init_ids_t(init_ids_dev_, DType::I32, {B * N}, false);
    Tensor def_act_t(default_act_dev_, DType::I32, {B, A}, false);

    ModelAutograd ag; ag.init(b, outer_act_.get(), outer_grad_.get()); ag.enabled = false;
    ModelAutograd iag; iag.init(b, inner_act_.get(), outer_grad_.get()); iag.enabled = false;

    // Persistent per-chunk state buffers outside per-chunk marks
    Tensor H_hold = outer_act_->alloc_shape({B, N, Ds}, DType::BF16);
    Tensor P_hold = outer_act_->alloc_shape({B, N, 3}, DType::BF16);
    Tensor Z_hold = outer_act_->alloc_shape({B, N, cfg.fiber_dim}, DType::BF16);
    Tensor F_hold = outer_act_->alloc_shape({B, N, Ds}, DType::BF16);
    Tensor act_hold = outer_act_->alloc_shape({B, A}, DType::I32);
    b->fill(F_hold, 0.0f);
    Tensor H_init_emb = ag.embedding(init_ids_t, p("node_id_emb")).t; // untraced Var tensor in outer_act
    Tensor P_init_emb = ag.embedding(init_ids_t, p("base_pos")).t;
    Tensor P_init_u = ag.sphere_proj(ag.constant(P_init_emb), 1e-6f).t;
    Tensor Z_init_emb = ag.embedding(init_ids_t, p("init_z")).t;
    b->copy_d2d(H_hold.ptr, H_init_emb.ptr, H_hold.nbytes());
    b->copy_d2d(P_hold.ptr, P_init_u.ptr, P_hold.nbytes());
    b->copy_d2d(Z_hold.ptr, Z_init_emb.ptr, Z_hold.nbytes());
    b->copy_d2d(act_hold.ptr, def_act_t.ptr, act_hold.nbytes());

    size_t mo = outer_act_->mark(), mi = inner_act_->mark();

    // Reusable scratch for CE (allocated outside marks via raw malloc)
    Tensor dlog_buf(nullptr, DType::BF16, {(int64_t)B * S, V}, false);
    Tensor loss_f(nullptr, DType::F32, {1}, false);
    Tensor pred_t(nullptr, DType::I32, {B * S}, false);
    dlog_buf.ptr = b->malloc_raw(dlog_buf.nbytes());
    loss_f.ptr = b->malloc_raw(loss_f.nbytes());
    pred_t.ptr = b->malloc_raw(pred_t.nbytes());
    struct FreeGuard { Backend* b; std::vector<void*> ps; ~FreeGuard() { for (void* p : ps) b->free_raw(p); } } fg{b, {dlog_buf.ptr, loss_f.ptr, pred_t.ptr}};

    double sum_lm = 0; int64_t cnt_lm = 0, ok_lm = 0;
    for (int cc = 0; cc < in.n_chunks; ++cc) {
        outer_act_->restore(mo); inner_act_->restore(mi);
        Tensor tok_c = slice_chunk_3d(in.tokens_i32, cc, B, S, 1);
        EventOut ev = encode_chunk_events(*this, ag, tok_c);
        commit_event_carry(); // N5: carry across chunks in eval/inference path
        Tensor act_buf = inner_act_->alloc_shape({B, A}, DType::I32);
        InnerOut iout = build_inner_chunk(*this, iag, H_hold, P_hold, Z_hold, F_hold, ev.ev_msg.t.view({B, S, Ds}),
                                          act_buf, cand_s_t, cand_x_t, *inner_act_, oasp_enabled_cfg, false, nullptr);
        Var mem_K, mem_V;
        if (carm_memory_enabled() && carm_B == B) {
            mem_K = ag.constant(Tensor(carm_K, DType::BF16, {B, carm_M, c.d_slp_q}, false));
            mem_V = ag.constant(Tensor(carm_V, DType::BF16, {B, carm_M, Ds}, false));
        }
        Var logits = compute_slp_logits(*this, ag, Var(H_hold, -1), act_hold,
                                        event_readout(*this, ag, ev.v_t),
                                        nullptr, ev.ev_msg.t.view({B, S, Ds}), tok_c, -1, mem_K, mem_V);
        Tensor tgt_c = slice_chunk_flat(in.targets_lm_i32, cc, B, S);
        b->ce_loss_and_dlogits(logits.t.view({B * S, V}), tgt_c, pred_t, loss_f, dlog_buf, 1.0f);
        float ls = b->to_host_vec<float>(loss_f)[0];
        auto ph = b->to_host_vec<int32_t>(pred_t);
        auto th = b->to_host_vec<int32_t>(tgt_c);
        for (int64_t i = 0; i < (int64_t)th.size(); ++i) {
            if (th[i] >= 0 && th[i] < V) { ++cnt_lm; sum_lm += 0; if (ph[i] == th[i]) ++ok_lm; }
        }
        // ls is sum of raw CE over all non-ignored tokens
        (void)ls;
        sum_lm += (double)ls;
        b->copy_d2d(H_hold.ptr, iout.H_next.t.ptr, H_hold.nbytes());
        b->copy_d2d(P_hold.ptr, iout.pos_next.t.ptr, P_hold.nbytes());
        b->copy_d2d(Z_hold.ptr, iout.z_next.t.ptr, Z_hold.nbytes());
        if (g3_state_active()) b->copy_d2d(F_hold.ptr, iout.F_next.t.ptr, F_hold.nbytes());
        b->copy_d2d(act_hold.ptr, act_buf.ptr, act_hold.nbytes());
        if (carm_memory_enabled() && carm_B == B) {
            CarmMem cm = carm_write_chunk(ag, *this, mem_K, mem_V, ev.v_t, ev.ev_msg,
                                          1.0f / std::sqrt((float)c.d_slp_q));
            b->copy_d2d(carm_K, cm.K.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
            b->copy_d2d(carm_V, cm.V.t.ptr, (size_t)B * carm_M * Ds * 2);
            if (carm_E && carm_Src) {
                b->copy_d2d(carm_E, cm.K.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
                std::vector<uint16_t> src_row((size_t)B * carm_M, ugd_f2bf((float)carm_source_chunk));
                b->copy_h2d(carm_Src, src_row.data(), src_row.size() * 2);
                ++carm_source_chunk;
                carm_tier_archive();
            }
        }
        (void)lw;
    }
    out.loss_lm = cnt_lm > 0 ? sum_lm / (double)cnt_lm : 0.0;
    out.loss_total = out.loss_lm;
    out.count_lm = cnt_lm;
    out.top1_acc = cnt_lm > 0 ? (double)ok_lm / (double)cnt_lm : 0.0;
    b->synchronize();
    return out;
}

// NoGrad 7-class relation-head accuracy on positions with target >= 0 (uses ev.r_logits from causal event encoder).
double SXPLModel::eval_relation_top1(const StepInputs& in, const std::vector<int32_t>& targets_ast_host, int64_t* out_count,
                                     double* out_balanced_acc, double* out_majority_acc, std::vector<int64_t>* out_confusion) {
    const ModelConfig& c = cfg;
    int B = in.B, S = c.chunk_size;
    ensure_static_dev(B);
    ensure_cand_pools(cur_N);
    outer_act_->reset(); inner_act_->reset();
    Tensor cand_s_t(cand_s_dev_, DType::I32, {cur_N, 64}, false);
    Tensor cand_x_t(cand_x_dev_, DType::I32, {cur_N, 48}, false);
    (void)cand_s_t; (void)cand_x_t;
    ModelAutograd ag; ag.init(b, outer_act_.get(), outer_grad_.get()); ag.enabled = false;
    size_t mo = outer_act_->mark();
    int64_t ok = 0, cnt = 0;
    int64_t gold[7] = {0, 0, 0, 0, 0, 0, 0}, conf[49] = {0};
    size_t exp_sz = (size_t)in.n_chunks * B * S;
    if (targets_ast_host.size() < exp_sz) throw std::runtime_error("targets_ast_host too small in eval_relation_top1");
    for (int cc = 0; cc < in.n_chunks; ++cc) {
        outer_act_->restore(mo);
        Tensor tok_c = slice_chunk_3d(in.tokens_i32, cc, B, S, 1);
        EventOut ev = encode_chunk_events(*this, ag, tok_c);
        commit_event_carry(); // N5: carry across chunks in eval/inference path
        auto rl = b->to_host_vec<float>(ev.r_logits.t); // [B*S, 7]
        const int32_t* th = targets_ast_host.data() + (size_t)cc * B * S;
        for (int i = 0; i < B * S; ++i) {
            if (th[i] >= 0 && th[i] < 7) {
                ++cnt;
                int best = 0; float bv = rl[(size_t)i * 7];
                for (int k = 1; k < 7; ++k) if (rl[(size_t)i * 7 + k] > bv) { bv = rl[(size_t)i * 7 + k]; best = k; }
                if (best == th[i]) ++ok;
                gold[th[i]]++;
                conf[(size_t)th[i] * 7 + best]++;
            }
        }
    }
    if (out_count) *out_count = cnt;
    if (out_confusion) out_confusion->assign(conf, conf + 49);
    if (out_majority_acc) {
        int64_t mx = 0; for (int k = 0; k < 7; ++k) if (gold[k] > mx) mx = gold[k];
        *out_majority_acc = cnt > 0 ? (double)mx / (double)cnt : 0.0;
    }
    if (out_balanced_acc) {
        double rec_sum = 0; int ncls = 0;
        for (int k = 0; k < 7; ++k) if (gold[k] > 0) { rec_sum += (double)conf[(size_t)k * 7 + k] / (double)gold[k]; ++ncls; }
        *out_balanced_acc = ncls > 0 ? rec_sum / (double)ncls : 0.0;
    }
    return cnt > 0 ? (double)ok / (double)cnt : 0.0;
}

void SXPLModel::forward_logits_only(const StepInputs& in, Tensor out_logits, ManifoldSnapshot* snap_first_chunk) {
    const ModelConfig& c = cfg;
    int B = in.B, N = cur_N, A = c.active_nodes, S = c.chunk_size, V = c.vocab, Ds = c.state_width;
    ensure_static_dev(B);
    ensure_cand_pools(N);
    if (event_carry_env_on() && (!event_carry_enabled() || ev_carry_B != B)) init_event_carry(B);
    reset_event_carry();
    reset_carm_memory();

    outer_act_->reset(); inner_act_->reset();
    Tensor cand_s_t(cand_s_dev_, DType::I32, {N, 64}, false);
    Tensor cand_x_t(cand_x_dev_, DType::I32, {N, 48}, false);
    Tensor init_ids_t(init_ids_dev_, DType::I32, {B * N}, false);
    Tensor def_act_t(default_act_dev_, DType::I32, {B, A}, false);

    ModelAutograd ag; ag.init(b, outer_act_.get(), outer_grad_.get()); ag.enabled = false;
    ModelAutograd iag; iag.init(b, inner_act_.get(), outer_grad_.get()); iag.enabled = false;

    Tensor H_hold = outer_act_->alloc_shape({B, N, Ds}, DType::BF16);
    Tensor P_hold = outer_act_->alloc_shape({B, N, 3}, DType::BF16);
    Tensor Z_hold = outer_act_->alloc_shape({B, N, cfg.fiber_dim}, DType::BF16);
    Tensor F_hold = outer_act_->alloc_shape({B, N, Ds}, DType::BF16);
    Tensor act_hold = outer_act_->alloc_shape({B, A}, DType::I32);
    b->fill(F_hold, 0.0f);
    Tensor H_init_emb = ag.embedding(init_ids_t, p("node_id_emb")).t;
    Tensor P_init_emb = ag.embedding(init_ids_t, p("base_pos")).t;
    Tensor P_init_u = ag.sphere_proj(ag.constant(P_init_emb), 1e-6f).t;
    Tensor Z_init_emb = ag.embedding(init_ids_t, p("init_z")).t;
    b->copy_d2d(H_hold.ptr, H_init_emb.ptr, H_hold.nbytes());
    b->copy_d2d(P_hold.ptr, P_init_u.ptr, P_hold.nbytes());
    b->copy_d2d(Z_hold.ptr, Z_init_emb.ptr, Z_hold.nbytes());
    b->copy_d2d(act_hold.ptr, def_act_t.ptr, act_hold.nbytes());
    last_bmm_log.clear();

    // v0.4 Stage-C probe hooks (env-gated; no effect on training):
    //   SXPL_SS_DUMP_H=<prefix>            : snapshot carry state (H,P,Z,act) at every chunk boundary (index 0..n_chunks)
    //   SXPL_SS_INIT_STATE=<prefix>, SXPL_SS_INIT_IDX=<k> : start from snapshot k instead of initial embeddings
    const char* ss_init = std::getenv("SXPL_SS_INIT_STATE");
    const char* ss_dump = std::getenv("SXPL_SS_DUMP_H");
    auto ss_write = [&](const std::string& path, const void* dev_ptr, size_t bytes) {
        b->synchronize();
        std::vector<uint8_t> buf(bytes);
        b->copy_d2h(buf.data(), dev_ptr, bytes);
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(buf.data(), 1, bytes, f); std::fclose(f); }
    };
    auto ss_snapshot = [&](int idx) {
        if (!ss_dump || !*ss_dump) return;
        std::string pf(ss_dump);
        ss_write(pf + "_H" + std::to_string(idx) + ".bin", H_hold.ptr, (size_t)B * N * Ds * 2);
        ss_write(pf + "_P" + std::to_string(idx) + ".bin", P_hold.ptr, (size_t)B * N * 3 * 2);
        ss_write(pf + "_Z" + std::to_string(idx) + ".bin", Z_hold.ptr, (size_t)B * N * c.fiber_dim * 2);
        ss_write(pf + "_ach" + std::to_string(idx) + ".bin", act_hold.ptr, (size_t)B * A * 4);
    };
    if (ss_init && *ss_init) {
        const char* ie = std::getenv("SXPL_SS_INIT_IDX");
        int k = ie ? std::atoi(ie) : 0;
        std::string pf(ss_init);
        auto ss_load = [&](const std::string& path, void* dev_ptr, size_t bytes) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::fprintf(stderr, "[SS] missing init file %s (skipped)\n", path.c_str()); return; }
            std::vector<uint8_t> buf(bytes);
            size_t got = std::fread(buf.data(), 1, bytes, f);
            std::fclose(f);
            if (got == bytes) b->copy_h2d(dev_ptr, buf.data(), bytes);
        };
        ss_load(pf + "_H" + std::to_string(k) + ".bin", H_hold.ptr, (size_t)B * N * Ds * 2);
        ss_load(pf + "_P" + std::to_string(k) + ".bin", P_hold.ptr, (size_t)B * N * 3 * 2);
        ss_load(pf + "_Z" + std::to_string(k) + ".bin", Z_hold.ptr, (size_t)B * N * c.fiber_dim * 2);
        ss_load(pf + "_ach" + std::to_string(k) + ".bin", act_hold.ptr, (size_t)B * A * 4);
    }

    size_t mo = outer_act_->mark(), mi = inner_act_->mark();
    for (int cc = 0; cc < in.n_chunks; ++cc) {
        ss_snapshot(cc);
        outer_act_->restore(mo); inner_act_->restore(mi);
        ModelAutograd ag_c; ag_c.init(b, outer_act_.get(), outer_grad_.get()); ag_c.enabled = false;
        ModelAutograd iag_c; iag_c.init(b, inner_act_.get(), outer_grad_.get()); iag_c.enabled = false;
        Tensor tok_c = slice_chunk_3d(in.tokens_i32, cc, B, S, 1);
        EventOut ev = encode_chunk_events(*this, ag_c, tok_c);
        commit_event_carry(); // N5: carry across chunks in relation eval
        Tensor act_buf = inner_act_->alloc_shape({B, A}, DType::I32);
        InnerOut iout = build_inner_chunk(*this, iag_c, H_hold, P_hold, Z_hold, F_hold, ev.ev_msg.t.view({B, S, Ds}),
                                          act_buf, cand_s_t, cand_x_t, *inner_act_, oasp_enabled_cfg, false, nullptr);
        Var mem_K, mem_V;
        if (carm_memory_enabled() && carm_B == B) {
            mem_K = ag_c.constant(Tensor(carm_K, DType::BF16, {B, carm_M, c.d_slp_q}, false));
            mem_V = ag_c.constant(Tensor(carm_V, DType::BF16, {B, carm_M, Ds}, false));
        }
        Var logits = compute_slp_logits(*this, ag_c, Var(H_hold, -1), act_hold,
                                        event_readout(*this, ag_c, ev.v_t),
                                        nullptr, ev.ev_msg.t.view({B, S, Ds}), tok_c, -1, mem_K, mem_V);
        size_t dst_off = (size_t)cc * (size_t)B * (size_t)S * (size_t)V * 2;
        b->copy_d2d((void*)((char*)out_logits.ptr + dst_off), logits.t.ptr, (size_t)B * S * V * 2);
        last_bmm_log.insert(last_bmm_log.end(), ag_c.bmm_log.begin(), ag_c.bmm_log.end());
        last_bmm_log.insert(last_bmm_log.end(), iag_c.bmm_log.begin(), iag_c.bmm_log.end());

        if (cc == 0 && snap_first_chunk) {
            snap_first_chunk->B = B; snap_first_chunk->cur_N = N; snap_first_chunk->A = A;
            snap_first_chunk->K = c.k_neigh(); snap_first_chunk->G = c.n_anchors;
            if (!snap_arena_) {
                snap_arena_ = std::make_unique<Arena>();
                snap_arena_->init(256ULL << 20, b->type() == DeviceType::CPU, b->hip_device_id());
            }
            snap_arena_->reset();
            auto alloc_persist = [&](Tensor src, std::vector<int64_t> shp) {
                Tensor t = snap_arena_->alloc_shape(shp, src.dtype);
                b->copy_d2d(t.ptr, src.ptr, src.nbytes());
                return t;
            };
            // pos_all: full H_old pos (P_hold before update)
            Tensor pos_all_t(P_hold.ptr, DType::BF16, {B, N, 3}, false);
            snap_first_chunk->pos_all = alloc_persist(pos_all_t, {B, N, 3});
            snap_first_chunk->act_idx = alloc_persist(iout.active_idx, {B, A});
            snap_first_chunk->nbr_idx = alloc_persist(iout.nbr_idx, {B, A, c.k_neigh()});
            snap_first_chunk->w_edge = alloc_persist(iout.w_edge, {B * A, c.k_neigh()});
            snap_first_chunk->w_rel = alloc_persist(iout.w_rel, {B * A * c.k_neigh(), 7});
            snap_first_chunk->s_fold = alloc_persist(iout.s_fold, {B * A, c.n_anchors});
            snap_first_chunk->hard_anchor = alloc_persist(iout.hard_anchor, {B * A});
            snap_first_chunk->age_score = alloc_persist(iout.age_score, {B, N});
        }

        b->copy_d2d(H_hold.ptr, iout.H_next.t.ptr, H_hold.nbytes());
        b->copy_d2d(P_hold.ptr, iout.pos_next.t.ptr, P_hold.nbytes());
        b->copy_d2d(Z_hold.ptr, iout.z_next.t.ptr, Z_hold.nbytes());
        if (g3_state_active()) b->copy_d2d(F_hold.ptr, iout.F_next.t.ptr, F_hold.nbytes());
        b->copy_d2d(act_hold.ptr, act_buf.ptr, act_hold.nbytes());
        static const bool g3_stats = (std::getenv("SXPL_G3_STATS") != nullptr);
        if (g3_stats && g3_state_active()) {
            // Probe-only: quantify actual slow/fast bank contribution at each chunk boundary.
            auto hv = b->to_host_vec<float>(H_hold);
            auto fv = b->to_host_vec<float>(F_hold);
            double nh = 0.0, nf = 0.0, ns = 0.0;
            for (size_t i = 0; i < hv.size(); ++i) {
                double h = hv[i], f = fv[i], s = h - f;
                nh += h * h; nf += f * f; ns += s * s;
            }
            nh = std::sqrt(nh); nf = std::sqrt(nf); ns = std::sqrt(ns);
            double frac = nf / (ns + nf + 1e-12);
            printf("[G3STAT] chunk=%d Hnorm=%.6f Snorm=%.6f Fnorm=%.6f F_frac=%.6f\n",
                   cc, nh, ns, nf, frac);
            fflush(stdout);
        }
        if (carm_memory_enabled() && carm_B == B) {
            CarmMem cm = carm_write_chunk(ag_c, *this, mem_K, mem_V, ev.v_t, ev.ev_msg,
                                          1.0f / std::sqrt((float)c.d_slp_q));
            b->copy_d2d(carm_K, cm.K.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
            b->copy_d2d(carm_V, cm.V.t.ptr, (size_t)B * carm_M * Ds * 2);
            if (carm_E && carm_Src) {
                b->copy_d2d(carm_E, cm.K.t.ptr, (size_t)B * carm_M * c.d_slp_q * 2);
                std::vector<uint16_t> src_row((size_t)B * carm_M, ugd_f2bf((float)carm_source_chunk));
                b->copy_h2d(carm_Src, src_row.data(), src_row.size() * 2);
                ++carm_source_chunk;
                carm_tier_archive();
            }
        }
    }
    ss_snapshot(in.n_chunks);
    b->synchronize();
}

void SXPLModel::make_initial_state_tensors(int B, Arena& arena, Tensor& H, Tensor& pos, Tensor& z, Tensor& act_idx, Tensor& F, int N) const {
    int Nn = (N > 0 ? N : cfg.n_base);
    std::vector<int32_t> ids((size_t)B * Nn), act((size_t)B * cfg.active_nodes);
    for (int bb = 0; bb < B; ++bb) {
        for (int i = 0; i < Nn; ++i) ids[(size_t)bb * Nn + i] = i;
        for (int a = 0; a < cfg.active_nodes; ++a) act[(size_t)bb * cfg.active_nodes + a] = a;
    }
    Tensor idt(arena.alloc_shape({B * Nn}, DType::I32)); b->copy_h2d(idt.ptr, ids.data(), ids.size() * 4);
    H = arena.alloc_shape({B, Nn, cfg.state_width}, DType::BF16);
    pos = arena.alloc_shape({B, Nn, 3}, DType::BF16);
    z = arena.alloc_shape({B, Nn, cfg.fiber_dim}, DType::BF16);
    F = arena.alloc_shape({B, Nn, cfg.state_width}, DType::BF16);
    b->fill(F, 0.0f); // G3 fast bank starts at zero
    act_idx = arena.alloc_shape({B, cfg.active_nodes}, DType::I32);
    Tensor pos_raw = arena.alloc_shape({B, Nn, 3}, DType::BF16);
    b->embedding_fwd(Tensor(p("node_id_emb")->w_bf16, DType::BF16, {p("node_id_emb")->shape[0], p("node_id_emb")->shape[1]}), idt, H.view({B * Nn, cfg.state_width}));
    b->embedding_fwd(Tensor(p("base_pos")->w_bf16, DType::BF16, {p("base_pos")->shape[0], p("base_pos")->shape[1]}), idt, pos_raw);
    b->sphere_project(pos_raw, pos, 1e-6f);
    b->embedding_fwd(Tensor(p("init_z")->w_bf16, DType::BF16, {p("init_z")->shape[0], p("init_z")->shape[1]}), idt, z.view({B * Nn, cfg.fiber_dim}));
    b->copy_h2d(act_idx.ptr, act.data(), act.size() * 4);
}

void SXPLModel::infer_chunk(const Tensor& ids_in_BS, Tensor& H_io, Tensor& pos_io, Tensor& z_io, Tensor& act_idx_io, Tensor& F_io,
                            Tensor& logits_out, Arena& scratch_arena, bool commit_state,
                            Tensor nbr_idx_override, Tensor* w_edge_out, Tensor* nbr_idx_out, int active_len,
                            Tensor oracle_ids, Tensor cand_ids) {
    const ModelConfig& c = cfg;
    int B = (int)ids_in_BS.shape[0], S = (int)ids_in_BS.shape[1];
    bool last_only = (active_len > 0);
    int N = (int)H_io.shape[1], V = c.vocab, Ds = c.state_width;
    ensure_cand_pools(N);
    // Local arena mark on caller scratch_arena
    size_t mk = scratch_arena.mark();
    // inner_act and outer share scratch_arena sequentially within NoGrad — inner work_act allocations and outer SLP coexist until end of call, restored at return
    ModelAutograd ag; ag.init(b, &scratch_arena, &scratch_arena); ag.enabled = false;
    ModelAutograd iag; iag.init(b, &scratch_arena, &scratch_arena); iag.enabled = false;
    Tensor cand_s_t(cand_s_dev_, DType::I32, {N, 64}, false);
    Tensor cand_x_t(cand_x_dev_, DType::I32, {N, 48}, false);
    bool has_F = F_io.valid() && F_io.numel() == (int64_t)B * N * Ds;

    // Event Encoder + inner chunk must see all S events (attn_ns softmax spans S tokens).
    EventOut ev = encode_chunk_events(*this, ag, ids_in_BS.view({B, S}));
    // Incremental decode fast path: build_inner_chunk's outputs are consumed ONLY through
    // w_edge_out / nbr_idx_out (diagnostic probes); H/pos/z/F/act are passed by reference and
    // never mutated inside. When both outs are unused (all decode/eval paths), skipping it is
    // strictly bitwise equivalent and removes the single heaviest redundant per-token recompute.
    // commit_state=true (chunk commit) still requires iout to advance H/pos/z/F/act.
    static const bool inc_decode = []() {
        const char* e = std::getenv("SXPL_INC_DECODE"); return !(e && std::atoi(e) == 0);
    }();
    InnerOut iout{};
    Tensor act_buf;
    if (!inc_decode || commit_state || (w_edge_out && w_edge_out->valid()) || (nbr_idx_out && nbr_idx_out->valid())) {
        act_buf = scratch_arena.alloc_shape({B, c.active_nodes}, DType::I32);
        Tensor F_zero;
        if (!has_F) {
            F_zero = scratch_arena.alloc_shape({B, N, Ds}, DType::BF16);
            b->fill(F_zero, 0.0f);
        }
        Tensor F_in = has_F ? F_io.view({B, N, Ds}) : F_zero;
        iout = build_inner_chunk(*this, iag, H_io.view({B, N, Ds}), pos_io.view({B, N, 3}), z_io.view({B, N, 4}), F_in,
                                          ev.ev_msg.t.view({B, S, Ds}), act_buf, cand_s_t, cand_x_t, scratch_arena, oasp_enabled_cfg, false,
                                          nullptr, Tensor(), nullptr, nbr_idx_override);
        if (w_edge_out) b->copy_d2d(w_edge_out->ptr, iout.w_edge.ptr, w_edge_out->nbytes());
        if (nbr_idx_out) b->copy_d2d(nbr_idx_out->ptr, iout.nbr_idx.ptr, nbr_idx_out->nbytes());
    }
    Var v_att = event_readout(*this, ag, ev.v_t);
    Var v_slp = v_att;
    Var ev_msg_slp = ev.ev_msg.t.view({B, S, Ds});
    int64_t last_pos = std::max<int64_t>(0, std::min<int64_t>(S - 1, (int64_t)active_len - 1));
    if (last_only) {
        // N7: SLP body is strictly per-token (softmax over A nodes, never over S), so only the
        // final token's [B,1,C_ev] slice is needed; this cuts SLP + tied LM-head GEMM by S times.
        int64_t C_ev = ev.v_t.t.shape[2];
        // R7-FIX: active_len is the number of real tokens in the chunk; the last active
        // position is active_len-1, NOT S-1. Hardcoding S-1 made every partial last chunk
        // (prompt length not a multiple of S=32) read the padding row (id=1 <pad>).
        Tensor last = scratch_arena.alloc_shape({B, 1, C_ev}, DType::BF16);
        size_t row_bytes = (size_t)C_ev * 2;
        for (int64_t bi = 0; bi < B; ++bi) {
            size_t off = (size_t)(bi * S + last_pos) * row_bytes;
            b->copy_d2d((char*)last.ptr + bi * row_bytes, (const char*)v_att.t.ptr + off, row_bytes);
        }
        v_slp = ag.constant(last);
        // R7-COND: same-chunk causal event residual must use the identical last active token.
        Tensor last_ev = scratch_arena.alloc_shape({B, 1, Ds}, DType::BF16);
        size_t ev_bytes = (size_t)Ds * 2;
        for (int64_t bi = 0; bi < B; ++bi) {
            size_t off = (size_t)(bi * S + last_pos) * ev_bytes;
            b->copy_d2d((char*)last_ev.ptr + bi * ev_bytes, (const char*)ev.ev_msg.t.ptr + off, ev_bytes);
        }
        ev_msg_slp = ag.constant(last_ev);
    }
    // CARM-X C2: read M_{c-1} for prediction; write M_c only when committing this chunk.
    Var mem_K, mem_V;
    if (carm_memory_enabled() && carm_B == B) {
        mem_K = ag.constant(Tensor(carm_K, DType::BF16, {B, carm_M, cfg.d_slp_q}, false));
        mem_V = ag.constant(Tensor(carm_V, DType::BF16, {B, carm_M, Ds}, false));
    }
    Tensor oracle_c;
    if (oracle_ids.valid() && oracle_ids.numel() >= (int64_t)B * S) {
        if (last_only) {
            oracle_c = scratch_arena.alloc_shape({B, 1}, DType::I32);
            std::vector<int32_t> pick(B);
            auto host_oid = b->to_host_vec<int32_t>(oracle_ids.view({B, S}));
            for (int64_t bi = 0; bi < B; ++bi) pick[(size_t)bi] = host_oid.empty() ? -1 : host_oid[(size_t)(bi * S + last_pos)];
            b->copy_h2d(oracle_c.ptr, pick.data(), (size_t)B * 4);
        } else {
            oracle_c = oracle_ids.view({B, S});
        }
    }
    Var logits = compute_slp_logits(*this, ag, Var(H_io.view({B, N, Ds}), -1), act_idx_io, v_slp,
                                    nullptr, ev_msg_slp, ids_in_BS.view({B, S}),
                                    last_only ? last_pos : -1, mem_K, mem_V, oracle_c, cand_ids);
    if (commit_state && carm_memory_enabled() && carm_B == B) {
        CarmMem cm = carm_write_chunk(ag, *this, mem_K, mem_V, ev.v_t, ev.ev_msg,
                                      1.0f / std::sqrt((float)cfg.d_slp_q));
        b->copy_d2d(carm_K, cm.K.t.ptr, (size_t)B * carm_M * cfg.d_slp_q * 2);
        b->copy_d2d(carm_V, cm.V.t.ptr, (size_t)B * carm_M * Ds * 2);
        if (carm_E && carm_Src) {
            b->copy_d2d(carm_E, cm.K.t.ptr, (size_t)B * carm_M * cfg.d_slp_q * 2);
            std::vector<uint16_t> src_row((size_t)B * carm_M, ugd_f2bf((float)carm_source_chunk));
            b->copy_h2d(carm_Src, src_row.data(), src_row.size() * 2);
            ++carm_source_chunk;
            carm_tier_archive();
        }
    }
    b->copy_d2d(logits_out.ptr, logits.t.ptr, logits_out.nbytes());
    if (commit_state) {
        b->copy_d2d(H_io.ptr, iout.H_next.t.ptr, H_io.nbytes());
        b->copy_d2d(pos_io.ptr, iout.pos_next.t.ptr, pos_io.nbytes());
        b->copy_d2d(z_io.ptr, iout.z_next.t.ptr, z_io.nbytes());
        if (has_F && g3_state_active()) b->copy_d2d(F_io.ptr, iout.F_next.t.ptr, F_io.nbytes());
        b->copy_d2d(act_idx_io.ptr, act_buf.ptr, act_idx_io.nbytes());
        static const bool g3_stats_inf = (std::getenv("SXPL_G3_STATS") != nullptr);
        if (g3_stats_inf && has_F && g3_state_active()) {
            auto hv = b->to_host_vec<float>(H_io);
            auto fv = b->to_host_vec<float>(F_io);
            double nh = 0.0, nf = 0.0, ns = 0.0;
            for (size_t i = 0; i < hv.size(); ++i) {
                double h = hv[i], f = fv[i], s = h - f;
                nh += h * h; nf += f * f; ns += s * s;
            }
            nh = std::sqrt(nh); nf = std::sqrt(nf); ns = std::sqrt(ns);
            printf("[G3STAT] infer chunk Hnorm=%.6f Snorm=%.6f Fnorm=%.6f F_frac=%.6f\n", nh, ns, nf, nf / (ns + nf + 1e-12));
            fflush(stdout);
        }
    }
    b->synchronize();
    scratch_arena.restore(mk);
}

void SXPLModel::save_manifold_snapshot_json(const StepInputs& in, const std::string& json_path) {
    ManifoldSnapshot snap{};
    // Allocate out_logits for chunk 0 only via forward_logits_only with in.n_chunks (small B*S*V) or just run 1 chunk
    StepInputs in1 = in; in1.n_chunks = 1;
    Tensor lg(nullptr, DType::BF16, {(int64_t)in.B * cfg.chunk_size, cfg.vocab}, false);
    lg.ptr = b->malloc_raw(lg.nbytes());
    forward_logits_only(in1, lg, &snap);
    b->free_raw(lg.ptr);

    auto pos_v = b->to_host_vec<float>(snap.pos_all);
    auto act_v = b->to_host_vec<int32_t>(snap.act_idx);
    auto nbr_v = b->to_host_vec<int32_t>(snap.nbr_idx);
    auto we_v = b->to_host_vec<float>(snap.w_edge);
    auto wr_v = b->to_host_vec<float>(snap.w_rel);
    auto sf_v = b->to_host_vec<float>(snap.s_fold);
    auto ha_v = b->to_host_vec<int32_t>(snap.hard_anchor);
    auto age_v = b->to_host_vec<float>(snap.age_score);

    int B = snap.B, N = snap.cur_N, A = snap.A, K = snap.K, G = snap.G;
    int k_g = cfg.k_geom, k_s = cfg.k_struct;
    std::ofstream f(json_path);
    f << "{\n";
    f << "  \"model\": \"SXPL-4D non-Transformer manifold model (real forward tensors)\",\n";
    f << "  \"B\": " << B << ", \"N\": " << N << ", \"A_active\": " << A << ", \"K_neighbors\": " << K << ", \"n_anchors\": " << G << ",\n";
    f << "  \"k_geom\": " << k_g << ", \"k_struct\": " << k_s << ", \"k_cross\": " << cfg.k_cross << ",\n";
    // Only dump batch 0 manifold for clear visualization
    f << "  \"positions_xyz\": [";
    for (int i = 0; i < N; ++i) {
        if (i) f << ",";
        int base = i * 3;
        f << "[" << std::fixed << std::setprecision(5) << pos_v[base] << "," << pos_v[base+1] << "," << pos_v[base+2] << "]";
    }
    f << "],\n";
    // Compute active set lookup
    std::set<int> act_set;
    f << "  \"active_indices\": [";
    for (int a = 0; a < A; ++a) { if (a) f << ","; f << act_v[a]; act_set.insert(act_v[a]); }
    f << "],\n";
    f << "  \"node_state\": ["; // 0=dormant, 1=active, 2=structural(neighbor only)
    // Determine which nodes are referenced as neighbors
    std::vector<char> is_nbr(N, 0);
    for (int a = 0; a < A; ++a) for (int k = 0; k < K; ++k) { int nb = nbr_v[a * K + k]; if (nb >= 0 && nb < N) is_nbr[nb] = 1; }
    for (int i = 0; i < N; ++i) {
        if (i) f << ",";
        f << (act_set.count(i) ? 1 : (is_nbr[i] ? 2 : 0));
    }
    f << "],\n";
    // Fold anchor assignment for nodes
    f << "  \"fold_group\": [";
    std::vector<int> node_grp(N, -1);
    for (int a = 0; a < A; ++a) {
        int gid = act_v[a];
        if (gid >= 0 && gid < N && node_grp[gid] < 0) node_grp[gid] = ha_v[a];
    }
    for (int i = 0; i < N; ++i) { if (i) f << ","; f << node_grp[i]; }
    f << "],\n";
    // Edges from active nodes to neighbors, classified G / S / X with weights and relation logits
    f << "  \"edges\": [\n";
    bool first = true;
    for (int a = 0; a < A; ++a) {
        int src = act_v[a];
        for (int k = 0; k < K; ++k) {
            int dst = nbr_v[a * K + k];
            if (dst < 0 || dst >= N) continue;
            const char* kind = (k < k_g) ? "G" : ((k < k_g + k_s) ? "S" : "X");
            if (!first) f << ",\n";
            first = false;
            f << "    {\"src\": " << src << ", \"dst\": " << dst << ", \"kind\": \"" << kind << "\", \"w_edge\": "
              << std::setprecision(4) << we_v[a * K + k] << ", \"rel\": [";
            int rb = (a * K + k) * 7;
            for (int r = 0; r < 7; ++r) { if (r) f << ","; f << wr_v[rb + r]; }
            f << "]}";
        }
    }
    f << "\n  ],\n";
    f << "  \"age_scores\": [";
    for (int i = 0; i < N; ++i) { if (i) f << ","; f << std::setprecision(4) << age_v[i]; }
    f << "]\n}\n";
}

} // namespace sxpl

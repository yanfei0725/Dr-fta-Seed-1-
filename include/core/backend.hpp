#pragma once
#include "core/tensor.hpp"
#include "core/memory.hpp"
#include <string>
#include <vector>
#include <cstring>
#include <stdexcept>

namespace sxpl {

enum class DeviceType { CPU = 0, HIP = 1, CUDA = 2 };

// Unified compute backend. Virtual calls only happen at operator boundary (never in node inner loops).
class Backend {
public:
    virtual ~Backend() = default;
    virtual DeviceType type() const = 0;
    virtual std::string name() const = 0;
    virtual void synchronize() = 0;
    virtual int hip_device_id() const { return -1; }

    // Raw memory
    virtual void* malloc_raw(size_t bytes) = 0;
    virtual void free_raw(void* p) = 0;
    virtual void memset_raw(void* p, int value, size_t bytes) = 0;
    virtual void copy_h2d(void* dst_dev, const void* src_host, size_t bytes) = 0;
    virtual void copy_d2h(void* dst_host, const void* src_dev, size_t bytes) = 0;
    virtual void copy_d2d(void* dst_dev, const void* src_dev, size_t bytes) = 0;
    virtual void copy_h2h(void* dst, const void* src, size_t bytes) = 0;
    virtual float free_mem_mb() = 0;
    virtual float total_mem_mb() = 0;

    // Convenience host roundtrips for tests & logs
    template <typename T>
    std::vector<T> to_host_vec(Tensor t) {
        std::vector<T> h((size_t)t.numel());
        if (t.dtype == DType::BF16 && sizeof(T) == 4) {
            std::vector<uint16_t> raw((size_t)t.numel());
            if (t.is_cpu || type() == DeviceType::CPU) std::memcpy(raw.data(), t.ptr, raw.size() * 2);
            else copy_d2h(raw.data(), t.ptr, raw.size() * 2);
            for (size_t i = 0; i < raw.size(); ++i) {
                uint32_t bits = ((uint32_t)raw[i]) << 16;
                float f; std::memcpy(&f, &bits, 4); h[i] = (T)f;
            }
        } else if (t.is_cpu || type() == DeviceType::CPU) {
            std::memcpy(h.data(), t.ptr, h.size() * sizeof(T));
        } else {
            copy_d2h(h.data(), t.ptr, h.size() * sizeof(T));
        }
        return h;
    }
    void upload_f32_to_bf16(Tensor dst_bf16, const float* src_host) {
        std::vector<uint16_t> tmp((size_t)dst_bf16.numel());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f32_to_bf16_bits(src_host[i]);
        if (dst_bf16.is_cpu || type() == DeviceType::CPU) std::memcpy(dst_bf16.ptr, tmp.data(), tmp.size() * 2);
        else copy_h2d(dst_bf16.ptr, tmp.data(), tmp.size() * 2);
    }
    void upload_f32(Tensor dst_f32, const float* src_host) {
        if (dst_f32.is_cpu || type() == DeviceType::CPU) std::memcpy(dst_f32.ptr, src_host, (size_t)dst_f32.numel() * 4);
        else copy_h2d(dst_f32.ptr, src_host, (size_t)dst_f32.numel() * 4);
    }
    void upload_i32(Tensor dst_i32, const int32_t* src_host) {
        if (dst_i32.is_cpu || type() == DeviceType::CPU) std::memcpy(dst_i32.ptr, src_host, (size_t)dst_i32.numel() * 4);
        else copy_h2d(dst_i32.ptr, src_host, (size_t)dst_i32.numel() * 4);
    }

    static uint16_t f32_to_bf16_bits(float f) {
        uint32_t u; std::memcpy(&u, &f, 4);
        uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
        u += rounding_bias;
        return (uint16_t)(u >> 16);
    }
    static float bf16_bits_to_f32(uint16_t b) {
        uint32_t u = ((uint32_t)b) << 16;
        float f; std::memcpy(&f, &u, 4);
        return f;
    }

    virtual void scatter_cols(Tensor src, Tensor dst, int64_t dst_stride, int64_t dst_off) = 0;
    virtual void reciprocal(Tensor x, Tensor y) = 0;

    // Weight conversion
    virtual void weights_f32_to_bf16(TensorPool& pool) = 0;
    virtual void zero_grads(TensorPool& pool) = 0;
    virtual void cast_f32_to_bf16(Tensor src_f32, Tensor dst_bf16) = 0;
    virtual void cast_bf16_to_f32(Tensor src_bf16, Tensor dst_f32) = 0;
    virtual void accum_bf16_to_f32(Tensor src_bf16, Tensor dst_f32) = 0; // dst_f32 += src_bf16

    // Elementwise / reductions (support BF16 or F32 consistently)
    virtual void zero(Tensor t) = 0;
    virtual void fill(Tensor t, float v) = 0;
    virtual void add(Tensor a, Tensor b, Tensor out) = 0;            // out = a + b
    virtual void add_(Tensor a, Tensor b) = 0;                        // a += b
    virtual void sub(Tensor a, Tensor b, Tensor out) = 0;             // out = a - b
    virtual void mul(Tensor a, Tensor b, Tensor out) = 0;             // out = a * b
    virtual void scale(Tensor a, float s, Tensor out) = 0;            // out = a * s
    virtual void add_bias(Tensor x, Tensor b, Tensor y) = 0;          // x [M,N], b [N] -> y [M,N]
    virtual void bias_bwd_accum(Tensor dy, Tensor db_f32) = 0;        // db += sum_rows(dy)
    virtual void sum_cols(Tensor x, Tensor out) = 0;                  // x [M,N] -> out [M] (same dtype as x)
    virtual void mul_rows(Tensor a, Tensor b_vec, Tensor out) = 0;    // a [M,N], b [M] -> out [M,N]
    virtual void mul_cols(Tensor a, Tensor b_vec, Tensor out) = 0;    // a [M,N], b [N] -> out [M,N]
    virtual void sigmoid(Tensor x, Tensor y) = 0;
    virtual void sigmoid_bwd(Tensor dy, Tensor y, Tensor dx) = 0;
    virtual void silu(Tensor x, Tensor y) = 0;
    virtual void silu_bwd(Tensor dy, Tensor x, Tensor dx) = 0;
    virtual void softmax_rows(Tensor x, Tensor y) = 0;                // x [M,N]
    virtual void softmax_bwd(Tensor dy, Tensor y, Tensor dx) = 0;
    virtual void concat_last(const std::vector<Tensor>& xs, Tensor out) = 0;
    virtual void concat_last_bwd(Tensor dy, std::vector<Tensor>& dxs) = 0;
    virtual void split_rows_copy(Tensor src_2d, int64_t src_row_stride_cols, int64_t src_col_offset, Tensor dst_contig) = 0;

    // RMSNorm (2D [M, N])
    virtual void rmsnorm(Tensor x, Tensor w_f32, Tensor y, Tensor rstd_f32, float eps) = 0;
    virtual void rmsnorm_bwd(Tensor dy, Tensor x, Tensor w_f32, Tensor rstd_f32, Tensor dx, Tensor dw_f32_accum) = 0;

    // Grouped Chebyshev rational R(x) K=4, denominator in FP32 with softplus + den_floor, input u/sqrt(1+u^2)
    // a_g, b_g shapes [G,5] F32; gamma, shift shapes [C] F32; u,out BF16 [M,C]
    virtual void rational_fwd(Tensor u, Tensor a_g, Tensor b_g, Tensor gamma, Tensor shift, Tensor out, float den_floor) = 0;
    virtual void rational_bwd(Tensor dout, Tensor u, Tensor a_g, Tensor b_g, Tensor gamma, Tensor shift,
                              Tensor du, Tensor da_g_f32, Tensor db_g_f32, Tensor dgamma_f32, Tensor dshift_f32,
                              float den_floor) = 0;

    // E1 DAR: differentiable sparse-routing credit-assignment loss.
    // p, util: BF16 [B,N]; target_p2 = 1/A. Writes scalar F32 loss and dL/dp BF16 [B,N].
    virtual void dar_route_loss(Tensor p, Tensor util, float lam_util, float lam_cov, float lam_budget,
                                float target_p2, Tensor loss_f32_out, Tensor dp_out) = 0;

    // Linear layers (PyTorch convention: W shape [out_N, in_K])
    // forward Y[M,N] = X[M,K] * W[N,K]^T  (BF16 tensor-core GEMM)
    virtual void linear_fwd(Tensor x, Tensor w, Tensor y) = 0;
    virtual void linear_dgrad(Tensor dy, Tensor w, Tensor dx) = 0;              // dX = dY * W
    virtual void linear_wgrad_accum(Tensor dy, Tensor x, Tensor dw_f32) = 0;    // dW += dY^T * X (FP32 accum)
    // Fast BF16 tensor-core GEMM (FP32 internal accumulate) writing BF16 block then adding into FP32 master grad.
    // Avoids slow generic Tensile fallback for BF16-input + FP32-C output on ROCm Windows. Default = exact FP32 path.
    virtual void linear_wgrad_accum_fast(Tensor dy, Tensor x, Tensor dw_f32) { linear_wgrad_accum(dy, x, dw_f32); }
    // Batched matrix ops (batched per sequence-chunk over A manifold nodes - NEVER token-token!)
    virtual void bmm_nt(Tensor a, Tensor b, Tensor out) = 0;   // a [B,M,K], b [B,N,K] -> out [B,M,N] = a * b^T
    virtual void bmm_nn(Tensor a, Tensor b, Tensor out) = 0;   // a [B,M,K], b [B,K,N] -> out [B,M,N] = a * b
    virtual void bmm_tn(Tensor a, Tensor b, Tensor out) = 0;   // a [B,K,M], b [B,K,N] -> out [B,M,N] = a^T * b

    // Token embedding + tied LM head loss
    virtual void embedding_fwd(Tensor w_bf16, Tensor ids_i32, Tensor out) = 0; // out [M, D]
    virtual void embedding_bwd_accum(Tensor d_emb, Tensor ids_i32, Tensor dw_f32) = 0;
    // CE loss over logits [M,V], targets [M] (-1 = ignore), returns total summed loss in loss_out_f32[0],
    // writes dlogits = (softmax - onehot)*inv_count (ignores set to 0), pred_i32 [M] top-1 argmax
    virtual void ce_loss_and_dlogits(Tensor logits, Tensor targets_i32, Tensor pred_i32, Tensor loss_sum_f32,
                                     Tensor dlogits, float inv_count) = 0;

    // Causal depthwise conv1d along sequence: x [B,T,C], kw [C,K_w], bias [C], dil; causal tap j reads t - (K_w-1-j)*dil
    virtual void dwconv_causal_fwd(Tensor x, Tensor kw, Tensor bias, Tensor out, int dil) = 0;
    virtual void dwconv_causal_bwd(Tensor dy, Tensor x, Tensor kw, Tensor dx, Tensor dkw_f32, Tensor db_f32, int dil) = 0;

    // Exact causal linear recurrence (parallel over batch & state dim, coalesced t loop):
    // m_t = lam_t * m_{t-1} + (1 - lam_t) * u_t, initial m_{-1} = 0. Inputs BF16 [B,T,D].
    virtual void causal_scan_fwd(Tensor lam, Tensor u, Tensor m_out) = 0;
    virtual void causal_scan_bwd(Tensor d_m, Tensor lam, Tensor u, Tensor m_out, Tensor d_lam, Tensor d_u) = 0;

    // FCPE closed-sphere normalization & anchor soft/hard assignment (BF16 activations, FP32 math inside)
    virtual void sphere_project(Tensor x_tilde_bf16, Tensor x_hat_bf16, float eps) = 0;
    virtual void sphere_project_bwd(Tensor dx_hat_bf16, Tensor x_tilde_bf16, Tensor dx_tilde_bf16, float eps) = 0;
    // S_fold BF16 [B*N, G_anchor] from softmax(-tau*||x_hat-anchor||^2); hard_anchor i32 [B*N] (optional non-null)
    virtual void anchor_soft_assign(Tensor x_hat_bf16, Tensor anchors_f32, Tensor s_fold_bf16, float tau, Tensor* hard_anchor_i32_or_null) = 0;
    virtual void anchor_soft_assign_bwd(Tensor d_s_fold_bf16, Tensor s_fold_bf16, Tensor x_hat_bf16, Tensor anchors_f32,
                                        Tensor dx_hat_bf16, Tensor danchors_f32_accum, float tau) = 0;

    // E4 CFD: counterfactual dependency margin loss on logits [B*S,V], targets [B*S].
    virtual void pair_cfd_loss(Tensor logits, Tensor targets, int P_half, int S, int slot, float margin, float gscale,
                               Tensor loss_f32_out, Tensor dlogits) = 0;
    // R2-CSMPS: per-pair answer slots; L_cf on answer logits + L_sens on answer-position SLP readout r_t
    virtual void pair_cf_sens_loss(Tensor logits, Tensor rt, Tensor targets, Tensor pair_slots,
                                   int P_half, int S, int V, int Ds, float margin, float delta,
                                   float gscale_cf, float gscale_sens, Tensor loss_f32_out,
                                   Tensor dlogits, Tensor dr) = 0;

    // E3 conditional stability: overflow-only penalty L = mean_b max(0, ||H_b||_2 - r_max)^2.
    virtual void stable_overflow(Tensor H_bf16, Tensor loss_f32_out, Tensor factor_f32_out, float r_max) = 0;
    virtual void stable_overflow_bwd(Tensor H_bf16, Tensor factor_f32_out, Tensor dH_bf16, float gscale) = 0;

    // E2 D-AST differentiable candidate-edge soft aggregation over S/X pools (forward unchanged hard top-k).
    // es [B,N,32], xq [B,N,64], h_all [B,N,Ds], act_idx [B,A], cand_s [N,cs_w], cand_x [N,cx_w]
    virtual void ast_dast_soft_agg(Tensor es, Tensor xq, Tensor h_all, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                                   float tau, Tensor m_soft_out) = 0;
    virtual void ast_dast_soft_agg_bwd(Tensor grad_m, Tensor es, Tensor xq, Tensor h_all, Tensor act_idx,
                                       Tensor cand_s, Tensor cand_x, float tau, Tensor des32, Tensor dxq32) = 0;

    // AST discrete neighbor selection on active nodes -> nbr_idx [B,A,K] i32 (global node ids in 0..N-1)
    // G: k_g nearest on sphere by chord dist; S: k_s top from cand_s by es dot; X: k_x top from cand_x by xq dot
    virtual void ast_select_neighbors(Tensor pos_all_bf16, Tensor es_all_bf16, Tensor xq_all_bf16, Tensor act_idx_i32,
                                      Tensor cand_s_i32, Tensor cand_x_i32, int k_g, int k_s, int k_x,
                                      Tensor nbr_idx_i32) = 0;
    // AST continuous 16-d edge features given fixed nbr_idx: edge_feat [B*A*K, 16] BF16
    virtual void ast_edge_feat(Tensor nbr_idx_i32, Tensor act_idx_i32, Tensor pos_all_bf16, Tensor z_all_bf16,
                               Tensor es_all_bf16, Tensor xq_all_bf16, int k_g, int k_s, Tensor edge_feat) = 0;
    virtual void ast_edge_feat_bwd(Tensor d_edge_feat, Tensor nbr_idx_i32, Tensor act_idx_i32, Tensor pos_all_bf16,
                                   Tensor z_all_bf16, Tensor es_all_bf16, Tensor xq_all_bf16,
                                   Tensor rev_off_i32, Tensor rev_edges_i32, int n_nodes, int k_g, int k_s,
                                   Tensor dpos_all_f32, Tensor dz_all_f32, Tensor des_all_f32, Tensor dxq_all_f32) = 0;

    // Build reverse CSR for active neighbor graph so scatter-back needs zero float atomics.
    // nbr_idx [B,A,K] (global src id in 0..N-1). Outputs rev_off [B*(N+1)] i32 and rev_edges [B*A*K] i32 (flat edge id b*A*K + a*K + k).
    virtual void ast_build_reverse_csr(Tensor nbr_idx_i32, int n_nodes, Tensor rev_off_i32, Tensor rev_edges_i32) = 0;

    // v0.3 G1: per-edge discrete curvature proxy c_e in [-1,1], BF16 [B*A*K]. Constant (no gradient path).
    virtual void ast_edge_curv(Tensor /*pos_all_bf16*/, Tensor /*act_idx_i32*/, Tensor /*nbr_idx_i32*/, Tensor /*out_bf16*/) {
        throw std::runtime_error("ast_edge_curv not implemented on this backend");
    }

    // v0.3 FFE Stage-A fused propagation kernels (exact-math replacements for elementwise op chains)
    // gate_residual: out = h + s * sigmoid(trpre) * (mr + rw * rdn); h,mr,rdn,out [M,D], trpre [M,1]
    virtual void gate_residual_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, float, float) {
        throw std::runtime_error("gate_residual_fwd not implemented on this backend");
    }
    virtual void gate_residual_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float) {
        throw std::runtime_error("gate_residual_bwd not implemented on this backend");
    }
    // delta_lerp: out = h_old + sigmoid(pre) * (h_k - h_old)
    virtual void delta_lerp_fwd(Tensor, Tensor, Tensor, Tensor) {
        throw std::runtime_error("delta_lerp_fwd not implemented on this backend");
    }
    virtual void delta_lerp_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        throw std::runtime_error("delta_lerp_bwd not implemented on this backend");
    }
    // v0.4 G1 fused curvature add: out[e,d] = x[e,d] + curv[e] * w[d]   (curv [E], w [D], x/out [E,D], all BF16)
    virtual void curv_add_fwd(Tensor /*curv*/, Tensor /*w*/, Tensor /*x*/, Tensor /*out*/) {
        throw std::runtime_error("curv_add_fwd not implemented on this backend");
    }
    // dw_acc [D] F32: dw_acc[d] += sum_e curv[e] * dout[e,d]
    virtual void curv_add_bwd(Tensor /*dout*/, Tensor /*curv*/, Tensor /*dw_acc*/) {
        throw std::runtime_error("curv_add_bwd not implemented on this backend");
    }
    // v0.4 G3 Fast/Slow dual-bank state update (fused).
    // S_old,F_old,h_k,pre,outS,outF [M,D] BF16; v_split,a_slow,a_fast [D] F32 master params.
    virtual void dual_update_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        throw std::runtime_error("dual_update_fwd not implemented on this backend");
    }
    // gS,gF,S_old,F_old,h_k,pre -> dS,dF,dhk,dpre [M,D] BF16; dw_v,dw_as,dw_af [D] F32 accumulate (+=).
    virtual void dual_update_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                                 Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        throw std::runtime_error("dual_update_bwd not implemented on this backend");
    }

    // AST relation-modulated neighbor aggregation into 3 bucket sums:
    // h_all [B,N,Ds] BF16; nbr_idx [B,A,K]; w_edge [B,A,K]; w_rel_flat [B*A*K, 7]; d_rel [7, Ds] -> out agg_cat [B*A, 3*Ds] (buckets G,S,X)
    virtual void ast_agg_fwd(Tensor h_all, Tensor nbr_idx_i32, Tensor w_edge, Tensor w_rel_flat, Tensor d_rel, Tensor agg_cat, int k_g, int k_s) = 0;
    // Backward: dm_scaled = w_edge * dagg_bucket scattered per edge; computes dh_all (via rev CSR), dw_edge, dw_rel_flat, dd_rel
    virtual void ast_agg_bwd(Tensor dagg_cat, Tensor h_all, Tensor nbr_idx_i32, Tensor w_edge, Tensor w_rel_flat, Tensor d_rel,
                             Tensor rev_off_i32, Tensor rev_edges_i32, int n_nodes, int k_g, int k_s,
                             Tensor dh_all_f32, Tensor dw_edge, Tensor dw_rel_flat, Tensor dd_rel_f32) = 0;

    // AGE state scheduling: scores [B, N] BF16 -> active_idx_out [B, A] i32 (distinct node ids per batch, fixed A capacity)
    virtual void age_select_active(Tensor scores, int A, Tensor active_idx_i32) = 0;
    // Gather/scatter on BF16 tensors: full [B,N,Ds], idx [B,M] i32, out/vals [B,M,Ds] BF16
    virtual void gather_nodes(Tensor full, Tensor idx_i32, Tensor out) = 0;
    virtual void scatter_set_nodes(Tensor full, Tensor idx_i32, Tensor vals) = 0; // full[idx[b,m]] = vals[b,m] (idx distinct per b)

    // Doc 10.3 named structural interface (implemented via backend kernels, cross-backend callable)
    virtual void rational_sxpl(Tensor input, Tensor ast, Tensor overlap, Tensor output) = 0;
    virtual void folding_map(Tensor coordinates, Tensor latent, Tensor folded) = 0;
    virtual void overlap_reduce(Tensor states, Tensor groups, Tensor output) = 0;
    virtual void propagate(Tensor states, Tensor topology, Tensor output) = 0;
};

class BackendFactory {
public:
    static Backend* create(DeviceType type);
};

} // namespace sxpl

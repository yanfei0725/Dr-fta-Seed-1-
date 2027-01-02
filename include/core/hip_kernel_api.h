#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" {
// Host-side dispatch counters (defined in backends/hip/hip_backend.cpp): kernel launchers + GEMM calls.
long long sxpl_klaunch_total();
void sxpl_klaunch_reset();
long long sxpl_gemm_total();
void sxpl_gemm_reset();

void sxpl_launch_scatter_cols(const uint16_t* src, uint16_t* dst, int64_t M, int64_t src_w, int64_t dst_stride, int64_t dst_off, hipStream_t st);
void sxpl_launch_reciprocal(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st);

// reduction / basic
void sxpl_launch_fill(void* p, float v, int64_t n, int dt, hipStream_t st);
void sxpl_launch_cast_f32_bf16(const float* x, uint16_t* y, int64_t n, hipStream_t st);
void sxpl_launch_cast_bf16_f32(const uint16_t* x, float* y, int64_t n, hipStream_t st);
void sxpl_launch_accum_bf16_f32(const uint16_t* x, float* y, int64_t n, hipStream_t st);
void sxpl_launch_add(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st);
void sxpl_launch_add_(void* a, const void* b, int64_t n, int dt, hipStream_t st);
void sxpl_launch_sub(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st);
void sxpl_launch_mul(const void* a, const void* b, void* out, int64_t n, int dt, hipStream_t st);
void sxpl_launch_scale(const void* a, float s, void* out, int64_t n, int dt, hipStream_t st);
void sxpl_launch_add_bias(const uint16_t* x, const float* b, uint16_t* y, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_broadcast_rows(const uint16_t* src, uint16_t* dst, int64_t B, int64_t M, int64_t cols, hipStream_t st);
void sxpl_launch_broadcast_rows_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t M, int64_t cols, hipStream_t st);
void sxpl_launch_broadcast_param_bwd(const uint16_t* dy, float* dw, int64_t rows, int64_t cols, hipStream_t st);
void sxpl_launch_broadcast_col_scalar(const uint16_t* src, uint16_t* dst, int64_t B, int64_t cols, hipStream_t st);
void sxpl_launch_broadcast_col_scalar_bwd(const uint16_t* dy, float* dx, int64_t B, int64_t cols, hipStream_t st);
void sxpl_launch_slot_surprise(const uint16_t* p, uint16_t* s, int64_t B, int64_t M, hipStream_t st);
void sxpl_launch_slot_surprise_bwd(const uint16_t* ds, const uint16_t* p, uint16_t* dp, int64_t B, int64_t M, hipStream_t st);
void sxpl_launch_scalar_to_matrix(const uint16_t* src, uint16_t* dst, int64_t n, hipStream_t st);
void sxpl_launch_scalar_to_matrix_bwd(const uint16_t* dy, float* dx, int64_t n, hipStream_t st);
void sxpl_launch_versor_rotate(const uint16_t* v_in, const uint16_t* q_bf, uint16_t* v_out, int64_t n3, hipStream_t st);
void sxpl_launch_versor_rotate_bwd(const uint16_t* v_in, const uint16_t* dy, const uint16_t* q_bf,
                                   uint16_t* dv, float* dq, int64_t n3, hipStream_t st);
void sxpl_launch_bias_bwd(const uint16_t* dy, float* db, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_add_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, hipStream_t st);
void sxpl_launch_sum_cols(const uint16_t* x, uint16_t* out, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_mul_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_mul_cols(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_sigmoid(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st);
void sxpl_launch_sigmoid_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t n, hipStream_t st);
void sxpl_launch_silu(const uint16_t* x, uint16_t* y, int64_t n, hipStream_t st);
void sxpl_launch_silu_bwd(const uint16_t* dy, const uint16_t* x, uint16_t* dx, int64_t n, hipStream_t st);
void sxpl_launch_softmax_rows(const uint16_t* x, uint16_t* y, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_softmax_bwd(const uint16_t* dy, const uint16_t* y, uint16_t* dx, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_concat_last(const uint16_t* p0, const uint16_t* p1, const uint16_t* p2, const uint16_t* p3,
                             int n_t, int64_t c0, int64_t c1, int64_t c2, int64_t c3, int64_t M, uint16_t* out, hipStream_t st);
void sxpl_launch_split_rows_copy(const uint16_t* src, int64_t src_stride, int64_t src_off, uint16_t* dst, int64_t M, int64_t cols, hipStream_t st);
void sxpl_launch_rmsnorm_fwd(const uint16_t* x, const float* w, uint16_t* y, float* rstd, int64_t M, int64_t N, float eps, hipStream_t st);
void sxpl_launch_rmsnorm_rowsum(const uint16_t* dy, const uint16_t* x, const float* w, float* rowsum, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_rmsnorm_dx_dw(const uint16_t* dy, const uint16_t* x, const float* w, const float* rstd, const float* rowsum,
                               uint16_t* dx, float* dw_accum, int64_t M, int64_t N, hipStream_t st);
void sxpl_launch_ce_loss_dlogits(const uint16_t* logits, const int32_t* targets, int32_t* pred, float* loss_sum,
                                 uint16_t* dlogits, int64_t M, int64_t V, float inv_count, hipStream_t st);
void sxpl_launch_embedding_fwd(const uint16_t* w, const int32_t* ids, uint16_t* out, int64_t M, int64_t D, hipStream_t st);
void sxpl_launch_embedding_bwd(const uint16_t* d_emb, const int32_t* ids, float* dw, int64_t M, int64_t D, hipStream_t st);
void sxpl_launch_dwconv_fwd(const uint16_t* x, const uint16_t* kw, const float* bias, uint16_t* out,
                            int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st);
void sxpl_launch_dwconv_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                           int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st);
void sxpl_launch_dwconv_dkw(const uint16_t* dy, const uint16_t* x, float* dkw, float* db,
                            int64_t B, int64_t T, int64_t C, int Kw, int dil, hipStream_t st);
void sxpl_launch_causal_scan_fwd(const uint16_t* lam, const uint16_t* u, uint16_t* m_out, int64_t B, int64_t T, int64_t D, hipStream_t st);
void sxpl_launch_causal_scan_bwd(const uint16_t* d_m, const uint16_t* lam, const uint16_t* m_out, const uint16_t* u,
                                 uint16_t* d_lam, uint16_t* d_u, int64_t B, int64_t T, int64_t D, hipStream_t st);

// v0.3 FFE Stage-A fused propagation kernels
void sxpl_launch_gate_residual_fwd(const uint16_t* h, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                   uint16_t* out, int64_t M, int64_t D, float s, float rw, hipStream_t st);
void sxpl_launch_gate_residual_bwd(const uint16_t* dout, const uint16_t* mr, const uint16_t* rdn, const uint16_t* trpre,
                                   uint16_t* dmr, uint16_t* drdn, uint16_t* dtrpre,
                                   int64_t M, int64_t D, float s, float rw, hipStream_t st);
void sxpl_launch_delta_lerp_fwd(const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre, uint16_t* out, int64_t n, hipStream_t st);
void sxpl_launch_delta_lerp_bwd(const uint16_t* dout, const uint16_t* h_old, const uint16_t* h_k, const uint16_t* pre,
                                uint16_t* dh_old, uint16_t* dh_k, uint16_t* dpre, int64_t n, hipStream_t st);

// v0.4 G1 fused curvature add: out[e,d] = x[e,d] + curv[e] * w[d]; bwd: dw[d] += sum_e curv[e] * dout[e,d] (atomic into f32)
void sxpl_launch_curv_add_fwd(const uint16_t* curv, const uint16_t* w, const uint16_t* x, uint16_t* out,
                              int64_t E, int64_t D, hipStream_t st);
void sxpl_launch_curv_add_bwd(const uint16_t* dout, const uint16_t* curv, float* dw_acc,
                              int64_t E, int64_t D, hipStream_t st);

// TileLang-generated codegen kernels (default ON; SXPL_TILELANG=0 disables in HipBackend)
void sxpl_launch_tl_gate_residual_fwd(const uint16_t* h, const uint16_t* mr, const uint16_t* rdn,
                                      const uint16_t* trpre, uint16_t* out, int64_t M, int64_t D,
                                      float s, float rw, hipStream_t st);
void sxpl_launch_tl_curv_add_fwd(const uint16_t* curv, const uint16_t* w, const uint16_t* x,
                                 uint16_t* out, int64_t E, int64_t D, hipStream_t st);
void sxpl_launch_tl_rational_fwd(const uint16_t* u, const float* a_g, const float* b_g,
                                 const float* gamma, const float* shift, uint16_t* out,
                                 int64_t M, int64_t C, int G, float den_floor, hipStream_t st);

// v0.4 G3 Fast/Slow dual-bank state update (fused): S_new = lam_s*S_old + beta*(1-g)*e, F_new = lam_f*F_old + beta*g*e,
// e = h_k - (S_old + F_old), beta = bf16(sigmoid(pre)), g = tanh(v_split[d]), lam_* = 1 - sigmoid(a_*[d]).
void sxpl_launch_dual_update_fwd(const uint16_t* S_old, const uint16_t* F_old, const uint16_t* h_k, const uint16_t* pre,
                                 const float* v_split, const float* a_slow, const float* a_fast,
                                 uint16_t* outS, uint16_t* outF, int64_t M, int64_t D, hipStream_t st);
void sxpl_launch_dual_update_bwd(const uint16_t* gS, const uint16_t* gF,
                                 const uint16_t* S_old, const uint16_t* F_old, const uint16_t* h_k, const uint16_t* pre,
                                 const float* v_split, const float* a_slow, const float* a_fast,
                                 uint16_t* dS, uint16_t* dF, uint16_t* dhk, uint16_t* dpre,
                                 float* dw_v, float* dw_as, float* dw_af, int64_t M, int64_t D, hipStream_t st);

// rational
void sxpl_launch_rational_fwd(const uint16_t* u, const float* a_g, const float* b_g, const float* gamma, const float* shift,
                              uint16_t* out, int64_t M, int64_t C, int G, float den_floor, hipStream_t st);
void sxpl_launch_rational_den_stats(const uint16_t* u, const float* a_g, const float* b_g, float* min_den_bits, float* sum_den,
                                    int64_t M, int64_t C, int G, float den_floor, hipStream_t st);
void sxpl_launch_rational_bwd(const uint16_t* dout, const uint16_t* u, const float* a_g, const float* b_g, const float* gamma, const float* shift,
                              uint16_t* du, float* da_g, float* db_g, float* dgamma, float* dshift,
                              int64_t M, int64_t C, int G, float den_floor, hipStream_t st);
void sxpl_launch_rational_bwd_variant(const uint16_t* dout, const uint16_t* u, const float* a_g, const float* b_g,
                                      const float* gamma, const float* shift, uint16_t* du, float* da_g, float* db_g,
                                      float* dgamma, float* dshift, int64_t M, int64_t C, int G, float den_floor,
                                      int use_opt, hipStream_t st);

// folding
void sxpl_launch_sphere_project(const uint16_t* x, uint16_t* out, int64_t rows, float eps, hipStream_t st);
void sxpl_launch_sphere_project_bwd(const uint16_t* dx_hat, const uint16_t* x_tilde, uint16_t* dx_tilde, int64_t rows, float eps, hipStream_t st);
void sxpl_launch_anchor_soft_assign(const uint16_t* x_hat, const float* anchors, uint16_t* s_fold, int32_t* hard_anchor,
                                    int64_t M, int G, float tau, hipStream_t st);
void sxpl_launch_anchor_soft_assign_bwd(const uint16_t* ds_fold, const uint16_t* s_fold, const uint16_t* x_hat, const float* anchors,
                                        uint16_t* dx_hat, float* danchors, int64_t M, int G, float tau, hipStream_t st);

// propagation / graph
void sxpl_launch_age_select_active(const uint16_t* scores, int32_t* active_idx, int B, int N, int A, hipStream_t st);
void sxpl_launch_gather_nodes(const uint16_t* full, const int32_t* idx, uint16_t* out, int B, int N, int M, int Ds, hipStream_t st);
void sxpl_launch_scatter_set_nodes(uint16_t* full, const int32_t* idx, const uint16_t* vals, int B, int N, int M, int Ds, hipStream_t st);
// E4 CFD: counterfactual dependency margin loss on paired answer positions
void sxpl_launch_pair_cfd_loss(const uint16_t* logits, const int32_t* targets, int B, int S, int V,
                               int P_half, int slot, float margin, float gscale,
                               float* loss_out, uint16_t* dlogits, hipStream_t st);
// R2-CSMPS: per-pair slots + L_cf + L_sens on answer-position SLP readout
void sxpl_launch_pair_cf_sens_loss(const uint16_t* logits, const uint16_t* rt, const int32_t* targets,
                                   const int32_t* pair_slots, int B, int S, int V, int Ds, int P_half,
                                   float margin, float delta, float gscale_cf, float gscale_sens,
                                   float* loss_out, uint16_t* dlogits, uint16_t* dr, hipStream_t st);
// E3 conditional stability: overflow-only state norm penalty
void sxpl_launch_stable_overflow_fwd(const uint16_t* H, float* loss_out, float* factor_out, int B, int64_t M, float r_max, hipStream_t st);
void sxpl_launch_stable_overflow_bwd(const uint16_t* H, const float* factor, uint16_t* dH, int B, int64_t M, float gscale, hipStream_t st);
// E2 D-AST: differentiable candidate-edge soft aggregation (forward-zero residual credit path)
void sxpl_launch_ast_dast_soft_agg(const uint16_t* es, const uint16_t* xq, const uint16_t* h_all,
                                   const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                   int B, int A, int N, int cs_w, int cx_w, float tau, uint16_t* m_out, hipStream_t st);
void sxpl_launch_ast_dast_soft_agg_bwd(const uint16_t* grad_m, const uint16_t* es, const uint16_t* xq,
                                       const uint16_t* h_all, const int32_t* act_idx, const int32_t* cand_s, const int32_t* cand_x,
                                       int B, int A, int N, int cs_w, int cx_w, float tau,
                                       float* des32, float* dxq32, hipStream_t st);
void sxpl_launch_ast_select_neighbors(const uint16_t* pos, const uint16_t* es, const uint16_t* xq, const int32_t* act_idx,
                                      const int32_t* cand_s, const int32_t* cand_x, int B, int A, int N,
                                      int k_g, int k_s, int k_x, int cand_s_w, int cand_x_w, int32_t* nbr_out, hipStream_t st);
void sxpl_launch_ast_edge_feat(const int32_t* nbr_idx, const int32_t* act_idx, const uint16_t* pos, const uint16_t* z,
                               const uint16_t* es, const uint16_t* xq, int B, int A, int N, int K, int k_g, int k_s, uint16_t* edge_feat, hipStream_t st);
void sxpl_launch_ast_edge_curv(const uint16_t* pos, const int32_t* act_idx, const int32_t* nbr_idx,
                               int B, int A, int N, int K, uint16_t* out, hipStream_t st);
void sxpl_launch_ast_csr_count(const int32_t* nbr_idx, int total_edges, int A_K, int N, int32_t* rev_off, hipStream_t st);
void sxpl_launch_ast_csr_scan_copy(int B, int N, int A_K, int32_t* rev_off, int32_t* cursor, hipStream_t st);
void sxpl_launch_ast_csr_fill(const int32_t* nbr_idx, int B, int A_K, int N, int32_t* cursor_mut, int32_t* rev_edges, hipStream_t st);
void sxpl_launch_ast_edge_feat_bwd_i(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                     const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                     int B, int A, int N, int K, int k_g, int k_s, float* dpos, float* dz, float* des, float* dxq, hipStream_t st);
void sxpl_launch_ast_edge_feat_bwd_j(const uint16_t* d_edge_feat, const int32_t* nbr_idx, const int32_t* act_idx,
                                     const uint16_t* pos, const uint16_t* z, const uint16_t* es, const uint16_t* xq,
                                     const int32_t* rev_off, const int32_t* rev_edges,
                                     int B, int A, int N, int K, int k_g, int k_s, float* dpos, float* dz, float* des, float* dxq, hipStream_t st);
void sxpl_launch_ast_agg_fwd(const uint16_t* h_all, const int32_t* nbr_idx, const uint16_t* w_edge, const uint16_t* w_rel,
                             const uint16_t* d_rel, uint16_t* agg_cat, int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st);
void sxpl_launch_ast_dm_mat(const uint16_t* dagg_cat, const uint16_t* w_edge, uint16_t* dm_mat, int B, int A, int Ds, int K, int k_g, int k_s, hipStream_t st);
void sxpl_launch_ast_dw_edge(const uint16_t* dm_mat, const uint16_t* h_all, const int32_t* nbr_idx, uint16_t* dw_edge, int B, int A, int N, int Ds, int K, hipStream_t st);
void sxpl_launch_ast_dh_from_dm(const uint16_t* dm_mat, const int32_t* rev_off, const int32_t* rev_edges, float* dh_all_f32,
                                int B, int N, int A, int Ds, int K, hipStream_t st);
void sxpl_launch_overlap_reduce(const uint16_t* states, const int32_t* groups, uint16_t* output, int B, int N, int G, int Ds, hipStream_t st);
void sxpl_launch_propagate_mean(const uint16_t* states, const int32_t* topology, uint16_t* output, int B, int N, int K, int Ds, hipStream_t st);
void sxpl_launch_ast_compute_KV(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                                uint16_t* K_edge, uint16_t* V_edge, int B, int A, int Ds, int K, int k_g, int k_s, int N, hipStream_t st);
void sxpl_launch_ast_M_edge(const uint16_t* w_rel, const uint16_t* d_rel, uint16_t* M_edge, int E, int Ds, hipStream_t st);
void sxpl_launch_ast_ddrel(const uint16_t* w_rel, const uint16_t* K_edge, float* dd_rel_f32, int E, int Ds, hipStream_t st);
void sxpl_launch_ast_kv_dwedge_dwrel(const uint16_t* dagg_cat, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                                     const uint16_t* M_edge, const uint16_t* d_rel,
                                     uint16_t* K_edge, uint16_t* dw_edge, uint16_t* dw_rel,
                                     int B, int A, int Ds, int K, int k_g, int k_s, int N, hipStream_t st);
void sxpl_launch_ast_dw_edge_VM(const uint16_t* V_edge, const uint16_t* M_edge, uint16_t* dw_edge, int total_e, int Ds, hipStream_t st);
void sxpl_launch_ast_dh_exact(const uint16_t* M_edge, const uint16_t* dagg_cat, const uint16_t* w_edge,
                              const int32_t* rev_off, const int32_t* rev_edges, int k_g, int k_s,
                              float* dh_all_f32, int B, int N, int A, int Ds, int K, hipStream_t st);
// v0.4 FFE Stage-B AST-FP relation-basis backward (3 kernels; replaces the legacy 6-stage chain).
void sxpl_launch_ast_fp_bwd(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                            const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                            const int32_t* rev_off, const int32_t* rev_edges,
                            float* dh_all_f32, uint16_t* dw_edge, uint16_t* dw_rel, float* dd_rel_f32,
                            int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st);
void sxpl_launch_ast_fp_cdw(const uint16_t* dagg_cat, const uint16_t* h_all, const int32_t* nbr_idx,
                            const uint16_t* w_edge, const uint16_t* w_rel, const uint16_t* d_rel,
                            uint16_t* dw_edge, uint16_t* dw_rel,
                            int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st);
void sxpl_launch_ast_fp_ddrel(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* h_all, const int32_t* nbr_idx,
                              const uint16_t* dagg_cat, float* dd_rel_f32, int B, int A, int N, int Ds, int K, int k_g, int k_s, hipStream_t st);
void sxpl_launch_ast_fp_dh(const uint16_t* w_rel, const uint16_t* w_edge, const uint16_t* dagg_cat, const uint16_t* d_rel,
                           const int32_t* rev_off, const int32_t* rev_edges, float* dh_all_f32,
                           int B, int N, int A, int Ds, int K, int k_g, int k_s, hipStream_t st);
// E1 DAR differentiable sparse-routing credit-assignment loss
void sxpl_launch_dar_route_loss(const uint16_t* p, const uint16_t* util, int B, int N,
                                float lam_util, float lam_cov, float lam_budget, float target_p2,
                                float* loss_out, uint16_t* dp_out, hipStream_t st);

// N8/N9 GPU Top-K sampling with repetition penalty, temperature and softmax; only final token id moves D2H.
void sxpl_launch_topk_sample(const uint16_t* logits_bf16, float* scratch_f32, const int32_t* hist,
                             int hist_len, float rep_pen, int rep_win, float temperature, int top_k,
                             float u01, int32_t* out_id, int V, hipStream_t st,
                             int32_t* dbg_id = nullptr, float* dbg_val = nullptr);

// N5 Event Encoder Carry State across chunk boundaries (dwconv tail + causal scan FP32 state).
void sxpl_launch_dwconv_carry_fwd(const uint16_t* x, const uint16_t* kw, const float* bias,
                                  const uint16_t* tail_in, uint16_t* out, uint16_t* tail_out,
                                  int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil, hipStream_t st);
void sxpl_launch_dwconv_carry_dx(const uint16_t* dy, const uint16_t* kw, uint16_t* dx,
                                 int64_t C, int64_t B, int64_t T, int64_t D, int Kw, int dil, hipStream_t st);
void sxpl_launch_dwconv_carry_dkw(const uint16_t* dy, const uint16_t* x, const uint16_t* tail_in,
                                  float* dkw, float* db, int64_t C, int64_t B, int64_t T, int64_t D,
                                  int Kw, int dil, hipStream_t st);
void sxpl_launch_causal_scan_carry_fwd(const uint16_t* lam, const uint16_t* u, const float* m_init,
                                       uint16_t* m_out, float* m_final,
                                       int64_t C, int64_t B, int64_t T, int64_t D, hipStream_t st);
void sxpl_launch_causal_scan_carry_bwd(const uint16_t* d_m, const uint16_t* lam, const uint16_t* u,
                                       const float* m_init, uint16_t* d_lam, uint16_t* d_u, float* d_m_init,
                                       int64_t C, int64_t B, int64_t T, int64_t D, hipStream_t st);
// SXPL-DFR: 4-column option decision add + exact backward extraction.
void sxpl_launch_dfr_option_add(const uint16_t* logits, const uint16_t* f4, uint16_t* out,
                                int64_t M, int V, int o0, int o1, int o2, int o3, hipStream_t st);
void sxpl_launch_dfr_option_bwd(const uint16_t* dout, uint16_t* df4,
                                int64_t M, int V, int o0, int o1, int o2, int o3, hipStream_t st);
void sxpl_launch_dfr_ctx_add(const uint16_t* logits, const uint16_t* fctx, const int32_t* ctx_ids,
                             uint16_t* out, int B, int S_q, int V, int S_ids, hipStream_t st);
void sxpl_launch_dfr_ctx_bwd(const uint16_t* dout, const int32_t* ctx_ids, uint16_t* dfctx,
                             int B, int S_q, int V, int S_ids, hipStream_t st);

} // extern "C"

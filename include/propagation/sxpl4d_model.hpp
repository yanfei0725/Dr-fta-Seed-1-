#pragma once
// SXPL-4D native non-Transformer model (C++20 forward / backward / tape, BLAPO-only weights).
// No Q/K/V token self-attention, no token x token matrix, no KV cache, no FFN block stacking.
#include "core/config.hpp"
#include "core/backend.hpp"
#include "core/memory.hpp"
#include "training/autograd.hpp"
#include "training/model_autograd.hpp"
#include <memory>
#include <string>
#include <vector>
#include <array>
#include <unordered_map>

namespace sxpl {

struct LossWeights {
    float lm = 1.0f;
    float ast = 0.0f;
    float cons = 0.0f;
    float recover = 0.0f;
    float stable = 0.1f;
    float route = 0.02f; // E1 DAR differentiable active-routing credit assignment (SXPL_DAR=0 disables)
    float cfd = 0.0f;    // E4 counterfactual dependency margin loss (enabled only on CFD batch)
    float sens = 0.0f;   // R2-CSMPS: answer-position SLP readout sensitivity floor (only with cfd_slots)
    float fact_align = 0.0f; // Fact-Option direct pairwise contrastive alignment (A/B answer rows)
    float dfr_fact = 0.0f;   // SXPL-DFR L_fact: retrieval CE over context-fact candidate scores
};

// Stage schedules from doc (LM, AST, cons, recover, stable)
inline LossWeights stage_warmup()    { return {1.0f, 0.0f,  0.0f,  0.0f,  0.1f}; }
inline LossWeights stage_struct()    { return {1.0f, 0.1f,  0.05f, 0.05f, 0.1f}; }
inline LossWeights stage_joint()     { return {1.0f, 0.2f,  0.1f,  0.1f,  0.1f}; }
inline LossWeights stage_ability()   { return {1.0f, 0.1f,  0.1f,  0.05f, 0.1f}; }

struct StepInputs {
    int B = 0;
    int n_chunks = 4;                 // L_seq = n_chunks * cfg.chunk_size
    // All token/label tensors are I32 laid out contiguously as [n_chunks, B, S] so chunk c is a contiguous slice:
    Tensor tokens_i32;                // [n_chunks, B, S] input ids (masked slots hold <mask>=4)
    Tensor targets_lm_i32;            // [n_chunks, B, S] next-token targets (-1 ignored)
    Tensor targets_rec_i32;           // [n_chunks, B, S] target at masked positions (-1 elsewhere)
    Tensor targets_ast_i32;           // [n_chunks, B, S] 7-class relation labels (-1 background)
    bool has_cons_pairs = false;      // if true: batch rows b and b + B/2 are paraphrase pairs (b < B/2 or b < cons_pairs)
    int cons_pairs = 0;               // number of paraphrase pairs (0 = legacy: B/2 pairs, i.e. whole batch is cons)
    int cfd_pairs = 0;                // E4: rows [0,cfd_pairs) paired with [B/2, B/2+cfd_pairs) counterfactual facts
    int cfd_chunk = -1;               // chunk index containing the CFD answer position
    int cfd_slot = -1;                // token slot within that chunk
    Tensor cfd_slots;                 // R2-CSMPS: per-pair answer slots [cfd_pairs] I32 (overrides cfd_slot when valid)
    Tensor dfr_oracle_ids;            // SXPL-DFR: [n_chunks*B*S] I32 gold fact token ids (-1 = no oracle at that slot)
    Tensor dfr_fact_slots;            // SXPL-DFR L_fact: [B] I32 index of gold ANSWER within dfr_cand_ids
    Tensor dfr_cand_ids;              // SXPL-DFR: [n_chunks, B, K_cand] I32 answer-candidate token ids
};

struct StepOutput {
    double loss_lm = 0, loss_ast = 0, loss_cons = 0, loss_recover = 0, loss_stable = 0, loss_route = 0, loss_cfd = 0, loss_total = 0;
    int64_t count_lm = 0, count_ast = 0, count_rec = 0;
    double top1_acc = 0;              // filled when read_losses=true
    // Gate A / health stats (filled when compute_gate_metrics=true, or basic subset on read_losses)
    double min_den_rational = 1e9;
    double mean_unit_norm_err = 0;
    double cross_node_std = 0;
    double hard_group_mean_size = 0;
    int hard_group_max_size = 0;
    int cur_N = 512;
    int n_chunks_run = 0;
    size_t peak_outer_act = 0, peak_outer_grad = 0, peak_inner_act = 0, peak_inner_grad = 0;
    double forward_ms = 0, backward_ms = 0;
};

struct ManifoldSnapshot {
    int B = 0, cur_N = 0, A = 0, K = 0, G = 0;
    Tensor pos_all;         // [B, N, 3] BF16
    Tensor act_idx;         // [B, A] I32
    Tensor nbr_idx;         // [B, A, K] I32
    Tensor w_edge;          // [B*A, K] BF16
    Tensor w_rel;           // [B*A*K, 7] BF16
    Tensor s_fold;          // [B*A, G] BF16
    Tensor hard_anchor;     // [B*A] I32
    Tensor age_score;       // [B, N] BF16
    bool valid() const { return pos_all.valid(); }
};

class SXPLModel {
public:
    Backend* b = nullptr;
    ModelConfig cfg;
    TensorPool pool;
    int cur_N = 512;                       // active manifold size (512 -> 1024 -> 2048 expansion supported)
    bool last_oasp_enabled = true;
    bool oasp_enabled_cfg = true;          // ablation switch (default true = OASP shared anchor group context)
    bool age_enabled_cfg = true;           // ablation switch (default true = learned Top-A dynamic active set; false = fixed 0..A-1)
    bool dar_enabled_cfg = true;           // E1 DAR: sparse hard Top-A forward + differentiable routing credit loss (SXPL_DAR=0 disables)
    bool dast_enabled_cfg = true;          // E2 D-AST: sparse hard top-k forward + differentiable candidate-edge credit (SXPL_DAST=0 disables)
    bool last_oasp_shared_work_reduced = true;
    int64_t last_oasp_rows_shared = 0, last_oasp_rows_baseline = 0;
    std::vector<std::array<int64_t, 4>> last_bmm_log;

    // CARM-X C2: causal addressable episodic memory M={K,V} [B, M_slots, D_q / Ds]
    // Written AFTER each chunk's prediction; read by the next chunk only (strict causality).
    void* carm_K = nullptr;        // [B, carm_M, d_slp_q] BF16
    void* carm_V = nullptr;        // [B, carm_M, state_width] BF16
    int carm_B = 0, carm_M = 64;
    // SXPL-DFR explicit fact-record fields + tiered storage:
    // E = Entity/Relation address, Src = provenance chunk id; cold_* are host-side tier-2
    // mirrors for older slots (GPU hot tier stays resident for fast Top-K retrieval).
    void* carm_E = nullptr;        // [B, carm_M, d_slp_q] BF16 (Entity+Relation address)
    void* carm_Src = nullptr;      // [B, carm_M, 1] BF16 (source chunk provenance)
    std::vector<float> carm_K_cold, carm_V_cold, carm_E_cold, carm_Src_cold;
    int carm_hot_slots = 16, carm_source_chunk = 0;
    void carm_tier_archive();      // copy hot-tier tail to host tier-2 mirror
    void carm_tier_promote(int slot); // bring one tier-2 slot back into GPU hot tier
    void init_carm_memory(int B);
    void reset_carm_memory();
    void release_carm_memory();
    bool carm_memory_enabled() const { return carm_K != nullptr && carm_V != nullptr; }

    // N5 Event Encoder Carry State (optional, env SXPL_EVENT_CARRY=1; default off for ORIG parity)
    void* ev_m_init = nullptr;     // [B, d_state_scan] FP32
    void* ev_m_next = nullptr;     // [B, d_state_scan] FP32
    void* ev_d_m_init = nullptr;   // [B, d_state_scan] FP32: B4 carry gradient accumulator
    void* ev_tail_init = nullptr;  // [B, (kw_ev-1)*dil*d_ev] BF16
    void* ev_tail_next = nullptr;  // same
    int ev_carry_B = 0, ev_carry_D = 0, ev_carry_T = 0;
    bool event_carry_enabled() const { return ev_m_init != nullptr && ev_tail_init != nullptr; }
    void init_event_carry(int B);
    void reset_event_carry();
    void commit_event_carry();
    void release_event_carry();

    ~SXPLModel() { release(); }

    void init(Backend* backend, const ModelConfig& c, uint64_t seed = 20261214, bool init_w = true);
    void build_params();
    void init_weights(uint64_t seed);

    // Allocate/re-allocate activation arenas (reusable between batch-sweep configs without touching weights).
    void configure_arenas(size_t outer_act_bytes, size_t outer_grad_bytes,
                          size_t inner_act_bytes, size_t inner_grad_bytes);
    void release();
    void release_arenas();

    ParamTensor* p(const std::string& name) { return pool.find(name); }
    ParamTensor* p(const std::string& name) const { return const_cast<ParamTensor*>(pool.find(name)); }
    int64_t total_params() const { return pool.total_params(); }

    // Train one sequence segment batch (n_chunks * S tokens per sequence). Accumulates into pool.dw_f32.
    // Caller calls pool.zero_grads(b) before step and BLAPO step + refresh_bf16_shadows after.
    // seg_chunks: max chunks kept in one full-BPTT segment (T-BPTT window); n_chunks <= seg_chunks => exact full BPTT.
    StepOutput train_step(const StepInputs& in, const LossWeights& lw, int seg_chunks = 4,
                          bool read_losses = false, bool compute_gate_metrics = false);

    // NoGrad evaluation loss on a StepInputs batch (constant-memory per chunk, syncs once per chunk for exact PPL/acc).
    StepOutput eval_loss(const StepInputs& in, const LossWeights& lw);
    // NoGrad 7-class relation-head metrics on positions where targets_ast_host >= 0 (host layout [n_chunks*B*S]).
    // Optional extras (v0.2 honest evaluation): balanced accuracy (mean per-class recall), majority-class baseline
    // accuracy (max gold class share = what predicting a single constant class would score), and 7x7 confusion [gold*7+pred].
    double eval_relation_top1(const StepInputs& in, const std::vector<int32_t>& targets_ast_host, int64_t* out_count = nullptr,
                              double* out_balanced_acc = nullptr, double* out_majority_acc = nullptr,
                              std::vector<int64_t>* out_confusion = nullptr);
    void ensure_fixed_act(int B);
    void* fixed_act_ids_ptr(int B) { ensure_fixed_act(B); return fixed_act_dev_; }
    Tensor causal_mask_tensor(int B, int S) const {
        return const_cast<SXPLModel*>(this)->causal_mask_tensor_impl(B, S);
    }
    void dual_gate_tensor(int B, int S, const Tensor& ids_BS, int last_pos, Tensor& gate_out,
                          Tensor& inv_out, Tensor& opt_mask_out) const {
        const_cast<SXPLModel*>(this)->dual_gate_tensor_impl(B, S, ids_BS, last_pos, gate_out, inv_out, opt_mask_out);
    }

    // NoGrad forward computing logits [n_chunks, B, S, V] BF16 (contiguous per chunk), used for causality & generation.
    void forward_logits_only(const StepInputs& in, Tensor out_logits, ManifoldSnapshot* snap_first_chunk = nullptr);

    // Per-batch initial manifold runtime state tensors in provided arena (inference use)
    // F is the v0.4 G3 fast-bank state (zero-initialised; [B, N, state_width] BF16).
    void make_initial_state_tensors(int B, Arena& arena, Tensor& H, Tensor& pos, Tensor& z, Tensor& act_idx, Tensor& F, int N = -1) const;

    // Persistent runtime step for native inference (no KV cache: fixed-capacity manifold state H, pos, z + fast bank F + local causal window)
    // N7 incremental decode: active_len>0 computes SLP + tied LM head only for the final token
    // position of the chunk and returns [B,1,V] logits (event encoder + inner state still see all S).
    void infer_chunk(const Tensor& ids_in_BS, Tensor& H_io, Tensor& pos_io, Tensor& z_io, Tensor& act_idx_io, Tensor& F_io,
                     Tensor& logits_out, Arena& scratch_arena, bool commit_state = true,
                     Tensor nbr_idx_override = Tensor(), Tensor* w_edge_out = nullptr, Tensor* nbr_idx_out = nullptr,
                     int active_len = 0, Tensor oracle_ids = Tensor(), Tensor cand_ids = Tensor());

    // Write JSON visualization snapshot of manifold geometry, AGE states, AST G/S/X edges and OASP groups
    void save_manifold_snapshot_json(const StepInputs& in, const std::string& json_path);

private:
    int64_t cached_n_lm_ = 0, cached_n_ast_ = 0, cached_n_rec_ = 0;

private:
    std::unique_ptr<Arena> outer_act_, outer_grad_, inner_act_, inner_grad_, snap_arena_;
    std::unique_ptr<Arena> bank_act_, bank_grad_; // v0.5 B4 bank-only cross-chunk tape arenas
    std::unordered_map<std::string, ParamTensor*> P_;

    // Cached candidate neighbor pools & init index tensors (built once per (cur_N, B))
    int cand_built_N_ = -1;
    void* cand_s_dev_ = nullptr;
    void* cand_x_dev_ = nullptr;
    int cached_ids_B_ = -1, cached_ids_N_ = -1;
    void* fixed_act_dev_ = nullptr;
    int fixed_act_B_ = -1;
    void* init_ids_dev_ = nullptr;     // [B * cur_N] I32: node ids 0..N-1 repeated per batch row
    void* default_act_dev_ = nullptr;  // [B * A] I32: 0..A-1 per batch row
    void* causal_mask_dev_ = nullptr;  // R7-COND: [B,S,S] BF16 causal additive mask
    int causal_mask_B_ = 0, causal_mask_S_ = 0;
    Tensor causal_mask_tensor_impl(int B, int S);
    // R8-B5: persistent device constants for dual-channel readout gate (never in act_arena)
    void* dual_gate_dev_ = nullptr;     // [B,S] BF16 1.0 on MCQ rows
    void* dual_gate_inv_dev_ = nullptr; // [B,S] BF16 1.0 - dual_gate_dev_
    void* dual_opt_mask_dev_ = nullptr; // [1,V] BF16 -32.0 except {<end>,A,B,C,D}
    int dual_gate_B_ = 0, dual_gate_S_ = 0, dual_opt_V_ = 0;
    int64_t dual_opt_rows_ = 0;
    void dual_gate_tensor_impl(int B, int S, const Tensor& ids_BS, int last_pos,
                               Tensor& gate_out, Tensor& inv_out, Tensor& opt_mask_out);
    void* pack_i32_dev_ = nullptr; size_t pack_i32_cap_ = 0;
    void* pack_f32_dev_ = nullptr; size_t pack_f32_cap_ = 0;
    void ensure_pack_bufs(size_t i32_elems, size_t f32_elems);

    void ensure_static_dev(int B);
    void ensure_cand_pools(int N);
};

} // namespace sxpl

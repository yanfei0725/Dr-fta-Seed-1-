#pragma once
#include "core/backend.hpp"
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <unordered_map>

namespace sxpl {

class HipBackend : public Backend {
public:
    HipBackend();
    ~HipBackend() override;
    DeviceType type() const override { return DeviceType::HIP; }
    std::string name() const override { return "hip_rocm_gfx1100"; }
    void synchronize() override;
    int hip_device_id() const override { return dev_; }
    rocblas_handle handle() const { return h_; }
    hipStream_t stream() const { return st_; }

    void* malloc_raw(size_t b) override;
    void free_raw(void* p) override;
    void memset_raw(void* p, int v, size_t b) override;
    void copy_h2d(void* d, const void* s, size_t b) override;
    void copy_d2h(void* d, const void* s, size_t b) override;
    void copy_d2d(void* d, const void* s, size_t b) override;
    void copy_h2h(void* d, const void* s, size_t b) override { std::memcpy(d, s, b); }
    float free_mem_mb() override;
    float total_mem_mb() override;

    void scatter_cols(Tensor, Tensor, int64_t, int64_t) override;
    void reciprocal(Tensor, Tensor) override;
    void weights_f32_to_bf16(TensorPool&) override;
    void zero_grads(TensorPool&) override;
    void cast_f32_to_bf16(Tensor, Tensor) override;
    void cast_bf16_to_f32(Tensor, Tensor) override;
    void accum_bf16_to_f32(Tensor, Tensor) override;
    void zero(Tensor t) override;
    void fill(Tensor, float) override;
    void add(Tensor, Tensor, Tensor) override;
    void add_(Tensor, Tensor) override;
    void sub(Tensor, Tensor, Tensor) override;
    void mul(Tensor, Tensor, Tensor) override;
    void scale(Tensor, float, Tensor) override;
    void add_bias(Tensor, Tensor, Tensor) override;
    void bias_bwd_accum(Tensor, Tensor) override;
    void sum_cols(Tensor, Tensor) override;
    void mul_rows(Tensor, Tensor, Tensor) override;
    void mul_cols(Tensor, Tensor, Tensor) override;
    void sigmoid(Tensor, Tensor) override;
    void sigmoid_bwd(Tensor, Tensor, Tensor) override;
    void silu(Tensor, Tensor) override;
    void silu_bwd(Tensor, Tensor, Tensor) override;
    void softmax_rows(Tensor, Tensor) override;
    void softmax_bwd(Tensor, Tensor, Tensor) override;
    void concat_last(const std::vector<Tensor>&, Tensor) override;
    void concat_last_bwd(Tensor, std::vector<Tensor>&) override;
    void split_rows_copy(Tensor, int64_t, int64_t, Tensor) override;
    void rmsnorm(Tensor, Tensor, Tensor, Tensor, float) override;
    void rmsnorm_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) override;
    void rational_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) override;
    void rational_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) override;
    void dar_route_loss(Tensor p, Tensor util, float lam_util, float lam_cov, float lam_budget,
                        float target_p2, Tensor loss_f32_out, Tensor dp_out) override;
    void linear_fwd(Tensor, Tensor, Tensor) override;
    void linear_dgrad(Tensor, Tensor, Tensor) override;
    void linear_wgrad_accum(Tensor, Tensor, Tensor) override;
    void linear_wgrad_accum_fast(Tensor, Tensor, Tensor) override;
    void bmm_nt(Tensor, Tensor, Tensor) override;
    void bmm_nn(Tensor, Tensor, Tensor) override;
    void bmm_tn(Tensor, Tensor, Tensor) override;
    void embedding_fwd(Tensor, Tensor, Tensor) override;
    void embedding_bwd_accum(Tensor, Tensor, Tensor) override;
    void ce_loss_and_dlogits(Tensor, Tensor, Tensor, Tensor, Tensor, float) override;
    void dwconv_causal_fwd(Tensor, Tensor, Tensor, Tensor, int) override;
    void dwconv_causal_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int) override;
    void causal_scan_fwd(Tensor, Tensor, Tensor) override;
    void causal_scan_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) override;
    void sphere_project(Tensor, Tensor, float) override;
    void sphere_project_bwd(Tensor, Tensor, Tensor, float) override;
    void anchor_soft_assign(Tensor, Tensor, Tensor, float, Tensor*) override;
    void anchor_soft_assign_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) override;
    void pair_cfd_loss(Tensor, Tensor, int, int, int, float, float, Tensor, Tensor) override;
    void pair_cf_sens_loss(Tensor, Tensor, Tensor, Tensor, int, int, int, int, float, float, float, float, Tensor, Tensor, Tensor) override;
    void stable_overflow(Tensor, Tensor, Tensor, float) override;
    void stable_overflow_bwd(Tensor, Tensor, Tensor, float) override;
    void ast_dast_soft_agg(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, Tensor) override;
    void ast_dast_soft_agg_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, Tensor, Tensor) override;
    void ast_select_neighbors(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int, Tensor) override;
    void ast_edge_feat(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, Tensor) override;
    void ast_edge_feat_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int,
                           Tensor, Tensor, Tensor, Tensor) override;
    void ast_build_reverse_csr(Tensor, int, Tensor, Tensor) override;
    void ast_edge_curv(Tensor, Tensor, Tensor, Tensor) override;
    void gate_residual_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, float, float) override;
    void gate_residual_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float) override;
    void delta_lerp_fwd(Tensor, Tensor, Tensor, Tensor) override;
    void delta_lerp_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) override;
    void curv_add_fwd(Tensor, Tensor, Tensor, Tensor) override;
    void curv_add_bwd(Tensor, Tensor, Tensor) override;
    void dual_update_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) override;
    void dual_update_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                         Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) override;
    void ast_agg_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int) override;
    void ast_agg_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int,
                     Tensor, Tensor, Tensor, Tensor) override;
    void age_select_active(Tensor, int, Tensor) override;
    void gather_nodes(Tensor, Tensor, Tensor) override;
    void scatter_set_nodes(Tensor, Tensor, Tensor) override;
    void rational_sxpl(Tensor, Tensor, Tensor, Tensor) override;
    void folding_map(Tensor, Tensor, Tensor) override;
    void overlap_reduce(Tensor, Tensor, Tensor) override;
    void propagate(Tensor, Tensor, Tensor) override;

    // Extra diagnostics for Gate A
    void rational_den_stats(Tensor u, Tensor a_g, Tensor b_g, float den_floor, float& min_den, float& mean_den);
    float* get_scratch_f32(const std::string& key, size_t count_f32);
    void* get_scratch_raw(const std::string& key, size_t bytes);

private:
    int dev_ = 1;
    rocblas_handle h_ = nullptr;
    hipStream_t st_ = nullptr; // default stream 0 -> st_ = nullptr (default stream)
    std::unordered_map<std::string, std::pair<void*, size_t>> scratch_;
};

} // namespace sxpl

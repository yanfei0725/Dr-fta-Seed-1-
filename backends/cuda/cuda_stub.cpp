#include "../../backends/cuda/cuda_backend.hpp"
#include <stdexcept>

// Built on AMD ROCm host without SXPL4D_ENABLE_CUDA: honest stubs. Never silently called in HIP training.
#ifndef SXPL4D_ENABLE_CUDA
namespace sxpl {
static void no_cuda() {
    throw std::runtime_error("CudaBackend is not enabled on this build (machine has AMD RX 7900 XT, no NVIDIA GPU/nvcc). "
                             "Gate D tests CPU vs HIP on identical .sxw; CUDA source is provided under SXPL4D_ENABLE_CUDA and marked untested.");
}
CudaBackend::CudaBackend() { no_cuda(); }
void CudaBackend::synchronize() { no_cuda(); }
void* CudaBackend::malloc_raw(size_t) { no_cuda(); return nullptr; }
void CudaBackend::free_raw(void*) {}
void CudaBackend::memset_raw(void*, int, size_t) { no_cuda(); }
void CudaBackend::copy_h2d(void*, const void*, size_t) { no_cuda(); }
void CudaBackend::copy_d2h(void*, const void*, size_t) { no_cuda(); }
void CudaBackend::copy_d2d(void*, const void*, size_t) { no_cuda(); }
float CudaBackend::free_mem_mb() { no_cuda(); return 0; }
float CudaBackend::total_mem_mb() { no_cuda(); return 0; }
void CudaBackend::scatter_cols(Tensor, Tensor, int64_t, int64_t) { no_cuda(); }
void CudaBackend::reciprocal(Tensor, Tensor) { no_cuda(); }
void CudaBackend::weights_f32_to_bf16(TensorPool&) { no_cuda(); }
void CudaBackend::zero_grads(TensorPool&) { no_cuda(); }
void CudaBackend::cast_f32_to_bf16(Tensor, Tensor) { no_cuda(); }
void CudaBackend::cast_bf16_to_f32(Tensor, Tensor) { no_cuda(); }
void CudaBackend::accum_bf16_to_f32(Tensor, Tensor) { no_cuda(); }
void CudaBackend::zero(Tensor) { no_cuda(); }
void CudaBackend::fill(Tensor, float) { no_cuda(); }
void CudaBackend::add(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::add_(Tensor, Tensor) { no_cuda(); }
void CudaBackend::sub(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::mul(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::scale(Tensor, float, Tensor) { no_cuda(); }
void CudaBackend::add_bias(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::bias_bwd_accum(Tensor, Tensor) { no_cuda(); }
void CudaBackend::sum_cols(Tensor, Tensor) { no_cuda(); }
void CudaBackend::mul_rows(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::mul_cols(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::sigmoid(Tensor, Tensor) { no_cuda(); }
void CudaBackend::sigmoid_bwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::silu(Tensor, Tensor) { no_cuda(); }
void CudaBackend::silu_bwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::softmax_rows(Tensor, Tensor) { no_cuda(); }
void CudaBackend::softmax_bwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::concat_last(const std::vector<Tensor>&, Tensor) { no_cuda(); }
void CudaBackend::concat_last_bwd(Tensor, std::vector<Tensor>&) { no_cuda(); }
void CudaBackend::split_rows_copy(Tensor, int64_t, int64_t, Tensor) { no_cuda(); }
void CudaBackend::rmsnorm(Tensor, Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::rmsnorm_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::rational_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::rational_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::dar_route_loss(Tensor, Tensor, float, float, float, float, Tensor, Tensor) { no_cuda(); }
void CudaBackend::linear_fwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::linear_dgrad(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::linear_wgrad_accum(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::bmm_nt(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::bmm_nn(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::bmm_tn(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::embedding_fwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::embedding_bwd_accum(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::ce_loss_and_dlogits(Tensor, Tensor, Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::dwconv_causal_fwd(Tensor, Tensor, Tensor, Tensor, int) { no_cuda(); }
void CudaBackend::dwconv_causal_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int) { no_cuda(); }
void CudaBackend::causal_scan_fwd(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::causal_scan_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::sphere_project(Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::sphere_project_bwd(Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::anchor_soft_assign(Tensor, Tensor, Tensor, float, Tensor*) { no_cuda(); }
void CudaBackend::anchor_soft_assign_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::pair_cfd_loss(Tensor, Tensor, int, int, int, float, float, Tensor, Tensor) { no_cuda(); }
void CudaBackend::pair_cf_sens_loss(Tensor, Tensor, Tensor, Tensor, int, int, int, int, float, float, float, float, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::stable_overflow(Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::stable_overflow_bwd(Tensor, Tensor, Tensor, float) { no_cuda(); }
void CudaBackend::ast_dast_soft_agg(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, Tensor) { no_cuda(); }
void CudaBackend::ast_dast_soft_agg_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, Tensor, Tensor) { no_cuda(); }
void CudaBackend::ast_select_neighbors(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int, Tensor) { no_cuda(); }
void CudaBackend::ast_edge_feat(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, Tensor) { no_cuda(); }
void CudaBackend::ast_edge_feat_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int,
                                    Tensor, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::ast_build_reverse_csr(Tensor, int, Tensor, Tensor) { no_cuda(); }
void CudaBackend::ast_agg_fwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int) { no_cuda(); }
void CudaBackend::ast_agg_bwd(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int,
                              Tensor, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::age_select_active(Tensor, int, Tensor) { no_cuda(); }
void CudaBackend::gather_nodes(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::scatter_set_nodes(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::rational_sxpl(Tensor, Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::folding_map(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::overlap_reduce(Tensor, Tensor, Tensor) { no_cuda(); }
void CudaBackend::propagate(Tensor, Tensor, Tensor) { no_cuda(); }
} // namespace sxpl
#endif

#pragma once
// Standard causal multi-head self-attention Transformer baseline (native C++20 tape).
// Trained with BLAPO ONLY (never Adam/AdamW/Adafactor).
#include "core/tensor.hpp"
#include "core/memory.hpp"
#include "core/backend.hpp"
#include "training/autograd.hpp"
#include "training/model_autograd.hpp"
#include "propagation/sxpl4d_model.hpp"
#include <memory>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace sxpl {

struct BaselineConfig {
    int vocab = 24000;
    int d_model = 768;
    int n_layers = 4;
    int n_heads = 12;
    int ffn = 2496;
    int max_seq = 2048;
};

struct BaselineBatch {
    int B = 1, L = 512;
    Tensor tokens_i32, targets_lm_i32;
};

struct BaselineTrainOut {
    double loss_lm = 0.0, acc_lm_top1 = 0.0;
    double fwd_ms = 0.0, bwd_ms = 0.0;
    int64_t tokens_used = 0;
};

struct BaselineEvalOut {
    double loss_lm = 0.0, acc_lm_top1 = 0.0;
    double fwd_ms = 0.0;
};

class BaselineTransformer {
public:
    Backend* b = nullptr;
    BaselineConfig cfg;
    TensorPool pool;
    std::unique_ptr<Arena> act_arena, grad_arena;
    void* d_pos_ids = nullptr;
    void* d_mask_bf16 = nullptr;
    int cached_B = -1, cached_L = -1;
    std::vector<std::array<int64_t, 4>> last_bmm_log;

    void init(Backend* backend, const BaselineConfig& c, uint64_t seed = 20261214ULL,
              bool init_w = true, size_t arena_mb = 6144);
    void set_arena_mb(size_t act_mb, size_t grad_mb) {
        bool is_cpu = (b->type() == DeviceType::CPU);
        act_arena->init(act_mb << 20, is_cpu, b->hip_device_id());
        grad_arena->init(grad_mb << 20, is_cpu, b->hip_device_id());
    }
    void release() {
        if (d_pos_ids && b) { b->free_raw(d_pos_ids); d_pos_ids = nullptr; }
        if (d_mask_bf16 && b) { b->free_raw(d_mask_bf16); d_mask_bf16 = nullptr; }
        act_arena.reset(); grad_arena.reset();
        pool.release();
    }
    ParamTensor* P(const std::string& name) { return pool.find(name); }

    BaselineTrainOut train_step(const BaselineBatch& in, bool read_losses = true);
    BaselineEvalOut eval_loss(const BaselineBatch& in);
    void forward_logits(const BaselineBatch& in, Tensor logits_out);
    std::vector<int32_t> generate_step_tokens(const std::vector<int32_t>& prompt_ids, int max_new,
                                              double temperature, int top_k, uint64_t seed,
                                              double* out_ms_per_tok = nullptr);

private:
    std::map<std::string, ParamTensor*> pcache_;
    ParamTensor* Pm(const std::string& n) {
        auto it = pcache_.find(n);
        if (it != pcache_.end()) return it->second;
        ParamTensor* p = pool.find(n);
        pcache_[n] = p;
        return p;
    }
    friend Autograd::Var build_baseline_forward(BaselineTransformer& m, ModelAutograd& ag, Tensor ids_bs);
    void ensure_mask_pos(int B, int L);
};

Autograd::Var build_baseline_forward(BaselineTransformer& m, ModelAutograd& ag, Tensor ids_bs);

} // namespace sxpl

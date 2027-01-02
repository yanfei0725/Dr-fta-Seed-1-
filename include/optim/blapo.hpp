#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
// Native C++ wrapper for the LOCAL patched SNOR BLAPO HIP DLL (blapo_ffi.dll).
// Direct C-ABI / device-pointer calls from C++: zero Python in training loop,
// zero Adam/AdamW/Adafactor fallback, all state resident on selected HIP GPU.
#include <cstdint>
#include <string>
#include <vector>

namespace sxpl {

using u64 = unsigned long long;

enum class BlapoStepPath {
    Auto = 0,            // prefer SmallINELowLds -> SmallINE -> LargeINE (all pure BLAPO)
    SmallINELowLds = 1,  // v6 fused 1-pass kernel + INE reduce, low LDS (k <= 4096)
    SmallINE = 2,        // fused kernel with LDS cache + INE reduce (k <= 4096)
    LargeINE = 3         // stats -> group_d -> update_ine -> ine_reduce (any k)
};

struct BlapoGroupConfig {
    std::string name = "generic";
    float beta_o = 0.95f;
    float beta_r = 0.95f;
    float eps = 1e-8f;
    float eps_w = 1e-8f;
    float eps_c = 1e-8f;
    float d_safe = 1e-8f;
    float weight_decay = 0.0f;
    float rho = 1.0f;
    float cap_max = 1.0f;
    int block_min = 1024;
    float block_ratio = 1.0f;
    float c_g = 1.2f;
    float c_r = 1.0f;
    float delta_rate = 0.05f;
    float threshold_max = 1.0e3f;
    float tau_s = 0.2f;
    float tau_h = 1.5f;
    float t_min = 1e-3f;
    float kappa = 0.05f;
    float min_delta_cap = 0.01f;
    float zero_init_abs_lr = 1.0f;
    float zero_init_rms = 1e-3f;
    bool zero_init_abs_step = false;

    static BlapoGroupConfig embedding() {
        BlapoGroupConfig c; c.name = "embedding"; c.block_min = 4096;
        c.c_g = 1.2f * 1.2f; c.tau_s = 0.5f; c.tau_h = 2.0f; return c;
    }
    static BlapoGroupConfig propagation() {
        BlapoGroupConfig c; c.name = "propagation"; c.block_min = 2048; return c;
    }
    static BlapoGroupConfig matrix() {
        BlapoGroupConfig c; c.name = "matrix"; c.block_min = 1024; return c;
    }
    static BlapoGroupConfig readout() {
        BlapoGroupConfig c; c.name = "readout"; c.block_min = 1024; return c;
    }
    static BlapoGroupConfig norm_packed() {
        BlapoGroupConfig c; c.name = "norm_packed"; c.kappa = 0.05f * 2.0f;
        c.beta_o = 0.95f; c.beta_r = 0.90f; c.block_min = 1024; return c;
    }
    static BlapoGroupConfig ast_head() {
        BlapoGroupConfig c; c.name = "ast_head"; c.block_min = 1024; return c;
    }
};

struct BlapoParamSpec {
    std::string name;
    int gid = 0;             // 0..G-1 (kernel requires G <= 8)
    float* d_weight = nullptr; // persistent device FP32 weight pointer
    float* d_grad = nullptr;   // persistent device FP32 grad pointer
    int numel = 0;
    int rows = 0, cols = 0;    // rows>=1 & cols>=1 => 2D matrix for k formula; else 1D
    int k_override = 0;        // if >0 force block size k (use <=4096 to stay small-path eligible)
    bool requires_grad = true;
};

struct BlapoSignatureEntry {
    int n = 0, k = 0, gid = 0;
    bool operator==(const BlapoSignatureEntry& o) const {
        return n == o.n && k == o.k && gid == o.gid;
    }
};

class BlapoOptimizer {
public:
    static constexpr int kExpectedVersion = 5 * 1000000 + 20261214; // 25261214

    BlapoOptimizer() = default;
    ~BlapoOptimizer();
    BlapoOptimizer(const BlapoOptimizer&) = delete;
    BlapoOptimizer& operator=(const BlapoOptimizer&) = delete;

    void load_dll(const std::wstring& dll_path, int workers = 8192);
    void build(const std::vector<BlapoGroupConfig>& groups,
               const std::vector<BlapoParamSpec>& params,
               BlapoStepPath path = BlapoStepPath::Auto, int diag_on = 0);

    void set_lr(const std::vector<float>& group_lrs);
    void set_lr(float lr_all);
    void step();
    void synchronize();

    int version() const { return dll_version_; }
    int group_count() const { return G_; }
    int param_count() const { return count_; }
    int total_blocks() const { return total_blocks_; }
    int grid_w() const { return W_; }
    BlapoStepPath active_path() const { return active_path_; }
    int applied_steps() const { return applied_steps_; }
    const std::vector<BlapoSignatureEntry>& signature() const { return signature_; }

    struct StateSnapshot {
        std::vector<BlapoSignatureEntry> signature;
        std::vector<float> v_opt, T, d_opt, d_raw, S_group, S_partial, rcount, rgroup, coef;
        std::vector<uint16_t> v_raw_bf16;
        int applied_steps = 0;
    };
    StateSnapshot export_state() const;
    void import_state(const StateSnapshot& st);
    void recalib_ine();

private:
    void free_device();

    void* dll_handle_ = nullptr;
    int dll_version_ = 0;
    int workers_ = 8192;
    BlapoStepPath active_path_ = BlapoStepPath::LargeINE;
    int diag_on_ = 0;
    int G_ = 0, count_ = 0, total_blocks_ = 0, W_ = 0;

    std::vector<float> hyper_host_;
    // SNOR v1.1.1 host-side optimization: cache the hyper signature so constant-lr
    // steps skip the per-step H2D upload (0.25-0.31 ms -> 0.001 ms in Python mirror).
    uint64_t hyper_sig_ = 0;
    bool hyper_uploaded_ = false;
    std::vector<BlapoGroupConfig> group_cfg_;
    std::vector<BlapoSignatureEntry> signature_;

    void *d_I_ = nullptr, *d_X_ = nullptr, *d_TD_ = nullptr, *d_H_ = nullptr;
    void *d_v_opt_ = nullptr, *d_v_raw_ = nullptr, *d_T_ = nullptr, *d_coef_ = nullptr;
    void *d_d_opt_ = nullptr, *d_d_raw_ = nullptr, *d_d_opt_next_ = nullptr, *d_d_raw_next_ = nullptr;
    void *d_S_group_ = nullptr, *d_S_partial_ = nullptr, *d_rcount_ = nullptr, *d_rgroup_ = nullptr;
    void *d_gfirst_ = nullptr, *d_diag_ = nullptr;

    int total_tiles_ = 0;
    int applied_steps_ = 0;
    bool built_ = false;

    int (*fn_version_)() = nullptr;
    void (*fn_set_workers_)(int) = nullptr;
    void (*fn_ine_init_)(u64, u64, u64, u64, u64, u64, int, int) = nullptr;
    void (*fn_ine_init_tiled_)(u64, u64, u64, u64, u64, u64, u64, int, int) = nullptr;
    void (*fn_step_ine_)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int) = nullptr;
    void (*fn_step_s_ine_)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int) = nullptr;
    void (*fn_step_s_ine_lowlds_)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int) = nullptr;
    void (*fn_set_global_finite_)(int) = nullptr;
};

// CPU reference (test-only) mirroring local native kernel math (Large/Small non-LDS identical math).
void blapo_cpu_reference_step(
    std::vector<std::vector<float>>& weights,
    const std::vector<std::vector<float>>& grads,
    const std::vector<int>& param_rows,
    const std::vector<int>& param_cols,
    const std::vector<BlapoGroupConfig>& groups,
    const std::vector<int>& param_gid,
    std::vector<std::vector<float>>& v_opt,
    std::vector<std::vector<float>>& v_raw,
    std::vector<std::vector<float>>& T_buf,
    std::vector<float>& d_opt, std::vector<float>& d_raw,
    const std::vector<float>& group_lrs,
    const std::vector<int>& k_overrides = {});

} // namespace sxpl

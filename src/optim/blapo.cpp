#include "optim/blapo.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <bit>
#include <windows.h>

namespace sxpl {

#define SXPL_HIP_OK(expr) do { hipError_t _e = (expr); if (_e != hipSuccess) { throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" + std::to_string(__LINE__) + " " + hipGetErrorString(_e)); } } while (0)

static int block_count_for_spec(int numel, int rows, int cols, int block_min, float ratio, int k_override = 0) {
    if (k_override > 0) return k_override;
    if (rows > 0 && cols > 0) {
        int m = rows, r = cols;
        return std::max(block_min, (int)std::ceil(ratio * (double)(m * r) / (double)std::max(1, m + r)));
    }
    return std::max(block_min, numel);
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>((uint32_t)b << 16);
}

void BlapoOptimizer::load_dll(const std::wstring& dll_path, int workers) {
    if (dll_handle_) FreeLibrary((HMODULE)dll_handle_);
    dll_handle_ = LoadLibraryW(dll_path.c_str());
    if (!dll_handle_) {
        throw std::runtime_error("BlapoOptimizer: failed to load local patched blapo_ffi.dll (err=" +
                                 std::to_string(GetLastError()) + ")");
    }
    HMODULE m = (HMODULE)dll_handle_;
    fn_version_ = (int(*)())GetProcAddress(m, "snor_blapo_version");
    fn_set_workers_ = (void(*)(int))GetProcAddress(m, "snor_blapo_set_workers");
    fn_ine_init_ = (void(*)(u64, u64, u64, u64, u64, u64, int, int))GetProcAddress(m, "snor_blapo_ine_init");
    fn_ine_init_tiled_ = (void(*)(u64, u64, u64, u64, u64, u64, u64, int, int))GetProcAddress(m, "snor_blapo_ine_init_tiled");
    fn_step_ine_ = (void(*)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int))GetProcAddress(m, "snor_blapo_step_ine");
    fn_step_s_ine_ = (void(*)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int))GetProcAddress(m, "snor_blapo_step_s_ine");
    fn_step_s_ine_lowlds_ = (void(*)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, int, int, int, int, int))GetProcAddress(m, "snor_blapo_step_s_ine_lowlds");
    fn_set_global_finite_ = (void(*)(int))GetProcAddress(m, "snor_blapo_set_global_finite");
    if (!fn_version_ || !fn_set_workers_ || !fn_ine_init_ || !fn_step_ine_) {
        throw std::runtime_error("BlapoOptimizer: missing required C exports in blapo_ffi.dll");
    }
    dll_version_ = fn_version_();
    if (dll_version_ != kExpectedVersion) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "BlapoOptimizer: DLL version %d != expected local patched v5 %d",
                      dll_version_, kExpectedVersion);
        throw std::runtime_error(buf);
    }
    workers_ = workers > 0 ? workers : 8192;
    fn_set_workers_(workers_);
    if (fn_set_global_finite_) fn_set_global_finite_(0); // resets device gate g_blapo_gfinite=1
}

void BlapoOptimizer::free_device() {
    auto fr = [](void*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fr(d_I_); fr(d_X_); fr(d_TD_); fr(d_H_);
    fr(d_v_opt_); fr(d_v_raw_); fr(d_T_); fr(d_coef_);
    fr(d_d_opt_); fr(d_d_raw_); fr(d_d_opt_next_); fr(d_d_raw_next_);
    fr(d_S_group_); fr(d_S_partial_);
    fr(d_rcount_); fr(d_rgroup_); fr(d_gfirst_); fr(d_diag_);
}

BlapoOptimizer::~BlapoOptimizer() {
    if (built_) free_device();
    if (dll_handle_) FreeLibrary((HMODULE)dll_handle_);
}

void BlapoOptimizer::build(const std::vector<BlapoGroupConfig>& groups,
                           const std::vector<BlapoParamSpec>& params,
                           BlapoStepPath path, int diag_on) {
    if (!dll_handle_) throw std::runtime_error("BlapoOptimizer: call load_dll before build");
    if (built_) { free_device(); built_ = false; }
    group_cfg_ = groups;
    G_ = (int)groups.size();
    if (G_ <= 0 || G_ > 8) throw std::runtime_error("BlapoOptimizer: G must be in [1,8] (native kernel tacc[8] limit)");
    for (const auto& g : groups) if (g.c_g <= 1.0f) throw std::runtime_error("BlapoOptimizer: c_g must be > 1.0");

    std::vector<BlapoParamSpec> active;
    for (const auto& p : params) {
        if (!p.requires_grad || p.numel <= 0) continue;
        if (p.gid < 0 || p.gid >= G_) throw std::runtime_error("BlapoOptimizer: param gid out of range");
        if (!p.d_weight || !p.d_grad) throw std::runtime_error("BlapoOptimizer: null device weight/grad pointer");
        active.push_back(p);
    }
    count_ = (int)active.size();
    if (count_ == 0) throw std::runtime_error("BlapoOptimizer: zero trainable params");
    diag_on_ = diag_on;

    std::vector<u64> host_I(count_ * 6, 0);
    std::vector<int> host_X(count_ * 6, 0);
    std::vector<int> host_gfirst(G_, 0);
    std::vector<float> host_rcount(G_, 0.0f);
    std::vector<bool> seen_g(G_, false);
    signature_.clear();
    signature_.reserve(count_);

    int block_off = 0, max_k = 0;
    for (int t = 0; t < count_; ++t) {
        const auto& p = active[t];
        const auto& g = groups[p.gid];
        int k = block_count_for_spec(p.numel, p.rows, p.cols, g.block_min, g.block_ratio, p.k_override);
        max_k = std::max(max_k, k);
        int nblocks = (p.numel + k - 1) / k;
        host_I[t * 6 + 0] = (u64)p.d_weight;
        host_I[t * 6 + 1] = (u64)p.d_grad;
        host_X[t * 6 + 0] = p.numel;
        host_X[t * 6 + 1] = 0;
        host_X[t * 6 + 2] = k;
        host_X[t * 6 + 3] = nblocks;
        host_X[t * 6 + 4] = block_off;
        host_X[t * 6 + 5] = p.gid;
        if (!seen_g[p.gid]) { host_gfirst[p.gid] = block_off; seen_g[p.gid] = true; }
        host_rcount[p.gid] += (float)p.numel;
        signature_.push_back({p.numel, k, p.gid});
        block_off += nblocks;
    }
    total_blocks_ = block_off;
    W_ = std::max(1, std::min(workers_, total_blocks_));
    bool small_ok = (max_k <= 4096);
    if (path == BlapoStepPath::Auto) {
        if (small_ok && fn_step_s_ine_lowlds_) active_path_ = BlapoStepPath::SmallINELowLds;
        else if (small_ok && fn_step_s_ine_) active_path_ = BlapoStepPath::SmallINE;
        else active_path_ = BlapoStepPath::LargeINE;
    } else {
        if ((path == BlapoStepPath::SmallINE || path == BlapoStepPath::SmallINELowLds) && !small_ok) {
            throw std::runtime_error("BlapoOptimizer: small path requested but max_k > 4096");
        }
        active_path_ = path;
    }
    if (active_path_ == BlapoStepPath::SmallINELowLds && !fn_step_s_ine_lowlds_) active_path_ = BlapoStepPath::SmallINE;
    if (active_path_ == BlapoStepPath::SmallINE && !fn_step_s_ine_) active_path_ = BlapoStepPath::LargeINE;
    if (active_path_ == BlapoStepPath::LargeINE && !fn_step_ine_) throw std::runtime_error("step_ine export missing");

    SXPL_HIP_OK(hipMalloc(&d_v_opt_, sizeof(float) * (size_t)total_blocks_));
    SXPL_HIP_OK(hipMalloc(&d_v_raw_, 2 * (size_t)total_blocks_));
    SXPL_HIP_OK(hipMalloc(&d_T_, sizeof(float) * (size_t)total_blocks_));
    SXPL_HIP_OK(hipMalloc(&d_coef_, sizeof(float) * (size_t)total_blocks_ * 2));
    SXPL_HIP_OK(hipMalloc(&d_d_opt_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_d_raw_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_d_opt_next_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_d_raw_next_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_S_group_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_S_partial_, sizeof(float) * (size_t)G_ * (size_t)W_));
    SXPL_HIP_OK(hipMalloc(&d_rcount_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_rgroup_, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMalloc(&d_gfirst_, sizeof(int) * (size_t)G_));
    size_t diag_floats = diag_on_ ? (size_t)total_blocks_ * 2 : (size_t)total_blocks_;
    SXPL_HIP_OK(hipMalloc(&d_diag_, 2 * diag_floats));

    SXPL_HIP_OK(hipMemset(d_v_opt_, 0, sizeof(float) * (size_t)total_blocks_));
    SXPL_HIP_OK(hipMemset(d_v_raw_, 0, 2 * (size_t)total_blocks_));
    SXPL_HIP_OK(hipMemset(d_d_opt_, 0, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMemset(d_d_raw_, 0, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMemset(d_d_opt_next_, 0, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMemset(d_d_raw_next_, 0, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMemset(d_S_group_, 0, sizeof(float) * (size_t)G_));
    SXPL_HIP_OK(hipMemset(d_S_partial_, 0, sizeof(float) * (size_t)G_ * (size_t)W_));
    SXPL_HIP_OK(hipMemset(d_coef_, 0, sizeof(float) * (size_t)total_blocks_ * 2));
    SXPL_HIP_OK(hipMemcpy(d_gfirst_, host_gfirst.data(), sizeof(int) * G_, hipMemcpyHostToDevice));

    std::vector<float> host_T((size_t)total_blocks_, 1e-3f);
    for (int t = 0; t < count_; ++t) {
        int b_start = host_X[t * 6 + 4];
        int nb = host_X[t * 6 + 3];
        float tmin = groups[host_X[t * 6 + 5]].t_min;
        for (int b = 0; b < nb; ++b) host_T[b_start + b] = tmin;
    }
    SXPL_HIP_OK(hipMemcpy(d_T_, host_T.data(), host_T.size() * sizeof(float), hipMemcpyHostToDevice));

    for (int t = 0; t < count_; ++t) {
        host_I[t * 6 + 2] = (u64)d_v_opt_;
        host_I[t * 6 + 3] = (u64)d_v_raw_;
        host_I[t * 6 + 4] = (u64)d_T_;
        host_I[t * 6 + 5] = (u64)d_coef_;
    }
    SXPL_HIP_OK(hipMalloc(&d_I_, host_I.size() * sizeof(u64)));
    SXPL_HIP_OK(hipMalloc(&d_X_, host_X.size() * sizeof(int)));
    SXPL_HIP_OK(hipMalloc(&d_H_, sizeof(float) * (size_t)G_ * 32));
    SXPL_HIP_OK(hipMemcpy(d_I_, host_I.data(), host_I.size() * sizeof(u64), hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_X_, host_X.data(), host_X.size() * sizeof(int), hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_rcount_, host_rcount.data(), sizeof(float) * G_, hipMemcpyHostToDevice));

    hyper_host_.assign((size_t)G_ * 32, 0.0f);
    set_lr(1e-3f);
    SXPL_HIP_OK(hipMemcpy(d_H_, hyper_host_.data(), hyper_host_.size() * sizeof(float), hipMemcpyHostToDevice));

    const int tile_size = 65536;
    std::vector<int> host_TD;
    for (int t = 0; t < count_; ++t) {
        int n = host_X[t * 6 + 0];
        for (int s = 0; s < n; s += tile_size) {
            host_TD.push_back(t); host_TD.push_back(s);
            host_TD.push_back(std::min(tile_size, n - s)); host_TD.push_back(host_X[t * 6 + 5]);
        }
    }
    total_tiles_ = (int)host_TD.size() / 4;
    SXPL_HIP_OK(hipMalloc(&d_TD_, std::max<size_t>(4, host_TD.size()) * sizeof(int)));
    if (!host_TD.empty()) SXPL_HIP_OK(hipMemcpy(d_TD_, host_TD.data(), host_TD.size() * sizeof(int), hipMemcpyHostToDevice));

    applied_steps_ = 0;
    built_ = true;
    recalib_ine();
    SXPL_HIP_OK(hipDeviceSynchronize());
}

void BlapoOptimizer::recalib_ine() {
    if (!built_) return;
    if (fn_ine_init_tiled_ && total_tiles_ > 0) {
        fn_ine_init_tiled_((u64)d_I_, (u64)d_X_, (u64)d_TD_, (u64)d_H_, (u64)d_S_group_,
                           (u64)d_rcount_, (u64)d_rgroup_, total_tiles_, G_);
    } else {
        fn_ine_init_((u64)d_I_, (u64)d_X_, (u64)d_H_, (u64)d_S_group_,
                     (u64)d_rcount_, (u64)d_rgroup_, count_, G_);
    }
}

void BlapoOptimizer::set_lr(const std::vector<float>& group_lrs) {
    if ((int)group_lrs.size() != G_) throw std::runtime_error("set_lr size != G");
    for (int g = 0; g < G_; ++g) {
        const auto& c = group_cfg_[g];
        float lr = group_lrs[g];
        float wd = c.weight_decay;
        float a_g = std::max(0.0f, std::min(1.0f, 1.0f - lr * wd));
        float* h = &hyper_host_[(size_t)g * 32];
        h[0] = lr; h[1] = c.beta_o; h[2] = c.beta_r; h[3] = c.eps; h[4] = c.eps_c; h[5] = c.d_safe;
        h[6] = a_g; h[7] = c.rho; h[8] = c.cap_max; h[9] = c.t_min; h[10] = c.kappa;
        h[11] = c.tau_s; h[12] = c.tau_h; h[13] = c.delta_rate; h[14] = c.threshold_max;
        h[15] = c.c_g; h[16] = c.c_r; h[17] = 1.0f; h[18] = c.eps_w;
        h[19] = (wd == 0.0f) ? 1.0f : 0.0f;
        h[20] = (c.eps_c == c.eps) ? 1.0f : 0.0f;
        h[21] = 0.0f; h[22] = 0.0f;
        h[23] = c.zero_init_abs_lr; h[24] = c.zero_init_rms; h[25] = c.zero_init_abs_step ? 1.0f : 0.0f;
        h[26] = c.min_delta_cap;
    }
    // SNOR v1.1.1: FNV-1a over hyper bytes; identical lr/config -> zero H2D in step().
    uint64_t sig = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(hyper_host_.data());
    for (size_t i = 0; i < hyper_host_.size() * sizeof(float); ++i) {
        sig ^= (uint64_t)bytes[i];
        sig *= 1099511628211ULL;
    }
    hyper_sig_ = sig;
    hyper_uploaded_ = false;
}

void BlapoOptimizer::set_lr(float lr_all) {
    std::vector<float> v(G_, lr_all);
    set_lr(v);
}

void BlapoOptimizer::step() {
    if (!built_) throw std::runtime_error("BlapoOptimizer: not built");
    // SNOR v1.1.1 host-side cache: a fresh build always uploads once; subsequent
    // steps with unchanged hyper skip the H2D entirely.
    if (!hyper_uploaded_) {
        SXPL_HIP_OK(hipMemcpyAsync(d_H_, hyper_host_.data(), hyper_host_.size() * sizeof(float),
                                   hipMemcpyHostToDevice, (hipStream_t)0));
        hyper_uploaded_ = true;
    }
    if (active_path_ == BlapoStepPath::LargeINE) {
        fn_step_ine_((u64)d_I_, (u64)d_X_, (u64)d_H_, (u64)d_S_partial_, (u64)d_rcount_,
                     (u64)d_rgroup_, (u64)d_S_group_, (u64)d_d_opt_, (u64)d_d_raw_,
                     (u64)d_diag_, count_, G_, total_blocks_, W_, diag_on_);
    } else {
        auto fn = (active_path_ == BlapoStepPath::SmallINELowLds) ? fn_step_s_ine_lowlds_ : fn_step_s_ine_;
        fn((u64)d_I_, (u64)d_X_, (u64)d_H_, (u64)d_S_partial_, (u64)d_rcount_,
           (u64)d_rgroup_, (u64)d_S_group_, (u64)d_d_opt_, (u64)d_d_raw_,
           (u64)d_d_opt_next_, (u64)d_d_raw_next_, (u64)d_gfirst_, (u64)d_diag_,
           count_, G_, total_blocks_, W_, diag_on_);
        std::swap(d_d_opt_, d_d_opt_next_);
        std::swap(d_d_raw_, d_d_raw_next_);
    }
    applied_steps_++;
}

void BlapoOptimizer::synchronize() { SXPL_HIP_OK(hipDeviceSynchronize()); }

BlapoOptimizer::StateSnapshot BlapoOptimizer::export_state() const {
    SXPL_HIP_OK(hipDeviceSynchronize());
    StateSnapshot s;
    s.signature = signature_;
    s.v_opt.resize(total_blocks_); s.T.resize(total_blocks_);
    s.d_opt.resize(G_); s.d_raw.resize(G_);
    s.S_group.resize(G_); s.rcount.resize(G_); s.rgroup.resize(G_);
    s.S_partial.resize((size_t)G_ * (size_t)W_);
    s.v_raw_bf16.resize(total_blocks_);
    s.coef.resize((size_t)total_blocks_ * 2);
    SXPL_HIP_OK(hipMemcpy(s.coef.data(), d_coef_, sizeof(float) * s.coef.size(), hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.v_opt.data(), d_v_opt_, sizeof(float) * total_blocks_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.T.data(), d_T_, sizeof(float) * total_blocks_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.v_raw_bf16.data(), d_v_raw_, 2 * (size_t)total_blocks_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.d_opt.data(), d_d_opt_, sizeof(float) * G_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.d_raw.data(), d_d_raw_, sizeof(float) * G_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.S_partial.data(), d_S_partial_, sizeof(float) * s.S_partial.size(), hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.S_group.data(), d_S_group_, sizeof(float) * G_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.rcount.data(), d_rcount_, sizeof(float) * G_, hipMemcpyDeviceToHost));
    SXPL_HIP_OK(hipMemcpy(s.rgroup.data(), d_rgroup_, sizeof(float) * G_, hipMemcpyDeviceToHost));
    s.applied_steps = applied_steps_;
    return s;
}

void BlapoOptimizer::import_state(const StateSnapshot& st) {
    if (st.signature != signature_) throw std::runtime_error("BlapoOptimizer::import_state signature mismatch");
    SXPL_HIP_OK(hipMemcpy(d_v_opt_, st.v_opt.data(), sizeof(float) * total_blocks_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_T_, st.T.data(), sizeof(float) * total_blocks_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_v_raw_, st.v_raw_bf16.data(), 2 * (size_t)total_blocks_, hipMemcpyHostToDevice));
    if (st.coef.size() == (size_t)total_blocks_ * 2)
        SXPL_HIP_OK(hipMemcpy(d_coef_, st.coef.data(), sizeof(float) * st.coef.size(), hipMemcpyHostToDevice));
    else
        SXPL_HIP_OK(hipMemset(d_coef_, 0, sizeof(float) * (size_t)total_blocks_ * 2));
    SXPL_HIP_OK(hipMemcpy(d_d_opt_, st.d_opt.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_d_raw_, st.d_raw.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_d_opt_next_, st.d_opt.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_d_raw_next_, st.d_raw.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    if (st.S_partial.size() == (size_t)G_ * (size_t)W_)
        SXPL_HIP_OK(hipMemcpy(d_S_partial_, st.S_partial.data(), sizeof(float) * st.S_partial.size(), hipMemcpyHostToDevice));
    else
        SXPL_HIP_OK(hipMemset(d_S_partial_, 0, sizeof(float) * (size_t)G_ * (size_t)W_));
    SXPL_HIP_OK(hipMemcpy(d_S_group_, st.S_group.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_rcount_, st.rcount.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    SXPL_HIP_OK(hipMemcpy(d_rgroup_, st.rgroup.data(), sizeof(float) * G_, hipMemcpyHostToDevice));
    applied_steps_ = st.applied_steps;
}

void blapo_cpu_reference_step(
    std::vector<std::vector<float>>& weights,
    const std::vector<std::vector<float>>& grads,
    const std::vector<int>& param_rows,
    const std::vector<int>& param_cols,
    const std::vector<BlapoGroupConfig>& groups,
    const std::vector<int>& param_gid,
    std::vector<std::vector<float>>& v_opt,
    std::vector<std::vector<float>>& v_raw_bf16_as_f32,
    std::vector<std::vector<float>>& T_buf,
    std::vector<float>& d_opt, std::vector<float>& d_raw,
    const std::vector<float>& group_lrs,
    const std::vector<int>& k_overrides) {
    int G = (int)groups.size();
    std::vector<float> rgroup(G, 0.0f);
    for (int g = 0; g < G; ++g) {
        double ss = 0.0; long long cnt = 0;
        for (size_t q = 0; q < weights.size(); ++q) if (param_gid[q] == g) {
            for (float w : weights[q]) ss += (double)w * (double)w;
            cnt += (long long)weights[q].size();
        }
        rgroup[g] = std::sqrt((float)(ss / std::max(1LL, cnt)) + groups[g].eps_w);
    }
    std::vector<float> d_old_o = d_opt, d_old_r = d_raw;
    std::vector<float> d_new_o(G), d_new_r(G);
    for (int g = 0; g < G; ++g) {
        d_new_o[g] = groups[g].beta_o * d_opt[g] + (1.0f - groups[g].beta_o);
        d_new_r[g] = groups[g].beta_r * d_raw[g] + (1.0f - groups[g].beta_r);
    }
    for (size_t p = 0; p < weights.size(); ++p) {
        int gid = param_gid[p];
        const auto& c = groups[gid];
        int n = (int)weights[p].size();
        int kov = (p < k_overrides.size()) ? k_overrides[p] : 0;
        int k = block_count_for_spec(n, param_rows[p], param_cols[p], c.block_min, c.block_ratio, kov);
        int nb = (n + k - 1) / k;
        if ((int)v_opt[p].size() != nb) {
            v_opt[p].assign(nb, 0.0f); v_raw_bf16_as_f32[p].assign(nb, 0.0f); T_buf[p].assign(nb, c.t_min);
        }
        float lr = group_lrs[gid];
        float ag = std::max(0.0f, std::min(1.0f, 1.0f - lr * c.weight_decay));
        for (int b = 0; b < nb; ++b) {
            int start = b * k, end = std::min(n, start + k), cnt = end - start;
            float Tp = T_buf[p][b], vo = v_opt[p][b], vr = v_raw_bf16_as_f32[p][b];
            float vhat_o = vo / std::max(d_old_o[gid], c.d_safe);
            float vhat_r = vr / std::max(d_old_r[gid], c.d_safe);
            float T_init = std::max(c.t_min, c.kappa * rgroup[gid]);
            float T_target = std::sqrt(std::max(std::max(c.c_g * c.c_g * std::max(vhat_o + c.eps, 0.0f),
                                                        c.c_r * c.c_r * std::max(vhat_r + c.eps, 0.0f)),
                                               T_init * T_init));
            T_target = std::min(T_target, c.threshold_max);
            float T0 = std::max(Tp, c.t_min);
            float T = (T_target > T0) ? std::min(T_target, T0 * (1.0f + c.delta_rate))
                                      : std::max(T_target, T0 * (1.0f - c.delta_rate));
            T = std::min(std::max(T, c.t_min), c.threshold_max);
            double qc = 0, qr = 0, rw2 = 0, sat = 0; bool finite_ok = true;
            for (int i = start; i < end; ++i) {
                float gv = grads[p][i], wv = weights[p][i];
                if (!std::isfinite(gv) || !std::isfinite(wv)) finite_ok = false;
                float gc = std::max(-T, std::min(T, gv));
                qc += (double)gc * gc; qr += (double)gv * gv; rw2 += (double)wv * wv;
                if (std::fabs(gv) > T) sat += 1.0;
            }
            T_buf[p][b] = finite_ok ? T : Tp;
            if (!finite_ok) continue;
            float inv_cnt = 1.0f / (float)std::max(cnt, 1);
            float q_clip = (float)qc * inv_cnt, q_raw = (float)qr * inv_cnt, rw2m = (float)rw2 * inv_cnt;
            float sat_m = (float)sat * inv_cnt;
            float v_opt_n = c.beta_o * vo + (1.0f - c.beta_o) * q_clip;
            float v_raw_n = c.beta_r * vr + (1.0f - c.beta_r) * q_raw;
            v_opt[p][b] = v_opt_n;
            v_raw_bf16_as_f32[p][b] = bf16_to_f32(f32_to_bf16_rne(v_raw_n));
            float vhat = v_opt_n / std::max(d_new_o[gid], c.d_safe);
            float denom = vhat + c.eps, B = denom + c.eps_c;
            float m_u = q_clip / B;
            float A = std::max(rw2m + c.eps_w, c.kappa * c.kappa * rgroup[gid] * rgroup[gid]);
            if (c.min_delta_cap > 0.0f) {
                float mc = c.min_delta_cap / std::max(c.rho, 1e-6f);
                A = std::max(A, mc * mc);
            }
            float dcap2 = c.rho * c.rho * A;
            float s_mul = 1.0f;
            if (c.eps_c == c.eps) {
                bool active = (q_clip > dcap2 * (denom + c.eps_c));
                if (!active) s_mul = 1.0f / std::sqrt(B);
                else {
                    float dcap = c.rho * std::sqrt(A);
                    s_mul = std::min(dcap / std::sqrt(std::max(q_clip + c.eps_c * B, 0.0f)),
                                     c.cap_max / std::sqrt(std::max(B, 0.0f)));
                }
            } else {
                float cc = (m_u <= dcap2) ? 1.0f : (c.rho * std::sqrt(A) / std::sqrt(std::max(m_u + c.eps_c, 0.0f)));
                s_mul = std::min(cc, c.cap_max) / std::sqrt(std::max(denom + c.eps, 0.0f));
            }
            if (c.zero_init_abs_step) {
                float zrw = std::sqrt(std::max(rw2m + c.eps_w, 0.0f));
                if (zrw < c.zero_init_rms) {
                    float zdcap = c.zero_init_abs_lr * std::sqrt(std::max(m_u, 0.0f));
                    float zc = (m_u <= zdcap * zdcap) ? 1.0f : (zdcap / std::sqrt(std::max(m_u + c.eps_c, 0.0f)));
                    s_mul = std::min(zc, c.cap_max) / std::sqrt(std::max(denom + c.eps, 0.0f));
                }
            }
            bool alert = (sat_m > c.tau_s && (v_raw_n + c.eps > c.tau_h * std::max(v_opt_n + c.eps, c.eps)));
            s_mul *= 1.0f - 0.5f * (alert ? 1.0f : 0.0f);
            float step_scale = lr * s_mul;
            for (int i = start; i < end; ++i) {
                float gc = std::max(-T, std::min(T, grads[p][i]));
                float wv = weights[p][i];
                weights[p][i] = (c.weight_decay == 0.0f) ? (wv - step_scale * gc) : (wv * ag - step_scale * gc);
            }
        }
    }
    for (int g = 0; g < G; ++g) { d_opt[g] = d_new_o[g]; d_raw[g] = d_new_r[g]; }
}

} // namespace sxpl

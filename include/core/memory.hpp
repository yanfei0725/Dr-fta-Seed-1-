#pragma once
#include "core/tensor.hpp"
#include <vector>
#include <unordered_map>
#include <string>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <cstring>

namespace sxpl {

// Bump-pointer GPU/CPU Arena for activations & temporary buffers (zero hipMalloc in loop).
class Arena {
public:
    Arena() = default;
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void init(size_t capacity_bytes, bool is_cpu, int hip_device = -1, class Backend* owner = nullptr);
    void bind_backend(class Backend* owner) { owner_backend_ = owner; }
    class Backend* owner_backend() const { return owner_backend_; }
    int device_id() const { return hip_device_; }
    Tensor alloc(int64_t numel, DType dt);
    template <typename T>
    Tensor alloc_vec(std::initializer_list<int64_t> shp) {
        DType dt = (sizeof(T) == 2 ? DType::BF16 : DType::F32);
        if constexpr (std::is_same_v<T, int32_t>) dt = DType::I32;
        return alloc(product(std::vector<int64_t>(shp)), dt).view(std::vector<int64_t>(shp));
    }
    Tensor alloc_shape(const std::vector<int64_t>& shp, DType dt) {
        return alloc(product(shp), dt).view(shp);
    }
    size_t mark() const { return offset_; }
    void restore(size_t m) { if (m > offset_) throw std::runtime_error("Arena restore forward"); offset_ = m; }
    void reset() { offset_ = 0; peak_bytes_ = 0; }
    size_t peak_bytes() const { return peak_bytes_; }
    size_t capacity() const { return capacity_; }
    size_t used() const { return offset_; }
    bool is_cpu() const { return is_cpu_; }
    void release();

private:
    void* raw_base_ = nullptr;
    void* base_ = nullptr;
    size_t capacity_ = 0, offset_ = 0, peak_bytes_ = 0;
    bool is_cpu_ = false;
    int hip_device_ = -1;
    class Backend* owner_backend_ = nullptr;
};

// Persistent storage for model master weights (FP32), gradients (FP32) and BF16 weight shadows.
struct ParamTensor {
    std::string name;
    std::vector<int64_t> shape;
    int64_t numel = 0;
    float* w_f32 = nullptr;      // persistent master weights (BLAPO updates these)
    float* dw_f32 = nullptr;     // persistent FP32 gradients
    uint16_t* w_bf16 = nullptr;  // BF16 shadow for tensor-core GEMMs
    int gid = 0;                 // BLAPO hyperparameter group id
    bool is_2d = false;          // 2D logical matrix for BLAPO block splitting
    int rows = 0, cols = 0;
    std::string module;          // module label for budget report
};

class TensorPool {
public:
    ~TensorPool();
    void init(bool is_cpu, int hip_device = -1);
    ParamTensor* add_param(const std::string& name, std::vector<int64_t> shape,
                           int gid = 1, const std::string& module = "misc",
                           int is_2d = -1, int rows_override = 0, int cols_override = 0);
    ParamTensor* find(const std::string& name);
    const ParamTensor* find(const std::string& name) const;
    std::vector<ParamTensor*>& params() { return params_; }
    const std::vector<ParamTensor*>& params() const { return params_; }
    int64_t total_params() const;
    void refresh_bf16_shadows(class Backend* backend);
    void zero_grads(class Backend* backend);
    void release();

private:
    std::vector<ParamTensor*> params_;
    std::unordered_map<std::string, ParamTensor*> by_name_;
    bool is_cpu_ = false;
    int hip_device_ = -1;
};

} // namespace sxpl

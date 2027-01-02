#include "core/memory.hpp"
#include "core/backend.hpp"
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif
#include <cstring>

namespace sxpl {

Arena::~Arena() { release(); }

void Arena::init(size_t capacity_bytes, bool is_cpu, int hip_device, Backend* owner) {
    release();
    is_cpu_ = is_cpu;
    hip_device_ = hip_device;
    owner_backend_ = owner;
    offset_ = 0;
    peak_bytes_ = 0;
    size_t rounded = ((capacity_bytes + 511) / 512) * 512;
    capacity_ = rounded;
    if (is_cpu) {
        raw_base_ = std::malloc(rounded + 1024);
        if (!raw_base_) throw std::bad_alloc();
        uintptr_t aligned = ((uintptr_t)raw_base_ + 511) & ~uintptr_t(511);
        base_ = reinterpret_cast<void*>(aligned);
    } else {
        // N13: bind allocation to the owning backend/device; assert device ID consistency.
        if (owner_backend_) {
            if (hip_device >= 0 && owner_backend_->hip_device_id() != hip_device)
                throw std::runtime_error("Arena owner backend device mismatch");
        }
        int cur_dev = -1;
        hipGetDevice(&cur_dev);
        if (hip_device >= 0 && cur_dev != hip_device)
            throw std::runtime_error("Arena init HIP device mismatch: expected " + std::to_string(hip_device) + " current " + std::to_string(cur_dev));
        Backend* alloc_b = owner_backend_ ? owner_backend_ : BackendFactory::create(DeviceType::HIP);
        raw_base_ = alloc_b->malloc_raw(rounded);
        base_ = raw_base_;
        if (!base_) throw std::bad_alloc();
    }
}

void Arena::release() {
    if (raw_base_) {
        if (is_cpu_) {
            std::free(raw_base_);
        } else {
            if (hip_device_ >= 0) {
                int cur_dev = -1; hipGetDevice(&cur_dev);
                if (cur_dev != hip_device_) throw std::runtime_error("Arena release on wrong HIP device: allocated=" + std::to_string(hip_device_) + " current=" + std::to_string(cur_dev));
            }
            Backend* free_b = owner_backend_ ? owner_backend_ : BackendFactory::create(DeviceType::HIP);
            free_b->free_raw(raw_base_);
        }
        raw_base_ = nullptr;
        base_ = nullptr;
    }
    capacity_ = offset_ = peak_bytes_ = 0;
}

Tensor Arena::alloc(int64_t numel, DType dt) {
    size_t raw_bytes = (size_t)numel * dtype_size(dt);
    size_t aligned = (raw_bytes + 511) & ~size_t(511);
    if (offset_ + aligned > capacity_) {
        throw std::runtime_error("Arena out of memory: requested " + std::to_string(aligned) +
                                 " used=" + std::to_string(offset_) + " cap=" + std::to_string(capacity_));
    }
    void* p = reinterpret_cast<uint8_t*>(base_) + offset_;
    offset_ += aligned;
    if (offset_ > peak_bytes_) peak_bytes_ = offset_;
    return Tensor(p, dt, {numel}, is_cpu_);
}

TensorPool::~TensorPool() { release(); }

void TensorPool::init(bool is_cpu, int hip_device) {
    release();
    is_cpu_ = is_cpu;
    hip_device_ = hip_device;
}

ParamTensor* TensorPool::add_param(const std::string& name, std::vector<int64_t> shape,
                                   int gid, const std::string& module,
                                   int is_2d, int rows_override, int cols_override) {
    if (by_name_.count(name)) throw std::runtime_error("Duplicate param name: " + name);
    ParamTensor* p = new ParamTensor();
    p->name = name;
    p->shape = shape;
    p->numel = product(shape);
    p->gid = gid;
    p->module = module;
    if (is_2d >= 0) {
        p->is_2d = (is_2d == 1);
        p->rows = rows_override > 0 ? rows_override : (shape.size() >= 1 ? (int)shape[0] : 1);
        p->cols = cols_override > 0 ? cols_override : (shape.size() >= 2 ? (int)shape[1] : (int)p->numel);
    } else {
        p->is_2d = (shape.size() == 2);
        p->rows = p->is_2d ? (int)shape[0] : 0;
        p->cols = p->is_2d ? (int)shape[1] : (int)p->numel;
    }
    size_t nbytes_f32 = (size_t)p->numel * 4;
    if (is_cpu_) {
        p->w_f32 = reinterpret_cast<float*>(std::calloc((size_t)p->numel, 4));
        p->dw_f32 = reinterpret_cast<float*>(std::calloc((size_t)p->numel, 4));
        p->w_bf16 = reinterpret_cast<uint16_t*>(std::calloc((size_t)p->numel, 2));
    } else {
        Backend* b = BackendFactory::create(DeviceType::HIP);
        p->w_f32 = reinterpret_cast<float*>(b->malloc_raw(nbytes_f32));
        p->dw_f32 = reinterpret_cast<float*>(b->malloc_raw(nbytes_f32));
        p->w_bf16 = reinterpret_cast<uint16_t*>(b->malloc_raw((size_t)p->numel * 2));
        b->memset_raw(p->w_f32, 0, nbytes_f32);
        b->memset_raw(p->dw_f32, 0, nbytes_f32);
        b->memset_raw(p->w_bf16, 0, (size_t)p->numel * 2);
    }
    if (!p->w_f32 || !p->dw_f32 || !p->w_bf16) throw std::bad_alloc();
    params_.push_back(p);
    by_name_[name] = p;
    return p;
}

ParamTensor* TensorPool::find(const std::string& name) {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
}
const ParamTensor* TensorPool::find(const std::string& name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
}

int64_t TensorPool::total_params() const {
    int64_t n = 0;
    for (auto p : params_) n += p->numel;
    return n;
}

void TensorPool::refresh_bf16_shadows(Backend* backend) {
    if (is_cpu_) {
        for (auto p : params_) {
            for (int64_t i = 0; i < p->numel; ++i) p->w_bf16[i] = Backend::f32_to_bf16_bits(p->w_f32[i]);
        }
    } else {
        for (auto p : params_) {
            Tensor src(p->w_f32, DType::F32, {p->numel}, false);
            Tensor dst(p->w_bf16, DType::BF16, {p->numel}, false);
            backend->cast_f32_to_bf16(src, dst);
        }
    }
}

void TensorPool::zero_grads(Backend* backend) {
    if (is_cpu_) {
        for (auto p : params_) std::memset(p->dw_f32, 0, (size_t)p->numel * 4);
    } else {
        for (auto p : params_) backend->memset_raw(p->dw_f32, 0, (size_t)p->numel * 4);
    }
}

void TensorPool::release() {
    for (auto p : params_) {
        if (is_cpu_) {
            std::free(p->w_f32); std::free(p->dw_f32); std::free(p->w_bf16);
        } else {
            Backend* b = BackendFactory::create(DeviceType::HIP);
            b->free_raw(p->w_f32); b->free_raw(p->dw_f32); b->free_raw(p->w_bf16);
        }
        delete p;
    }
    params_.clear();
    by_name_.clear();
}

} // namespace sxpl

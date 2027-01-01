#include "core/backend.hpp"
#include "../../backends/hip/hip_backend.hpp"
#include "../../backends/cpu/cpu_backend.hpp"
#include "../../backends/cuda/cuda_backend.hpp"
#include <stdexcept>

namespace sxpl {
Backend* BackendFactory::create(DeviceType t) {
    static HipBackend* hip_singleton = nullptr;
    static CpuBackend* cpu_singleton = nullptr;
    switch (t) {
        case DeviceType::HIP:
            if (!hip_singleton) hip_singleton = new HipBackend();
            return hip_singleton;
        case DeviceType::CPU:
            if (!cpu_singleton) cpu_singleton = new CpuBackend();
            return cpu_singleton;
        case DeviceType::CUDA:
        default:
            throw std::runtime_error("CUDA backend unavailable on this build (AMD ROCm machine; source under backends/cuda guarded by SXPL4D_ENABLE_CUDA, untested)");
    }
}
} // namespace sxpl

#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <initializer_list>
#include <stdexcept>
#include <numeric>
#include <algorithm>

namespace sxpl {

enum class DType : int { F32 = 0, BF16 = 1, I32 = 2 };

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: return 4;
        case DType::BF16: return 2;
        case DType::I32: return 4;
    }
    return 4;
}

struct Tensor {
    void* ptr = nullptr;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    bool is_cpu = false;

    Tensor() = default;
    Tensor(void* p, DType dt, std::vector<int64_t> shp, bool cpu = false)
        : ptr(p), dtype(dt), shape(std::move(shp)), is_cpu(cpu) {}

    int64_t numel() const {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
    int64_t nbytes() const { return numel() * (int64_t)dtype_size(dtype); }
    int rank() const { return (int)shape.size(); }
    int64_t dim(int i) const { return shape.at(i); }

    template <typename T> T* data() const { return reinterpret_cast<T*>(ptr); }

    Tensor view(std::vector<int64_t> new_shape) const {
        Tensor t = *this;
        int64_t n = 1; for (auto s : new_shape) n *= s;
        if (numel() != 0 && n != numel()) throw std::runtime_error("Tensor::view numel mismatch");
        t.shape = std::move(new_shape);
        return t;
    }
    Tensor slice_rows(int64_t start_row, int64_t n_rows) const {
        if (rank() < 2) throw std::runtime_error("slice_rows needs rank>=2");
        int64_t row_elems = numel() / shape[0];
        Tensor t = *this;
        t.ptr = reinterpret_cast<uint8_t*>(ptr) + start_row * row_elems * dtype_size(dtype);
        t.shape[0] = n_rows;
        if (start_row < 0 || start_row + n_rows > shape[0]) throw std::runtime_error("slice_rows out of range");
        return t;
    }
    bool valid() const { return ptr != nullptr && numel() > 0; }
};

inline int64_t product(const std::vector<int64_t>& s) {
    int64_t n = 1; for (auto x : s) n *= x; return n;
}

} // namespace sxpl

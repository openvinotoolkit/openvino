// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <ostream>

#include "intel_gpu/runtime/layout.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"

namespace cldnn {
namespace cudnn {

// Fail-fast wrappers: the stringified call, the source location and the backend error string
// are part of the exception, so a failure in the prepare stage is actionable without a debugger.
#define OV_CUDA_CHECK(expr)                                                                                                   \
    do {                                                                                                                      \
        cudaError_t ov_cuda_status_ = (expr);                                                                                 \
        if (ov_cuda_status_ != cudaSuccess) {                                                                                 \
            OPENVINO_THROW("[GPU] " #expr " failed at ", __FILE__, ":", __LINE__, ": ", cudaGetErrorString(ov_cuda_status_)); \
        }                                                                                                                     \
    } while (0)

#define OV_CU_CHECK(expr)                                                                                                                       \
    do {                                                                                                                                        \
        CUresult ov_cu_status_ = (expr);                                                                                                        \
        if (ov_cu_status_ != CUDA_SUCCESS) {                                                                                                    \
            const char* ov_cu_err_ = nullptr;                                                                                                   \
            (void)cuGetErrorString(ov_cu_status_, &ov_cu_err_);                                                                                 \
            OPENVINO_THROW("[GPU] " #expr " failed at ", __FILE__, ":", __LINE__, ": ", ov_cu_err_ ? ov_cu_err_ : "unknown CUDA driver error"); \
        }                                                                                                                                       \
    } while (0)

#define OV_CUDNN_CHECK(expr)                                                                                                    \
    do {                                                                                                                        \
        cudnnStatus_t ov_cudnn_status_ = (expr);                                                                                \
        if (ov_cudnn_status_ != CUDNN_STATUS_SUCCESS) {                                                                         \
            OPENVINO_THROW("[GPU] " #expr " failed at ", __FILE__, ":", __LINE__, ": ", cudnnGetErrorString(ov_cudnn_status_)); \
        }                                                                                                                       \
    } while (0)

// cudnn_frontend reports errors through error_t, not exceptions.
#define OV_CUDNN_FE_CHECK(expr)                                                                                             \
    do {                                                                                                                    \
        auto ov_cudnn_fe_status_ = (expr);                                                                                  \
        if (!ov_cudnn_fe_status_.is_good()) {                                                                               \
            OPENVINO_THROW("[GPU] " #expr " failed at ", __FILE__, ":", __LINE__, ": ", ov_cudnn_fe_status_.get_message()); \
        }                                                                                                                   \
    } while (0)

/// @brief Pushes a CUDA context for the lifetime of the object and restores the previous one.
/// cuDNN plans and handles belong to the context they were created in, so every host-side cuDNN call
/// has to run under the context of the device being used.
class cu_context_guard {
public:
    explicit cu_context_guard(CUcontext ctx) {
        OV_CU_CHECK(cuCtxGetCurrent(&prev));
        OV_CU_CHECK(cuCtxSetCurrent(ctx));
    }

    ~cu_context_guard() {
        // Restore unconditionally: a null prev means the thread had no current context, and
        // cuCtxSetCurrent(nullptr) puts it back into that state instead of leaking ctx.
        (void)cuCtxSetCurrent(prev);
    }

    cu_context_guard(const cu_context_guard&) = delete;
    cu_context_guard& operator=(const cu_context_guard&) = delete;

private:
    CUcontext prev = nullptr;
};

/// @brief 4-D tensor descriptor in cuDNN's BHSD notation (batch, head, sequence, head size).
struct bhsd_desc {
    int64_t b = 0;
    int64_t h = 0;
    int64_t s = 0;
    int64_t d = 0;
    std::array<int64_t, 4> stride = {0, 0, 0, 0};
};

inline std::ostream& operator<<(std::ostream& os, const bhsd_desc& d) {
    os << "dim=[" << d.b << "," << d.h << "," << d.s << "," << d.d << "] stride=[" << d.stride[0] << "," << d.stride[1] << "," << d.stride[2] << ","
       << d.stride[3] << "]";
    return os;
}

inline cudnn_frontend::DataType_t to_fe_data_type(ov::element::Type t) {
    switch (t) {
    case ov::element::f16:
        return cudnn_frontend::DataType_t::HALF;
    case ov::element::bf16:
        return cudnn_frontend::DataType_t::BFLOAT16;
    case ov::element::f32:
        return cudnn_frontend::DataType_t::FLOAT;
    default:
        OPENVINO_THROW("[GPU] cuDNN does not support data type ", t);
    }
}

constexpr int64_t round_up(int64_t v, int64_t m) {
    return m > 0 ? ((v + m - 1) / m) * m : v;
}

/// @brief Tensor uids shared by the cuDNN graphs. The values are internal to the graphs, but they must
/// stay stable: a uid is how a graph slot is bound to a device pointer at execution time.
enum class sdpa_uid : int64_t {
    q = 1,
    k = 2,
    v = 3,
    o = 4,
    seq_len_q = 7,
    seq_len_kv = 8,
    page_table_k = 9,
    page_table_v = 10,
};

inline int64_t uid_value(sdpa_uid u) {
    return static_cast<int64_t>(u);
}

namespace validate {

inline bool all_types_are(std::initializer_list<const layout*> layouts, ov::element::Type t) {
    for (const auto* l : layouts) {
        if (l->data_type != t) {
            return false;
        }
    }
    return true;
}

inline bool has_static_zero_dim(const layout& l) {
    if (l.is_dynamic()) {
        return false;
    }
    const auto& shape = l.get_partial_shape();
    return std::any_of(shape.begin(), shape.end(), [](const ov::Dimension& d) {
        return d.is_static() && d.get_length() == 0;
    });
}

// cuDNN accesses raw device pointers, so a padded buffer would be read at the wrong offset.
inline bool has_any_padding(const layout& l) {
    return static_cast<bool>(l.data_padding) || l.data_padding.is_dynamic();
}

inline bool has_lower_padding(const layout& l) {
    const auto& lower = l.data_padding._lower_size;
    return std::any_of(lower.begin(), lower.end(), [](ov::Dimension::value_type v) {
        return v > 0;
    });
}

// Head size accepted by the cuDNN scaled dot product attention graphs. Every head size must be a
// multiple of 8 for the f16 vectorized kernels; the upper bound is the largest head size whose graph
// both NVIDIA GPUs of the project build and match the reference (see the report of the PA port).
// Paged attention is stricter: paged_attention_inst requires a multiple of the 16-token block size, so
// a head size that is only 8-aligned never reaches this backend.
constexpr int64_t max_head_dim = 512;

inline bool head_dim_supported(int64_t d) {
    return d > 0 && d % 8 == 0 && d <= max_head_dim;
}

}  // namespace validate
}  // namespace cudnn
}  // namespace cldnn

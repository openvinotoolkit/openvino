// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "nodes/kernels/x64/jit_kernel_base.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

struct PhiloxUniformConfig {
    // f32, f16, bf16, i32 or i64
    ov::element::Type out_prc;
    uint64_t global_seed = 0LU;
    uint64_t op_seed = 0LU;
};

// Philox (TensorFlow alignment) uniform generator shared by RandomUniform and Multinomial.
// Uses the JIT kernel on x64 and the scalar implementation elsewhere.
class PhiloxUniformExecutor {
public:
    // The (n, counter) position in the Philox sequence.
    using State = std::pair<uint64_t, uint64_t>;

    explicit PhiloxUniformExecutor(const PhiloxUniformConfig& config);

    // Splits the work between threads for the given output size. Call it whenever the size changes.
    void update(uint64_t output_elements_count);

    // Writes output_elements_count (from update) values of out_prc in [min, min + range) to dst.
    // min and range point to values of out_prc. Returns the state for the next call.
    State execute(void* dst, const void* min, const void* range, const State& prev_state) const;

    // Implementation type of the JIT kernel or impl_desc_type::undef for the scalar implementation.
    [[nodiscard]] impl_desc_type getJitImplType() const;

private:
    struct ThreadParams {
        uint64_t work_amount = 0LU;
        uint64_t dst_shift = 0LU;
        uint64_t n_shift = 0LU;
        uint64_t step = 0LU;
    };

    ov::element::Type m_out_prc;
    uint64_t m_global_seed = 0LU;
    uint64_t m_op_seed = 0LU;

    uint64_t m_output_elements_count = 0LU;
    uint64_t m_skip_count = 0LU;
    int32_t m_threads_num = 1;
    std::vector<ThreadParams> m_thread_params;

    std::shared_ptr<kernel::JitKernelBase> m_jit_kernel;
};

}  // namespace ov::intel_cpu

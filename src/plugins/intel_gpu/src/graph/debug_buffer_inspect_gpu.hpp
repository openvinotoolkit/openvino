// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// GPU statistics kernel for OV_GPU_VALIDATE_OUTPUT_BUFFER.
//
// One standalone OpenCL kernel per data type (f32, f16, bf16, i8, u8) is built once per network, on the first use, and
// released with the network. The layout arrives at runtime in a small parameter buffer written by the host, so dynamic
// shapes never trigger a rebuild. Each work-group reduces its strided share of the elements and writes one partial record;
// the host merges the partial records in work-group order (deterministic, no float atomics).

#ifdef GPU_DEBUG_CONFIG

#    include <cstdint>
#    include <memory>
#    include <string>

#    include "debug_buffer_inspect.hpp"
#    include "intel_gpu/runtime/memory.hpp"
#    include "intel_gpu/runtime/stream.hpp"

namespace cldnn {

class engine;
struct buffer_stats_compiled_kernels;

/// @brief Computes the statistics of the output buffers of one network on the GPU.
class buffer_inspect_gpu_context {
public:
    /// @p eng: engine of the network. @p enable_large_allocations: config of the network (kernel build option).
    buffer_inspect_gpu_context(engine& eng, bool enable_large_allocations);
    ~buffer_inspect_gpu_context();
    buffer_inspect_gpu_context(const buffer_inspect_gpu_context&) = delete;
    buffer_inspect_gpu_context& operator=(const buffer_inspect_gpu_context&) = delete;

    /// @brief Computes the statistics of @p mem (already reinterpreted to the data layout, allocated by the engine of the
    /// network) on the GPU. @p formula == nullptr: packed buffer of @p packed_count elements (memory order), otherwise the
    /// not packed layout (image layouts never get here: they are never packed and buffer_offset_formula rejects them).
    /// Waits for completion (stream.finish()). Never throws. Not thread safe: the network execution is serialized.
    /// @return false with @p reason (a short, layer independent text) if the GPU path cannot be used.
    bool run(const memory::ptr& mem, stream& stream, const buffer_offset_formula* formula, int64_t packed_count, buffer_range_result& res, std::string& reason);

private:
    engine& m_engine;
    const bool m_enable_large_allocations;
    std::unique_ptr<const buffer_stats_compiled_kernels> m_compiled;
    memory::ptr m_params_mem;    // buffer_stats_params (kernel input)
    memory::ptr m_partials_mem;  // buffer_stats_partial[buffer_stats_max_groups] (kernel output)
};

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// GPU statistics kernel for OV_GPU_VALIDATE_OUTPUT_BUFFER.
//
// One standalone OpenCL kernel per data type (f32, f16, bf16, i8, u8) is built once per engine and shared by the
// networks of that engine (released with the last of them, see buffer_stats_compiled_kernels). The layout
// arrives at runtime in a small parameter buffer written by the host, so dynamic shapes
// never trigger a rebuild. Each work-group reduces its strided share of the elements and writes one partial record;
// the host merges the partial records in work-group order (deterministic, no float atomics).

#ifdef GPU_DEBUG_CONFIG

#    include <cstddef>
#    include <cstdint>
#    include <memory>
#    include <mutex>
#    include <string>

#    include "debug_buffer_inspect.hpp"
#    include "intel_gpu/runtime/kernel.hpp"
#    include "intel_gpu/runtime/layout.hpp"
#    include "intel_gpu/runtime/memory.hpp"
#    include "intel_gpu/runtime/stream.hpp"

namespace cldnn {

class engine;
struct buffer_stats_compiled_kernels;

// ---- Kernel ABI (identical layout on host and device, see impls/ocl_v2/debug_buffer_inspect_stats.cl) ----
//
// The kernel enumerates the elements in memory order by counting over the terms of buffer_offset_formula, sorted by
// pitch (term 0 = smallest pitch). Each term t has an index v_t in [0, size_t). For the element at (v_0, ..., v_{n-1}):
//   memory offset        = base + sum_t v_t * pitch_t
//   coord[dim_t]         = sum_t v_t * divisor_t (sum over the terms of that dim)
//   logical order index  = sum_t v_t * logical_order_mul_t

/// @brief One term of buffer_offset_formula as used by the kernel.
struct buffer_stats_term {
    int64_t pitch;
    int64_t logical_order_mul;  // divisor * (logical order stride of the dim)
    int32_t size;               // number of index values of the term (>= 1)
    int32_t divisor;            // coordinate step of one index value (term divisor)
    int32_t step;               // index of this term in the global work size (enumeration step, see buffer_stats_set_step)
    int32_t check_slot;         // -1: no block fill check, else index into check_limit
};

/// @brief Kernel input: layout of the buffer.
struct buffer_stats_params {
    static constexpr int32_t max_terms = 8;
    static constexpr int32_t max_checks = 4;
    int64_t total;                    // number of enumerated elements (packed: element count, else product of term sizes)
    int64_t base;                     // memory offset of the first element
    int64_t check_limit[max_checks];  // logical size of a blocked dim; an element is valid iff its coord < limit
    int32_t n_terms;                  // 0: packed buffer, element e is at offset base + e and its order index is e
    buffer_stats_term terms[max_terms];
};

/// @brief Kernel output: partial result of one work-group. order index = memory index (packed) or logical order index
/// (otherwise).
struct buffer_stats_partial {
    static constexpr int64_t none = INT64_MAX;
    int64_t inf_count;
    int64_t nan_count;
    int64_t first_bad;   // smallest order index of an inf/nan (none: no inf/nan)
    int64_t first_zero;  // smallest order index of a zero (none: no zero)
    float val_min;       // finite minimum (FLT_MAX if there is no finite element)
    float val_max;       // finite maximum (-FLT_MAX if there is no finite element)
    int32_t first_bad_is_inf;
    int32_t first_zero_negative;
};

static_assert(sizeof(buffer_stats_term) == 32, "buffer_stats_term layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_term, size) == 16 && offsetof(buffer_stats_term, check_slot) == 28, "layout mismatch");
static_assert(sizeof(buffer_stats_params) == 56 + 32 * buffer_stats_params::max_terms, "buffer_stats_params layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_params, n_terms) == 48 && offsetof(buffer_stats_params, terms) == 56, "layout mismatch");
static_assert(sizeof(buffer_stats_partial) == 48, "buffer_stats_partial layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_partial, val_min) == 32 && offsetof(buffer_stats_partial, first_zero_negative) == 44, "layout mismatch");

/// Upper bound of the number of work-groups (= partial records) of one launch.
constexpr int64_t buffer_stats_max_groups = 1024;
/// Minimal number of elements per work-item used to choose the number of work-groups.
constexpr int64_t buffer_stats_min_elems_per_item = 16;

/// @brief Fills @p params for a buffer. @p formula == nullptr: packed buffer of @p packed_count elements.
/// @return false with @p reason if the layout cannot be handled by the kernel (too many terms / blocked dims).
bool build_buffer_stats_params(const buffer_offset_formula* formula, int64_t packed_count, buffer_stats_params& params, std::string& reason);

/// @brief Number of work-groups for @p total enumerated elements (depends only on @p total and @p wg_size).
int64_t buffer_stats_num_groups(int64_t total, int64_t wg_size);

/// @brief Sets the term steps of @p params for a launch of @p global_size work-items: @p global_size split into term
/// indices, so a work-item advances to its next element by one carry add per term (no division in the kernel loop).
void buffer_stats_set_step(buffer_stats_params& params, int64_t global_size);

/// @brief Merges partial records in work-group order into @p res (count = @p count logical elements).
void buffer_stats_merge_partials(const buffer_stats_partial* partials, int64_t n_groups, int64_t count, buffer_range_result& res);

/// @brief Data types the GPU statistics kernel supports (same set as the host path).
bool buffer_stats_gpu_supports(data_types dt);

/// @brief Per network (per stream) state of the GPU statistics path: a reference to the per engine compiled kernels,
/// kernel objects cloned from them (kernel argument state is per object) and the params / partials buffers (allocated
/// outside the memory pool).
class buffer_inspect_gpu_context {
public:
    buffer_inspect_gpu_context() = default;
    buffer_inspect_gpu_context(const buffer_inspect_gpu_context&) = delete;
    buffer_inspect_gpu_context& operator=(const buffer_inspect_gpu_context&) = delete;

    /// @brief Computes the statistics of @p mem (already reinterpreted to the data layout) on the GPU.
    /// @p formula == nullptr: packed buffer of @p packed_count elements (memory order), otherwise the not packed layout.
    /// Waits for completion (stream.finish()). Never throws.
    /// @return false with @p reason (a short, layer independent text) if the GPU path cannot be used.
    bool run(const memory::ptr& mem, stream& stream, const buffer_offset_formula* formula, int64_t packed_count, buffer_range_result& res, std::string& reason);

private:
    std::mutex m_mutex;
    engine* m_engine = nullptr;
    std::shared_ptr<const buffer_stats_compiled_kernels> m_compiled;
    static constexpr size_t n_kernels = 5;  // one per supported data type
    kernel::ptr m_kernels[n_kernels];
    int64_t m_wg_size = 0;
    memory::ptr m_params_mem;    // buffer_stats_params (kernel input)
    memory::ptr m_partials_mem;  // buffer_stats_partial[buffer_stats_max_groups] (kernel output)
};

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG

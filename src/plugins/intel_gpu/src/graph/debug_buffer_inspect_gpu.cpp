// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "debug_buffer_inspect_gpu.hpp"

#ifdef GPU_DEBUG_CONFIG

#    include <algorithm>
#    include <atomic>
#    include <cstddef>
#    include <cstring>
#    include <vector>

#    include "impls/ocl/kernels_cache.hpp"
#    include "impls/ocl_v2/utils/kernels_db.hpp"
#    include "intel_gpu/graph/kernel_impl_params.hpp"
#    include "intel_gpu/runtime/debug_configuration.hpp"
#    include "intel_gpu/runtime/device.hpp"
#    include "intel_gpu/runtime/engine.hpp"
#    include "intel_gpu/runtime/execution_config.hpp"
#    include "intel_gpu/runtime/kernel_args.hpp"

namespace cldnn {

namespace {

// ---- Kernel ABI (identical layout on host and device) ----
// The enumeration formula and the field meanings are documented in impls/ocl_v2/debug_buffer_inspect_stats.cl.

struct buffer_stats_term {
    int64_t pitch;
    int64_t logical_order_mul;
    int32_t size;
    int32_t divisor;
    int32_t step;
    int32_t index_of_dim_with_block_fill;
};

struct buffer_stats_params {
    static constexpr int32_t max_terms = 8;            // BUFFER_STATS_MAX_TERMS
    static constexpr int32_t max_block_fill_dims = 2;  // BUFFER_STATS_MAX_BLOCK_FILL_DIMS
    int64_t total;
    int64_t base;
    int64_t logical_size_of_dim_with_block_fill[max_block_fill_dims];
    int32_t n_terms;
    buffer_stats_term terms[max_terms];
};

struct buffer_stats_partial {
    static constexpr int64_t none = INT64_MAX;  // BUFFER_STATS_NONE
    int64_t inf_count;
    int64_t nan_count;
    int64_t first_bad;
    float val_min;
    float val_max;
    int32_t first_bad_is_inf;
};

static_assert(sizeof(buffer_stats_term) == 32, "buffer_stats_term layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_term, size) == 16 && offsetof(buffer_stats_term, index_of_dim_with_block_fill) == 28, "layout mismatch");
static_assert(sizeof(buffer_stats_params) == 40 + 32 * buffer_stats_params::max_terms, "buffer_stats_params layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_params, n_terms) == 32 && offsetof(buffer_stats_params, terms) == 40, "layout mismatch");
static_assert(sizeof(buffer_stats_partial) == 40, "buffer_stats_partial layout must match the OpenCL struct");
static_assert(offsetof(buffer_stats_partial, val_min) == 24 && offsetof(buffer_stats_partial, first_bad_is_inf) == 32, "layout mismatch");

// Upper bound of the number of work-groups (= partial records) of one launch.
constexpr int64_t buffer_stats_max_groups = 1024;
// Minimal number of elements per work-item used to choose the number of work-groups.
constexpr int64_t buffer_stats_min_elems_per_item = 16;

// Data type variants of the kernel (impls/ocl_v2/debug_buffer_inspect_stats.cl), selected by the BUFFER_STATS_* jit macros
struct type_variant {
    data_types dt;
    const char* suffix;
    const char* load;  // BUFFER_STATS_LOAD(ptr, off): float value (float types) or int value (integer types)
    bool is_int;
};

const type_variant type_variants[] = {
    {data_types::f32, "f32", "(((__global const float*)(P))[(OFF)])", false},
    {data_types::f16, "f16", "vload_half((OFF), (__global const half*)(P))", false},
    {data_types::bf16, "bf16", "as_float(((uint)((__global const ushort*)(P))[(OFF)]) << 16)", false},
    {data_types::i8, "i8", "((int)((__global const char*)(P))[(OFF)])", true},
    {data_types::u8, "u8", "((int)((__global const uchar*)(P))[(OFF)])", true},
};
constexpr size_t n_type_variants = sizeof(type_variants) / sizeof(type_variants[0]);

int type_variant_index(data_types dt) {
    for (size_t i = 0; i < n_type_variants; ++i) {
        if (type_variants[i].dt == dt) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void warn_kernel_failure_once(const std::string& reason) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER] WARNING: GPU statistics kernel failed (" << reason << "), falling back to host path" << std::endl;
    }
}

}  // namespace

/// Kernels compiled for one network (owned by its buffer_inspect_gpu_context, released with it).
struct buffer_stats_compiled_kernels {
    bool failed = false;
    std::string reason;
    kernel::ptr kernels[n_type_variants];
    int64_t wg_size = 0;
};

namespace {

std::unique_ptr<const buffer_stats_compiled_kernels> compile_stats_kernels(engine& eng, bool enable_large_allocations) {
    auto entry = std::make_unique<buffer_stats_compiled_kernels>();
    try {
        const auto& info = eng.get_device_info();
        // Bytes of local memory per work-item used by the reduction (one buffer_stats_partial)
        constexpr int64_t local_bytes_per_item = sizeof(buffer_stats_partial);
        int64_t wg = 256;
        while (wg > 1 && (static_cast<uint64_t>(wg) > info.max_work_group_size || static_cast<uint64_t>(wg * local_bytes_per_item) > info.max_local_mem_size)) {
            wg /= 2;
        }
        const std::string kernel_source(ov::intel_gpu::ocl::SourcesDB::get_kernel_template("debug_buffer_inspect_stats"));
        std::vector<std::shared_ptr<kernel_string>> sources;
        for (const auto& v : type_variants) {
            auto src = std::make_shared<kernel_string>();
            src->entry_point = std::string("buffer_stats_") + v.suffix;
            src->jit = std::string("#define BUFFER_STATS_ENTRY ") + src->entry_point + "\n#define BUFFER_STATS_WG_SIZE " + std::to_string(wg) +
                       "\n#define BUFFER_STATS_IS_INT " + (v.is_int ? "1" : "0") + "\n#define BUFFER_STATS_LOAD(P, OFF) " + v.load + "\n";
            src->str = kernel_source;
            src->undefs = "#undef BUFFER_STATS_ENTRY\n#undef BUFFER_STATS_WG_SIZE\n#undef BUFFER_STATS_IS_INT\n#undef BUFFER_STATS_LOAD\n";
            if (info.vendor_id == INTEL_VENDOR_ID && enable_large_allocations) {
                src->options = "-cl-intel-greater-than-4GB-buffer-required";
            }
            src->batch_compilation = true;
            sources.push_back(src);
        }
        ExecutionConfig config;
        kernels_cache cache(eng, config, 0);
        kernel_impl_params params;
        auto compiled = cache.compile(params, sources);
        OPENVINO_ASSERT(compiled.size() == 1, "unexpected compile result");
        for (const auto& k : compiled.begin()->second) {
            OPENVINO_ASSERT(k.second < n_type_variants && k.first, "unexpected kernel index");
            entry->kernels[k.second] = k.first;
        }
        for (const auto& k : entry->kernels) {
            OPENVINO_ASSERT(k != nullptr, "kernel missing");
        }
        entry->wg_size = wg;
    } catch (const std::exception& e) {
        entry->failed = true;
        entry->reason = std::string("kernel build failed: ") + e.what();
        warn_kernel_failure_once(entry->reason);
    } catch (...) {
        entry->failed = true;
        entry->reason = "kernel build failed";
        warn_kernel_failure_once(entry->reason);
    }
    return entry;
}

// Fills params for a buffer. formula == nullptr: packed buffer of packed_count elements.
// Returns false with reason if the layout cannot be handled by the kernel (too many terms / dims with block fill, too large dims /
// buffer).
bool build_buffer_stats_params(const buffer_offset_formula* formula, int64_t packed_count, buffer_stats_params& params, std::string& reason) {
    std::memset(&params, 0, sizeof(params));
    for (auto& size : params.logical_size_of_dim_with_block_fill) {
        size = INT64_MAX;
    }
    if (formula == nullptr) {
        params.total = packed_count;
        return true;
    }
    if (formula->num_terms() > buffer_stats_params::max_terms) {
        reason = "too many terms";
        return false;
    }

    int64_t logical_order_stride[buffer_offset_formula::n_logical_dims] = {};
    int64_t stride = 1;
    for (int32_t d = buffer_offset_formula::n_logical_dims - 1; d >= 0; --d) {
        logical_order_stride[d] = stride;
        stride *= formula->dim(d);
    }

    struct term_tmp {
        buffer_stats_term term;
        int32_t dim_idx;
    };
    std::vector<term_tmp> terms;
    constexpr int64_t max_term_size = int64_t{1} << 30;
    for (int32_t t = 0; t < formula->num_terms(); ++t) {
        const auto& term = formula->terms()[t];
        const int64_t dim_size = formula->dim(term.dim_idx);
        const int64_t size = term.modulo != 0 ? term.modulo : (dim_size + term.divisor - 1) / term.divisor;
        if (size < 1 || size > max_term_size || term.divisor < 1 || term.divisor > max_term_size) {
            reason = "dimension too large";
            return false;
        }
        term_tmp tt{};
        tt.dim_idx = term.dim_idx;
        tt.term.pitch = term.pitch;
        tt.term.logical_order_mul = term.divisor * logical_order_stride[term.dim_idx];
        tt.term.size = static_cast<int32_t>(size);
        tt.term.divisor = static_cast<int32_t>(term.divisor);
        tt.term.index_of_dim_with_block_fill = -1;
        terms.push_back(tt);
    }

    int64_t total = 1;
    for (const auto& tt : terms) {
        if (total > (int64_t{1} << 62) / tt.term.size) {
            reason = "buffer too large";
            return false;
        }
        total *= tt.term.size;
    }

    // from_layout() splits each dim into an exact mixed radix decomposition of its index: the divisor of a term is the
    // product of the sizes of the inner terms of the same dim (e.g. fsv4: fsv has divisor 1, fs has divisor 4).
    // The product of the term sizes (span) is the dim size rounded up to the block size: if it is larger than the dim size,
    // the last block is partially filled and the dim has block fill.
    int32_t n_dims_with_block_fill = 0;
    for (int32_t d = 0; d < buffer_offset_formula::n_logical_dims; ++d) {
        int64_t span = 1;  // product of the term sizes of dim d (<= total, no overflow)
        for (const auto& tt : terms) {
            if (tt.dim_idx == d) {
                span *= tt.term.size;
            }
        }
        if (span < formula->dim(d)) {
            reason = "unsupported term structure";  // defensive only: from_layout() always covers the whole dim
            return false;
        }
        if (span != formula->dim(d)) {
            if (n_dims_with_block_fill >= buffer_stats_params::max_block_fill_dims) {
                // Not reached with the current formats: a new format needs a larger BUFFER_STATS_MAX_BLOCK_FILL_DIMS
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true, std::memory_order_relaxed)) {
                    GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER] WARNING: layout has more than " << buffer_stats_params::max_block_fill_dims
                                   << " dims with block fill, falling back to host path (increase BUFFER_STATS_MAX_BLOCK_FILL_DIMS)" << std::endl;
                }
                reason = "too many dims with block fill";
                return false;
            }
            params.logical_size_of_dim_with_block_fill[n_dims_with_block_fill] = formula->dim(d);
            for (auto& tt : terms) {
                if (tt.dim_idx == d) {
                    tt.term.index_of_dim_with_block_fill = n_dims_with_block_fill;
                }
            }
            ++n_dims_with_block_fill;
        }
    }

    // The kernel numbers the terms from the innermost one (term 0 = pitch 1), the reverse of buffer_offset_formula
    std::reverse(terms.begin(), terms.end());
    for (size_t t = 0; t < terms.size(); ++t) {
        params.terms[t] = terms[t].term;
    }
    params.n_terms = static_cast<int32_t>(terms.size());
    params.base = formula->base();
    params.total = total;
    if (params.n_terms == 0) {
        // single element tensor: one term of size 1
        params.n_terms = 1;
        params.terms[0] = buffer_stats_term{0, 0, 1, 1, 0, -1};
        params.total = 1;
    }
    return true;
}

// Number of work-groups for total enumerated elements (depends only on total and wg_size).
int64_t buffer_stats_num_groups(int64_t total, int64_t wg_size) {
    const int64_t per_group = wg_size * buffer_stats_min_elems_per_item;
    const int64_t groups = (total + per_group - 1) / per_group;
    return std::min<int64_t>(std::max<int64_t>(groups, 1), buffer_stats_max_groups);
}

// Sets the step of each term: global_size (the advance of a work-item per iteration) split into term indices.
void buffer_stats_set_step(buffer_stats_params& params, int64_t global_size) {
    int64_t g = global_size;
    for (int32_t t = 0; t < params.n_terms; ++t) {
        const int64_t size = params.terms[t].size;
        params.terms[t].step = static_cast<int32_t>(g % size);
        g /= size;
    }
}

// Merges the partial records into res in work-group order.
void buffer_stats_merge_partials(const buffer_stats_partial* partials, int64_t n_groups, int64_t count, buffer_range_result& res) {
    res = buffer_range_result{};
    res.count = count;
    int64_t first_bad = buffer_stats_partial::none;
    for (int64_t g = 0; g < n_groups; ++g) {
        const auto& p = partials[g];
        if (p.val_min < res.val_min) {
            res.val_min = p.val_min;
        }
        if (p.val_max > res.val_max) {
            res.val_max = p.val_max;
        }
        res.inf_count += p.inf_count;
        res.nan_count += p.nan_count;
        if (p.first_bad < first_bad) {
            first_bad = p.first_bad;
            res.bad_is_inf = p.first_bad_is_inf != 0;
        }
    }
    if (first_bad != buffer_stats_partial::none) {
        res.bad_index = first_bad;
    }
    report_zero_min_max_as_positive(res);
}

}  // namespace

buffer_inspect_gpu_context::buffer_inspect_gpu_context(engine& eng, bool enable_large_allocations)
    : m_engine(eng),
      m_enable_large_allocations(enable_large_allocations) {}

buffer_inspect_gpu_context::~buffer_inspect_gpu_context() = default;

bool buffer_inspect_gpu_context::run(const memory::ptr& mem,
                                     stream& stream,
                                     const buffer_offset_formula* formula,
                                     int64_t packed_count,
                                     buffer_range_result& res,
                                     std::string& reason) {
    try {
        if (!mem || mem->get_allocation_type() == allocation_type::unknown) {
            reason = "memory has no device buffer";
            return false;
        }
        const int type_index = type_variant_index(mem->get_layout().data_type);
        if (type_index < 0) {
            reason = "unsupported data type";  // defensive only: the caller filters the data types
            return false;
        }
        engine& eng = m_engine;
        // Not yet validated on Level Zero / SYCL
        if (eng.runtime_type() != runtime_types::ocl) {
            reason = "runtime is not OpenCL";
            return false;
        }

        const int64_t count = formula != nullptr ? formula->num_logical_elems() : packed_count;
        if (count == 0) {
            res = buffer_range_result{};
            return true;
        }
        buffer_stats_params params;
        if (!build_buffer_stats_params(formula, packed_count, params, reason)) {
            return false;
        }

        if (!m_compiled) {
            m_compiled = compile_stats_kernels(eng, m_enable_large_allocations);
        }
        if (m_compiled->failed) {
            reason = m_compiled->reason;
            return false;
        }
        if (!m_params_mem || !m_partials_mem) {
            const auto alloc_type = eng.supports_allocation(allocation_type::usm_host) ? allocation_type::usm_host : allocation_type::cl_mem;
            auto allocate_bytes = [&](size_t bytes) {
                return eng.allocate_memory(layout(ov::PartialShape{static_cast<int64_t>(bytes)}, data_types::u8, format::bfyx), alloc_type, false);
            };
            m_params_mem = allocate_bytes(sizeof(buffer_stats_params));
            m_partials_mem = allocate_bytes(static_cast<size_t>(buffer_stats_max_groups) * sizeof(buffer_stats_partial));
        }

        const int64_t wg_size = m_compiled->wg_size;
        const int64_t n_groups = buffer_stats_num_groups(params.total, wg_size);
        buffer_stats_set_step(params, n_groups * wg_size);

        const bool host_accessible = m_params_mem->get_allocation_type() == allocation_type::usm_host;
        if (host_accessible) {
            std::memcpy(m_params_mem->buffer_ptr(), &params, sizeof(params));
        } else {
            m_params_mem->copy_from(stream, &params, 0, 0, sizeof(params), true);
        }

        kernel_arguments_desc desc;
        desc.workGroups.global = {static_cast<size_t>(n_groups * wg_size), 1, 1};
        desc.workGroups.local = {static_cast<size_t>(wg_size), 1, 1};
        desc.arguments = {{argument_desc::Types::INPUT, 0}, {argument_desc::Types::INPUT, 1}, {argument_desc::Types::OUTPUT, 0}};
        desc.layerID = "validate_output_buffer_stats";
        kernel_arguments_data args;
        args.inputs.push_back(mem);
        args.inputs.push_back(m_params_mem);
        args.outputs.push_back(m_partials_mem);

        auto& kern = *m_compiled->kernels[type_index];
        stream.set_arguments(kern, desc, args);
        stream.enqueue_kernel(kern, desc, args, {}, true);
        stream.finish();

        std::vector<buffer_stats_partial> partials(static_cast<size_t>(n_groups));
        const size_t partials_bytes = partials.size() * sizeof(buffer_stats_partial);
        if (host_accessible) {
            std::memcpy(partials.data(), m_partials_mem->buffer_ptr(), partials_bytes);
        } else {
            m_partials_mem->copy_to(stream, partials.data(), 0, 0, partials_bytes, true);
        }
        buffer_stats_merge_partials(partials.data(), n_groups, count, res);
        return true;
    } catch (const std::exception& e) {
        reason = std::string("kernel execution failed: ") + e.what();
        warn_kernel_failure_once(reason);
    } catch (...) {
        reason = "kernel execution failed";
        warn_kernel_failure_once(reason);
    }
    return false;
}

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG

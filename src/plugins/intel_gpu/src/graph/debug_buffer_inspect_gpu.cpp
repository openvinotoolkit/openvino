// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "debug_buffer_inspect_gpu.hpp"

#ifdef GPU_DEBUG_CONFIG

#    include <algorithm>
#    include <atomic>
#    include <cstring>
#    include <map>
#    include <utility>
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

// Bytes of local memory per work-item used by the reduction (one buffer_stats_partial)
constexpr int64_t local_bytes_per_item = sizeof(buffer_stats_partial);

void warn_gpu_fallback_once(const std::string& reason) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER] WARNING: GPU statistics kernel failed (" << reason << "), falling back to host path" << std::endl;
    }
}

std::shared_ptr<const buffer_stats_compiled_kernels> compile_stats_kernels(engine& eng, void* context, bool enable_large_allocations);

}  // namespace

/// Kernels compiled for one engine. Owned (std::shared_ptr) by the buffer_inspect_gpu_context of every network that uses
/// them, so they (and the OpenCL program / context they retain) are released together with the last such network.
struct buffer_stats_compiled_kernels {
    void* context = nullptr;  // user context handle of the engine at compile time
    bool enable_large_allocations = false;
    bool failed = false;
    std::string reason;
    kernel::ptr kernels[n_type_variants];
    int64_t wg_size = 0;
};

namespace {

// Kernels shared between the networks of one engine. Only weak references are kept here, so the cache never owns OpenCL
// objects (nothing is released at static destruction time, nothing outlives the last network using it). An entry can
// be alive only while a network of that engine holds it, and its kernels retain the OpenCL context, so the context
// handle can't be reused meanwhile: an engine whose address was reused is detected by the different context handle.
// The map is intentionally leaked to stay usable from destructors running at process exit.
struct stats_kernels_cache {
    std::mutex mutex;
    std::map<std::pair<const engine*, bool>, std::weak_ptr<const buffer_stats_compiled_kernels>> entries;
};

stats_kernels_cache& get_stats_kernels_cache() {
    static auto* cache = new stats_kernels_cache();
    return *cache;
}

std::shared_ptr<const buffer_stats_compiled_kernels> get_compiled_kernels(engine& eng) {
    auto& cache = get_stats_kernels_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    void* context = eng.get_user_context(eng.runtime_type());
    const bool large_alloc = eng.get_enable_large_allocations();
    for (auto it = cache.entries.begin(); it != cache.entries.end();) {
        it = it->second.expired() ? cache.entries.erase(it) : std::next(it);
    }
    auto& entry = cache.entries[{&eng, large_alloc}];
    if (auto compiled = entry.lock()) {
        if (compiled->context == context && compiled->enable_large_allocations == large_alloc) {
            return compiled;
        }
    }
    auto compiled = compile_stats_kernels(eng, context, large_alloc);
    entry = compiled;
    return compiled;
}

std::shared_ptr<const buffer_stats_compiled_kernels> compile_stats_kernels(engine& eng, void* context, bool enable_large_allocations) {
    auto entry = std::make_shared<buffer_stats_compiled_kernels>();
    entry->context = context;
    entry->enable_large_allocations = enable_large_allocations;
    try {
        const auto& info = eng.get_device_info();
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
        warn_gpu_fallback_once(entry->reason);
    } catch (...) {
        entry->failed = true;
        entry->reason = "kernel build failed";
        warn_gpu_fallback_once(entry->reason);
    }
    return entry;
}

bool is_plain_buffer(const memory& mem) {
    switch (mem.get_allocation_type()) {
    case allocation_type::cl_mem:
    case allocation_type::usm_host:
    case allocation_type::usm_shared:
    case allocation_type::usm_device:
        return !mem.get_layout().format.is_image_2d();
    default:
        return false;
    }
}

}  // namespace

bool buffer_stats_gpu_supports(data_types dt) {
    return type_variant_index(dt) >= 0;
}

bool build_buffer_stats_params(const buffer_offset_formula* formula, int64_t packed_count, buffer_stats_params& params, std::string& reason) {
    std::memset(&params, 0, sizeof(params));
    for (auto& limit : params.check_limit) {
        limit = INT64_MAX;
    }
    if (formula == nullptr) {
        params.total = std::max<int64_t>(packed_count, 0);
        return true;
    }
    if (formula->num_logical_elems() == 0) {
        params.total = 0;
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
        tt.term.check_slot = -1;
        terms.push_back(tt);
    }

    // The terms of each dim must form an exact mixed radix decomposition of the logical index
    // (divisors 1, s0, s0*s1, ... for sizes s0, s1, ...; only the outermost may exceed the dim size -> block fill check)
    int32_t n_checks = 0;
    for (int32_t d = 0; d < buffer_offset_formula::n_logical_dims; ++d) {
        std::vector<const term_tmp*> of_dim;
        for (const auto& tt : terms) {
            if (tt.dim_idx == d) {
                of_dim.push_back(&tt);
            }
        }
        if (of_dim.empty()) {
            if (formula->dim(d) > 1) {
                reason = "unsupported term structure";
                return false;
            }
            continue;
        }
        std::sort(of_dim.begin(), of_dim.end(), [](const term_tmp* a, const term_tmp* b) {
            return a->term.divisor < b->term.divisor;
        });
        int64_t expected_divisor = 1;
        for (const auto* tt : of_dim) {
            if (tt->term.divisor != expected_divisor) {
                reason = "unsupported term structure";
                return false;
            }
            expected_divisor *= tt->term.size;
            if (expected_divisor > (int64_t{1} << 40)) {
                reason = "dimension too large";
                return false;
            }
        }
        if (expected_divisor < formula->dim(d)) {
            reason = "unsupported term structure";
            return false;
        }
        if (expected_divisor != formula->dim(d)) {
            if (n_checks >= buffer_stats_params::max_checks) {
                reason = "too many blocked dims";
                return false;
            }
            params.check_limit[n_checks] = formula->dim(d);
            for (auto& tt : terms) {
                if (tt.dim_idx == d) {
                    tt.term.check_slot = n_checks;
                }
            }
            ++n_checks;
        }
    }

    std::stable_sort(terms.begin(), terms.end(), [](const term_tmp& a, const term_tmp& b) {
        return a.term.pitch < b.term.pitch;
    });
    int64_t total = 1;
    for (size_t t = 0; t < terms.size(); ++t) {
        params.terms[t] = terms[t].term;
        if (total > (int64_t{1} << 62) / terms[t].term.size) {
            reason = "buffer too large";
            return false;
        }
        total *= terms[t].term.size;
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

int64_t buffer_stats_num_groups(int64_t total, int64_t wg_size) {
    const int64_t per_group = wg_size * buffer_stats_min_elems_per_item;
    const int64_t groups = (total + per_group - 1) / per_group;
    return std::min<int64_t>(std::max<int64_t>(groups, 1), buffer_stats_max_groups);
}

void buffer_stats_set_step(buffer_stats_params& params, int64_t global_size) {
    int64_t g = global_size;
    for (int32_t t = 0; t < params.n_terms; ++t) {
        const int64_t size = params.terms[t].size;
        params.terms[t].step = static_cast<int32_t>(g % size);
        g /= size;
    }
}

void buffer_stats_merge_partials(const buffer_stats_partial* partials, int64_t n_groups, int64_t count, buffer_range_result& res) {
    res = buffer_range_result{};
    res.count = count;
    int64_t first_bad = buffer_stats_partial::none;
    int64_t first_zero = buffer_stats_partial::none;
    bool zero_negative = false;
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
        if (p.first_zero < first_zero) {
            first_zero = p.first_zero;
            zero_negative = p.first_zero_negative != 0;
        }
    }
    if (first_bad != buffer_stats_partial::none) {
        res.bad_index = first_bad;
        return;
    }
    res.bad_is_inf = false;
    // Same as the host path: the sign of a zero min/max is the one of the first zero in order
    if (first_zero != buffer_stats_partial::none) {
        const float zero = zero_negative ? -0.0F : 0.0F;
        if (res.val_min == 0.0F) {
            res.val_min = zero;
        }
        if (res.val_max == 0.0F) {
            res.val_max = zero;
        }
    }
}

bool buffer_inspect_gpu_context::run(const memory::ptr& mem,
                                     stream& stream,
                                     const buffer_offset_formula* formula,
                                     int64_t packed_count,
                                     buffer_range_result& res,
                                     std::string& reason) {
    static_assert(n_kernels == n_type_variants, "one kernel object per data type variant");
    try {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!mem || mem->get_engine() == nullptr) {
            reason = "no memory";
            return false;
        }
        const int type_index = type_variant_index(mem->get_layout().data_type);
        if (type_index < 0) {
            reason = "unsupported data type";
            return false;
        }
        engine& eng = *mem->get_engine();
        if (eng.runtime_type() != runtime_types::ocl) {
            reason = "runtime is not OpenCL";
            return false;
        }
        if (!is_plain_buffer(*mem)) {
            reason = "memory is not a plain device buffer";
            return false;
        }

        buffer_stats_params params;
        if (!build_buffer_stats_params(formula, packed_count, params, reason)) {
            return false;
        }
        const int64_t count = formula != nullptr ? formula->num_logical_elems() : packed_count;
        if (params.total == 0 || count == 0) {
            res = buffer_range_result{};
            return true;
        }

        if (m_engine != &eng) {
            m_engine = &eng;
            for (auto& k : m_kernels) {
                k.reset();
            }
            m_params_mem.reset();
            m_partials_mem.reset();
            m_compiled.reset();
        } else if (m_compiled && m_compiled->enable_large_allocations != eng.get_enable_large_allocations()) {
            for (auto& k : m_kernels) {
                k.reset();
            }
            m_compiled.reset();
        }
        if (!m_compiled) {
            m_compiled = get_compiled_kernels(eng);
        }
        if (m_compiled->failed) {
            reason = m_compiled->reason;
            return false;
        }
        if (!m_kernels[type_index]) {
            // Per network clone: kernel argument state is per kernel object (concurrent streams)
            m_kernels[type_index] = m_compiled->kernels[type_index]->clone(false);
            m_wg_size = m_compiled->wg_size;
        }
        if (!m_params_mem || !m_partials_mem) {
            const auto alloc_type = eng.supports_allocation(allocation_type::usm_host) ? allocation_type::usm_host : allocation_type::cl_mem;
            auto allocate_bytes = [&](size_t bytes) {
                return eng.allocate_memory(layout(ov::PartialShape{static_cast<int64_t>(bytes)}, data_types::u8, format::bfyx), alloc_type, false);
            };
            m_params_mem = allocate_bytes(sizeof(buffer_stats_params));
            m_partials_mem = allocate_bytes(static_cast<size_t>(buffer_stats_max_groups) * sizeof(buffer_stats_partial));
        }

        const int64_t n_groups = buffer_stats_num_groups(params.total, m_wg_size);
        buffer_stats_set_step(params, n_groups * m_wg_size);

        const bool host_accessible = m_params_mem->get_allocation_type() == allocation_type::usm_host;
        if (host_accessible) {
            std::memcpy(m_params_mem->buffer_ptr(), &params, sizeof(params));
        } else {
            m_params_mem->copy_from(stream, &params, 0, 0, sizeof(params), true);
        }

        kernel_arguments_desc desc;
        desc.workGroups.global = {static_cast<size_t>(n_groups * m_wg_size), 1, 1};
        desc.workGroups.local = {static_cast<size_t>(m_wg_size), 1, 1};
        desc.arguments = {{argument_desc::Types::INPUT, 0}, {argument_desc::Types::INPUT, 1}, {argument_desc::Types::OUTPUT, 0}};
        desc.layerID = "validate_output_buffer_stats";
        kernel_arguments_data args;
        args.inputs.push_back(mem);
        args.inputs.push_back(m_params_mem);
        args.outputs.push_back(m_partials_mem);

        auto& kern = *m_kernels[type_index];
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
        warn_gpu_fallback_once(reason);
    } catch (...) {
        reason = "kernel execution failed";
        warn_gpu_fallback_once(reason);
    }
    return false;
}

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG

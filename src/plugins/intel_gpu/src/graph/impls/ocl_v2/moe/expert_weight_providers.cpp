// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expert_weight_providers.hpp"

#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// moe_otd_runtime.hpp is not self-contained: it relies on cldnn graph/runtime
// types (typed_primitive_inst, data_type_traits) being visible at include time.
// primitive_ocl_base.hpp is the established prelude that brings them in.
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "moe_otd_runtime.hpp"

namespace ov::intel_gpu::ocl::moe {

namespace {

// Writes one MOE_OTD_LOAD_TRACE row when the acquisition returns, however it returns
class LoadTrace {
public:
    LoadTrace(const std::string& layer, const char* call, size_t requested)
        : _enabled(moe_otd::load_trace_enabled()),
          _row{layer, call, requested, 0, 0, 0, 0, 0, 0},
          _start(_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    LoadTrace(const LoadTrace&) = delete;
    LoadTrace& operator=(const LoadTrace&) = delete;
    ~LoadTrace() {
        if (_enabled) {
            _row.load_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _start).count());
            moe_otd::load_trace(_row);
        }
    }

    void hit() {
        _row.hits++;
    }
    // Before the expert's reads are submitted
    void miss(const std::vector<moe_otd::SlicedTensor>& tensors, size_t index, const std::filesystem::path& weights_path) {
        _row.misses++;
        for (const auto& tensor : tensors) {
            if (!tensor.source) {
                _row.bytes += tensor.slice_size;
                if (_enabled && _row.cached_bytes >= 0) {
                    const auto cached = moe_otd::page_cache_bytes(weights_path, tensor.file_offset + index * tensor.slice_size, tensor.slice_size);
                    _row.cached_bytes = cached < 0 ? -1 : _row.cached_bytes + cached;
                }
            }
        }
    }
    void fallback() {
        _row.call = "fallback";
    }
    uint64_t* read_ns() {
        return &_row.read_ns;
    }

private:
    bool _enabled;
    moe_otd::LoadTraceRow _row;
    std::chrono::steady_clock::time_point _start;
};

}  // namespace

bool is_per_expert(const cldnn::layout& layout, size_t num_expert) {
    return layout.is_static() && layout.count() > 1 && !layout.get_shape().empty() && layout.get_shape()[0] == num_expert;
}

bool has_contiguous_expert_slices(const cldnn::layout& layout, size_t num_expert) {
    return cldnn::format::is_simple_data_format(layout.format) && layout.format.order().front() == 'b' && layout.bytes_count() % num_expert == 0;
}

cldnn::layout get_slot_layout(const cldnn::layout& input, size_t capacity, size_t num_expert) {
    OPENVINO_ASSERT(has_contiguous_expert_slices(input, num_expert), "OTD: expert slices of ", input.to_short_string(), " are not contiguous");
    auto slots_shape = input.get_shape();
    slots_shape[0] = capacity;
    return cldnn::layout(slots_shape, input.data_type, input.format);
}

std::optional<ExpertSlotLease> ResidentExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                      const RoutedWeightViews& /*inputs*/,
                                                                                      const RoutedWeightViews& /*slots*/,
                                                                                      cldnn::stream& /*stream*/) {
    // Resident: identity mapping, always succeeds.
    return std::vector<size_t>(experts.begin(), experts.end());
}

size_t ResidentExpertWeightProvider::acquire_one(uint32_t expert,
                                                 const RoutedWeightViews& /*inputs*/,
                                                 const RoutedWeightViews& /*slots*/,
                                                 cldnn::stream& /*stream*/) {
    return expert;
}

OffloadExpertWeightProvider::OffloadExpertWeightProvider(size_t capacity,
                                                         const cldnn::MOECompressed::Config& config,
                                                         std::vector<size_t> weight_bin_offsets,
                                                         std::filesystem::path weights_path)
    : _capacity(capacity),
      _config(config),
      _weight_bin_offsets(std::move(weight_bin_offsets)),
      _weights_path(std::move(weights_path)),
      _cache(std::make_shared<LRUCache>(capacity)),
      _weight_reader(_weights_path) {}

void OffloadExpertWeightProvider::bind(cldnn::moe_weights& /*resident*/) {
    _cache->set_initialized();
    _bound = true;
    GPU_DEBUG_TRACE << "MOE OTD bind: resident_slots=" << _capacity << " total_experts=" << _config.num_expert
                    << " shared_expert=" << (_config.num_shared_expert > 0 ? 1 : 0) << std::endl;
}

void OffloadExpertWeightProvider::reset_cache_if_slots_changed(const RoutedWeightViews& slots) {
    std::vector<const void*> handles;
    for (size_t i = 0; i < 3; i++) {
        for (const auto& mem : {slots.weight[i], slots.scale[i], slots.zp[i]}) {
            if (mem) {
                handles.push_back(mem->get_internal_params().mem);
            }
        }
    }
    if (handles != _slot_handles) {
        _slot_handles = std::move(handles);
        _cache = std::make_shared<LRUCache>(_capacity);
        _cache->set_initialized();
    }
}

std::vector<moe_otd::SlicedTensor> OffloadExpertWeightProvider::sliced_tensors(const RoutedWeightViews& inputs, const RoutedWeightViews& slots) const {
    OPENVINO_ASSERT(_weight_bin_offsets.size() == cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count, "Unexpected number of MOE weight offsets");
    const size_t num_expert = _config.num_expert;
    // The weights are streamed as stored in the weights file, the scales and zero points are copied as converted by the pipeline
    std::vector<moe_otd::SlicedTensor> tensors;
    for (size_t i = 0; i < 3; i++) {
        if (slots.weight[i]) {
            tensors.push_back({slots.weight[i], slots.weight[i]->get_layout().bytes_count() / num_expert, nullptr, _weight_bin_offsets[i]});
        }
        for (const auto& [slot_mem, source] : {std::pair{slots.scale[i], inputs.scale[i]}, std::pair{slots.zp[i], inputs.zp[i]}}) {
            if (slot_mem) {
                tensors.push_back({slot_mem, source->get_layout().bytes_count() / num_expert, source});
            }
        }
    }
    return tensors;
}

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                     const RoutedWeightViews& inputs,
                                                                                     const RoutedWeightViews& slot_buffers,
                                                                                     cldnn::stream& stream) {
    LoadTrace trace(_trace_name, "batch", experts.size());
    reset_cache_if_slots_changed(slot_buffers);

    // Deduplicate to check capacity
    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(experts.size());

    std::vector<size_t> slots(experts.size());
    auto* perf = moe_otd::get_perf_counters();
    const bool batched = moe_otd::optimized_load();
    if (batched) {
        // Nothing is loaded when the experts don't fit
        if (std::unordered_set<uint32_t>(experts.begin(), experts.end()).size() > _capacity) {
            trace.fallback();
            return std::nullopt;
        }
    }
    std::vector<std::pair<size_t, size_t>> misses;
    std::vector<moe_otd::SlicedTensor> tensors;

    for (size_t i = 0; i < experts.size(); i++) {
        const uint32_t expert = experts[i];
        auto it = expert_to_slot.find(expert);
        if (it != expert_to_slot.end()) {
            slots[i] = it->second;
            continue;
        }

        // Check if we would exceed capacity
        if (expert_to_slot.size() >= _capacity) {
            trace.fallback();
            return std::nullopt;
        }

        const auto item = _cache->get_lru_item(expert);
        const auto slot = item.first;

        if (item.second) {
            trace.hit();
            if (perf) {
                perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            if (perf) {
                perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
            }
            if (tensors.empty()) {
                tensors = sliced_tensors(inputs, slot_buffers);
            }
            trace.miss(tensors, expert, _weights_path);
            if (batched) {
                misses.emplace_back(expert, slot);
            } else {
                moe_otd::fill_weights_memory(stream, _weight_reader, tensors, expert, slot, trace.read_ns());
                _cache->set_filled(slot);
            }
        }

        expert_to_slot.emplace(expert, slot);
        slots[i] = slot;
    }

    if (!misses.empty()) {
        *trace.read_ns() += _loader.load(stream, tensors, misses);
        for (const auto& miss : misses) {
            _cache->set_filled(miss.second);
        }
    }
    return slots;
}

size_t OffloadExpertWeightProvider::acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    LoadTrace trace(_trace_name, "one", 1);
    reset_cache_if_slots_changed(slots);
    auto* perf = moe_otd::get_perf_counters();

    const auto item = _cache->get_lru_item(expert);
    const auto slot = item.first;

    if (item.second) {
        trace.hit();
        if (perf) {
            perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (perf) {
            perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
        }
        const auto tensors = sliced_tensors(inputs, slots);
        trace.miss(tensors, expert, _weights_path);
        if (moe_otd::optimized_load()) {
            *trace.read_ns() += _loader.load(stream, tensors, {{expert, slot}});
        } else {
            moe_otd::fill_weights_memory(stream, _weight_reader, tensors, expert, slot, trace.read_ns());
        }
        _cache->set_filled(slot);
    }

    return slot;
}

void OffloadExpertWeightProvider::prefetch(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots) {
    if (moe_otd::optimized_load() && !_cache->is_resident(expert)) {
        _loader.prefetch(sliced_tensors(inputs, slots), expert);
    }
}

}  // namespace ov::intel_gpu::ocl::moe

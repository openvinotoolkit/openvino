// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expert_weight_providers.hpp"

#include <unordered_map>
#include <unordered_set>
#include <utility>

// moe_otd_runtime.hpp is not self-contained: it relies on cldnn graph/runtime
// types (typed_primitive_inst, data_type_traits) being visible at include time.
// primitive_ocl_base.hpp is the established prelude that brings them in.
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "moe_otd_runtime.hpp"

namespace ov::intel_gpu::ocl::moe {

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

std::vector<moe_otd::SlicedTensor> OffloadExpertWeightProvider::get_sliced_tensors(const RoutedWeightViews& inputs, const RoutedWeightViews& slots) const {
    OPENVINO_ASSERT(_weight_bin_offsets.size() == cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count, "Unexpected number of MOE weight offsets");
    const size_t num_expert = _config.num_expert;
    // The weights are streamed as stored in the weights file, the scales and zero points are copied as converted by the pipeline
    std::vector<moe_otd::SlicedTensor> tensors;
    for (size_t i = 0; i < 3; i++) {
        if (slots.weight[i]) {
            tensors.push_back({slots.weight[i], slots.weight[i]->get_layout().bytes_count() / num_expert, nullptr, _weight_bin_offsets[i], i});
        }
        for (const auto& [slot_mem, source] : {std::pair{slots.scale[i], inputs.scale[i]}, std::pair{slots.zp[i], inputs.zp[i]}}) {
            if (slot_mem) {
                tensors.push_back({slot_mem, source->get_layout().bytes_count() / num_expert, source, 0, i});
            }
        }
    }
    return tensors;
}

void OffloadExpertWeightProvider::load(uint32_t expert, size_t slot, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    moe_otd::fill_weights_memory(stream, _weight_reader, get_sliced_tensors(inputs, slots), expert, slot);
}

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                     const RoutedWeightViews& inputs,
                                                                                     const RoutedWeightViews& slot_buffers,
                                                                                     cldnn::stream& stream) {
    reset_cache_if_slots_changed(slot_buffers);

    if (experts.size() > _capacity && std::unordered_set<uint32_t>(experts.begin(), experts.end()).size() > _capacity) {
        return std::nullopt;
    }
    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(experts.size());

    std::vector<size_t> slots(experts.size());
    std::vector<std::pair<size_t, size_t>> misses;
    auto* perf = moe_otd::get_perf_counters();

    for (size_t i = 0; i < experts.size(); i++) {
        const uint32_t expert = experts[i];
        auto it = expert_to_slot.find(expert);
        if (it != expert_to_slot.end()) {
            slots[i] = it->second;
            continue;
        }

        const auto item = _cache->get_lru_item(expert);
        const auto slot = item.first;

        if (item.second) {
            if (perf) {
                perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            if (perf) {
                perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
            }
            misses.emplace_back(expert, slot);
        }

        expert_to_slot.emplace(expert, slot);
        slots[i] = slot;
    }

    if (!misses.empty()) {
        moe_otd::fill_weights_memory_batch(stream, _weight_reader, get_sliced_tensors(inputs, slot_buffers), misses);
        for (const auto& miss : misses) {
            _cache->set_filled(miss.second);
        }
    }
    return slots;
}

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_split(const std::vector<uint32_t>& experts,
                                                                              const RoutedWeightViews& inputs,
                                                                              const RoutedWeightViews& slot_buffers,
                                                                              cldnn::stream& stream,
                                                                              const BeforeLoad& before_load,
                                                                              cldnn::network* network) {
    reset_cache_if_slots_changed(slot_buffers);
    std::unordered_map<uint32_t, std::pair<size_t, bool>> assigned;
    for (const auto expert : experts) {
        assigned.try_emplace(expert);
    }
    if (assigned.size() > _capacity) {
        return std::nullopt;
    }
    for (const auto expert : experts) {
        _cache->touch_if_filled(expert);
    }
    std::vector<std::pair<size_t, size_t>> misses;
    auto* perf = moe_otd::get_perf_counters();
    for (auto& [expert, slot_and_hit] : assigned) {
        slot_and_hit = _cache->get_lru_item(expert);
        const auto [slot, hit] = slot_and_hit;
        if (hit) {
            if (perf) {
                perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            misses.emplace_back(expert, slot);
            if (perf) {
                perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    ExpertSlotLease slots;
    std::vector<int32_t> ready;
    slots.reserve(experts.size());
    ready.reserve(experts.size());
    for (const auto expert : experts) {
        const auto [slot, hit] = assigned.at(expert);
        slots.push_back(slot);
        ready.push_back(hit ? 1 : 0);
    }
    if (misses.empty()) {
        before_load(slots, ready);
        return slots;
    }
    moe_otd::fill_split_weights(network, stream, _weight_reader, get_sliced_tensors(inputs, slot_buffers), misses, [&] {
        before_load(slots, ready);
    });
    for (const auto& miss : misses) {
        _cache->set_filled(miss.second);
    }
    return slots;
}

size_t OffloadExpertWeightProvider::acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    reset_cache_if_slots_changed(slots);
    auto* perf = moe_otd::get_perf_counters();

    const auto item = _cache->get_lru_item(expert);
    const auto slot = item.first;

    if (item.second) {
        if (perf) {
            perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (perf) {
            perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
        }
        load(expert, slot, inputs, slots, stream);
        _cache->set_filled(slot);
    }

    return slot;
}

}  // namespace ov::intel_gpu::ocl::moe

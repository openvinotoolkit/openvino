// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expert_weight_providers.hpp"

#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// moe_otd_runtime.hpp is not self-contained: it relies on cldnn graph/runtime
// types (typed_primitive_inst, data_type_traits) being visible at include time.
// primitive_ocl_base.hpp is the established prelude that brings them in.
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "moe_otd_runtime.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "residency/moe_lookahead_prefetcher.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif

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

void OffloadExpertWeightProvider::bind(cldnn::moe_weights& resident) {
    _resident = &resident;
    RoutedWeightViews views;
    views.weight[0] = resident.gate_w;
    views.weight[1] = resident.up_w;
    views.weight[2] = resident.down_w;
    configure_routed_views(views, views);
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
        _cache->set_name(_metrics_name);
    }
}

void OffloadExpertWeightProvider::load(uint32_t expert, size_t slot, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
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
    moe_otd::fill_weights_memory(stream, _weight_reader, tensors, expert, slot, _inline_staging);
}

void OffloadExpertWeightProvider::configure_routed_views(const RoutedWeightViews& inputs, const RoutedWeightViews& slots) {
    reset_cache_if_slots_changed(slots);
    _load_tensors.clear();
    for (size_t component = 0; component < 3; ++component) {
        if (slots.weight[component]) {
            _load_tensors.push_back(
                {slots.weight[component], slots.weight[component]->get_layout().bytes_count() / _config.num_expert, nullptr, _weight_bin_offsets[component]});
        }
        for (const auto& [destination, source] :
             {std::pair{slots.scale[component], inputs.scale[component]}, std::pair{slots.zp[component], inputs.zp[component]}}) {
            if (destination) {
                OPENVINO_ASSERT(source, "OTD quantization source is not resident");
                _load_tensors.push_back({destination, source->get_layout().bytes_count() / _config.num_expert, source});
            }
        }
    }
}

std::shared_ptr<IExpertWeightProvider> OffloadExpertWeightProvider::clone() const {
    return std::make_shared<OffloadExpertWeightProvider>(_capacity, _config, _weight_bin_offsets, _weights_path);
}

#ifdef OV_GPU_WITH_OCL_RT
void OffloadExpertWeightProvider::enable_demand_workers(cldnn::engine& engine, cldnn::stream& stream) {
    static const auto worker_count = expert_worker_count();
    if (_demand_workers || worker_count <= 1 || _capacity <= 1 || !engine.supports_allocation(cldnn::allocation_type::usm_host) ||
        !dynamic_cast<cldnn::ocl::ocl_stream*>(&stream)) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<cldnn::stream*, std::weak_ptr<ExpertPrefetcher>> pools;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto entry = pools.begin(); entry != pools.end();) {
        entry = entry->second.expired() ? pools.erase(entry) : std::next(entry);
    }
    auto& pool = pools[&stream];
    _demand_workers = pool.lock();
    if (!_demand_workers) {
        _demand_workers = std::make_shared<ExpertPrefetcher>(engine, stream);
        pool = _demand_workers;
    }
}
#endif

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                     const RoutedWeightViews& inputs,
                                                                                     const RoutedWeightViews& slot_buffers,
                                                                                     cldnn::stream& stream) {
    configure_routed_views(inputs, slot_buffers);
    // Deduplicate to check capacity
    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(experts.size());
#ifdef OV_GPU_WITH_OCL_RT
    std::vector<std::pair<uint32_t, size_t>> misses;
    if (_demand_workers && experts.size() > _capacity) {
        std::unordered_set<uint32_t> distinct;
        for (auto expert : experts) {
            distinct.insert(expert);
            if (distinct.size() > _capacity) {
                return std::nullopt;
            }
        }
    }
#endif

    std::vector<size_t> slots(experts.size());
    auto* perf = moe_otd::get_perf_counters();

    for (size_t i = 0; i < experts.size(); i++) {
        const uint32_t expert = experts[i];
        auto it = expert_to_slot.find(expert);
        if (it != expert_to_slot.end()) {
            slots[i] = it->second;
            continue;
        }

        // Check if we would exceed capacity
        if (expert_to_slot.size() >= _capacity) {
            return std::nullopt;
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
#ifdef OV_GPU_WITH_OCL_RT
            if (_demand_workers) {
                misses.emplace_back(expert, slot);
            } else
#endif
            {
                load(expert, slot, inputs, slot_buffers, stream);
                _cache->set_filled(slot);
            }
        }

        expert_to_slot.emplace(expert, slot);
        slots[i] = slot;
    }

#ifdef OV_GPU_WITH_OCL_RT
    if (!misses.empty()) {
        try {
            stream.finish();
            _demand_workers->recover(stream);
            _demand_workers->load_demand(*this, misses);
            for (const auto& miss : misses) {
                _cache->set_filled(miss.second);
            }
        } catch (...) {
            _cache->reset();
            throw;
        }
    }
#endif
    return slots;
}

size_t OffloadExpertWeightProvider::acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    configure_routed_views(inputs, slots);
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

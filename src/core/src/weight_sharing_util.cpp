// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/weight_sharing_util.hpp"

#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "openvino/util/variant_visitor.hpp"

namespace {
ov::wsh::DataID get_source_id(const ov::util::IBuffer& buffer) {
    return buffer.get_id().value_or(ov::wsh::invalid_source_id);
}

bool set_source_buffer(ov::wsh::WeightSourceRegistry& sources,
                       const ov::wsh::WeightBuffer& buffer,
                       const std::string& device = {}) {
    const auto source_id = buffer ? get_source_id(*buffer) : ov::wsh::invalid_source_id;
    if (source_id != ov::wsh::invalid_source_id) {
        sources[source_id] = ov::wsh::WeightSource{device, buffer};
        return true;
    } else {
        return false;
    }
}

const ov::wsh::WeightMetaData* get_constant_meta(const ov::wsh::WeightRegistry& constants,
                                                 ov::wsh::DataID src_id,
                                                 ov::wsh::DataID id) {
    if (auto found_map = constants.find(src_id); found_map != constants.end()) {
        if (auto found_desc = found_map->second.find(id); found_desc != found_map->second.end()) {
            return &found_desc->second;
        }
    }
    return nullptr;
};
}  // namespace

namespace ov::weight_sharing {

bool Extension::set_constant_in_weight_registry(WeightRegistry& weight_registry, const ov::op::v0::Constant& constant) {
    if (constant.m_data) {
        if (const auto source_id = constant.m_data->get_id()) {
            weight_registry[*source_id][Extension::get_constant_id(constant)] =
                WeightMetaData{constant.m_data->get_properties().offset,
                               constant.get_byte_size(),
                               constant.get_element_type()};
            return true;
        }
    }
    return false;
}

WeightSourceRegistry Extension::get_weight_sources(const Model& model) {
    WeightSourceRegistry src_map;
    for (const auto& node : model.get_ops()) {
        if (const auto const_node = ov::as_type<ov::op::v0::Constant>(node.get())) {
            if (auto src_buffer = get_constant_source_buffer(*const_node)) {
                src_map.emplace(get_constant_source_id(*const_node), WeightSource{{}, src_buffer});
            }
        }
    }
    return src_map;
}

WeightRegistry Extension::get_weight_registry(const Model& model) {
    WeightRegistry constant_map;
    for (const auto& node : model.get_ops()) {
        if (const auto const_node = ov::as_type<ov::op::v0::Constant>(node.get())) {
            set_constant_in_weight_registry(constant_map, *const_node);
        }
    }
    return constant_map;
}

DataID Extension::get_constant_source_id(const ov::op::v0::Constant& constant) {
    return constant.m_data ? get_source_id(*constant.m_data) : invalid_source_id;
}

DataID Extension::get_constant_id(const ov::op::v0::Constant& constant) {
    return (constant.m_data && constant.m_data->get_id()) ? constant.m_data->get_properties().offset
                                                          : invalid_constant_id;
}

std::optional<WeightOriginMetaData> Extension::get_constant_origin(const ov::op::v0::Constant& constant) {
    if (auto wl_attr = constant.get_rt_info().find(ov::WeightlessCacheAttribute::get_type_info_static());
        wl_attr != constant.get_rt_info().end()) {
        const auto& wl = wl_attr->second.as<ov::WeightlessCacheAttribute>();
        return std::make_optional(
            WeightOriginMetaData{get_constant_source_id(constant), wl.bin_offset, wl.original_size, wl.original_dtype});
    } else {
        return std::nullopt;
    }
}

WeightBuffer Extension::get_constant_source_buffer(const ov::op::v0::Constant& constant) {
    if (const auto aligned = std::dynamic_pointer_cast<ov::AlignedBuffer>(constant.m_data)) {
        const auto desc = aligned->get_descriptor();
        return desc ? desc->get_source_buffer() : nullptr;
    } else if (const auto mapped = std::dynamic_pointer_cast<ov::MappedMemory>(constant.m_data)) {
        return ov::detail::create_mmap_descriptor(mapped)->get_source_buffer();
    }
    return nullptr;
}

void Extension::hint_evict(ov::op::v0::Constant& constant) noexcept {
    if (constant.m_data && constant.m_data->get_id()) {
        constant.m_data->hint_evict();
    }
}

ov::util::PrefetchToken Extension::hint_prefetch(const ov::op::v0::Constant& constant) noexcept {
    return (constant.m_data && constant.m_data->get_id()) ? constant.m_data->hint_prefetch()
                                                          : ov::util::PrefetchToken{};
}

WeightBuffer get_source_buffer(const Context& shared_context, const DataID source_id) {
    const auto& weights = shared_context.m_cache_sources;
    if (auto weight_it = weights.find(source_id); weight_it != weights.end()) {
        if (auto source_buffer = weight_it->second.m_weights.lock()) {
            return source_buffer;
        }
    }
    return nullptr;
}

WeightBuffer get_buffer(const Context& shared_context, const DataID source_id, const DataID constant_id) {
    if (const auto source_it = shared_context.m_cache_sources.find(source_id);
        source_it != shared_context.m_cache_sources.end()) {
        if (auto wt_buffer = source_it->second.m_weights.lock()) {
            if (const auto meta = get_constant_meta(shared_context.m_weight_registry, source_id, constant_id)) {
                OPENVINO_ASSERT(
                    meta->m_offset <= wt_buffer->size() && meta->m_size <= wt_buffer->size() - meta->m_offset,
                    "WeightlessCacheAttribute offset/size is out of bounds for source buffer");
                return std::make_shared<ov::SharedBuffer<WeightBuffer>>(wt_buffer->data_as<char>() + meta->m_offset,
                                                                        meta->m_size,
                                                                        wt_buffer);
            }
        }
    }
    return nullptr;
}

WeightBuffer get_buffer(const Context& shared_context, const WeightBuffer& source_buffer, const DataID constant_id) {
    if (source_buffer) {
        const auto wt_id = get_source_id(*source_buffer);
        if (const auto meta_data = get_constant_meta(shared_context.m_weight_registry, wt_id, constant_id)) {
            OPENVINO_ASSERT(meta_data->m_offset <= source_buffer->size() &&
                                meta_data->m_size <= source_buffer->size() - meta_data->m_offset,
                            "WeightlessCacheAttribute offset/size is out of bounds for source buffer");
            return std::make_shared<ov::SharedBuffer<WeightBuffer>>(
                source_buffer->data_as<char>() + meta_data->m_offset,
                meta_data->m_size,
                source_buffer);
        }
    }
    return nullptr;
}

bool set_constant(Context& shared_context, const ov::op::v0::Constant& constant) {
    return Extension::set_constant_in_weight_registry(shared_context.m_weight_registry, constant);
}

bool set_weight_source(Context& shared_context, const WeightBuffer& source_buffer) {
    return set_source_buffer(shared_context.m_cache_sources, source_buffer);
}

bool set_weight_source(Context& shared_context, const ov::op::v0::Constant& constant) {
    const auto source_buffer = Extension::get_constant_source_buffer(constant);
    return set_source_buffer(shared_context.m_cache_sources, source_buffer);
}

bool set_runtime_weight_source(Context& shared_context, const WeightBuffer& source_buffer, const std::string& device) {
    return set_source_buffer(shared_context.m_runtime_sources, source_buffer, device);
}

WeightSource get_runtime_weight_source(const Context& shared_context, size_t source_id) {
    const auto& weights = shared_context.m_runtime_sources;
    if (auto weight_it = weights.find(source_id); weight_it != weights.end()) {
        return weight_it->second;
    }
    return {};
}
}  // namespace ov::weight_sharing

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

bool set_source_buffer(ov::wsh::WeightSourceRegistry& sources,
                       const ov::wsh::WeightBuffer& buffer,
                       const std::string& device = {}) {
    const auto& desc = buffer ? buffer->get_descriptor() : nullptr;
    const auto source_id = desc ? desc->get_id() : ov::wsh::invalid_source_id;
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
    if (const auto desc = constant.m_data->get_descriptor()) {
        const auto c_id = Extension::get_constant_id(constant);
        weight_registry[desc->get_id()][c_id] =
            WeightMetaData{desc->get_offset(), constant.get_byte_size(), constant.get_element_type()};
        return true;
    }
    return false;
}

WeightSourceRegistry Extension::get_weight_sources(const Model& model) {
    WeightSourceRegistry src_map;
    for (const auto& node : model.get_ops()) {
        if (const auto const_node = ov::as_type<ov::op::v0::Constant>(node.get())) {
            if (const auto desc = const_node->m_data->get_descriptor()) {
                if (auto src_buffer = desc->get_source_buffer()) {
                    src_map.emplace(desc->get_id(), WeightSource{{}, src_buffer});
                }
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
    const auto desc = constant.m_data->get_descriptor();
    return desc ? desc->get_id() : invalid_source_id;
}

DataID Extension::get_constant_id(const ov::op::v0::Constant& constant) {
    const auto desc = constant.m_data->get_descriptor();
    return desc ? desc->get_offset() : invalid_constant_id;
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

std::shared_ptr<ov::AlignedBuffer> Extension::get_constant_source_buffer(const ov::op::v0::Constant& constant) {
    const auto desc = constant.m_data->get_descriptor();
    return desc ? desc->get_source_buffer() : nullptr;
}

void Extension::hint_evict(ov::op::v0::Constant& constant) noexcept {
    if (constant.m_data) {
        if (constant.m_data->get_descriptor()) {
            constant.m_data->hint_evict();
        }
    }
}

const void* Extension::get_constant_address(const ov::op::v0::Constant& constant) noexcept {
    return constant.m_data ? constant.m_data->get_ptr_without_prefetch() : nullptr;
}

std::shared_ptr<ov::MappedMemory> Extension::get_readonly_mapping(const ov::op::v0::Constant& constant) {
    using BufferView = ov::SharedBufferBase<std::shared_ptr<ov::AlignedBuffer>>;
    using MappedBuffer = ov::SharedBufferBase<std::shared_ptr<ov::MappedMemory>>;
    auto* buffer = constant.m_data.get();
    while (const auto* view = dynamic_cast<const BufferView*>(buffer)) {
        buffer = view->get_shared_object().get();
    }
    const auto* mapped = dynamic_cast<const MappedBuffer*>(buffer);
    auto mapping = mapped ? mapped->get_shared_object() : nullptr;
    if (!mapping || !mapping->get_id()) {
        return {};
    }
    const auto base = reinterpret_cast<uintptr_t>(mapping->data());
    const auto start = reinterpret_cast<uintptr_t>(get_constant_address(constant));
    if (!start || !base || start < base || start - base > mapping->size() ||
        constant.get_byte_size() > mapping->size() - (start - base) || constant.get_byte_size() > constant.m_data->size()) {
        return {};
    }
    return mapping;
}

bool Extension::hint_evict_full_pages(const ov::op::v0::Constant& constant) {
#ifdef __linux__
    if (const auto mapping = get_readonly_mapping(constant)) {
        const auto page = static_cast<size_t>(ov::util::get_system_page_size());
        const auto start = reinterpret_cast<uintptr_t>(get_constant_address(constant));
        const auto size = constant.get_byte_size();
        const auto head = (page - start % page) % page;
        if (head < size) {
            const auto length = (size - head) / page * page;
            if (length != 0) {
                const auto base = reinterpret_cast<uintptr_t>(mapping->data());
                mapping->hint_evict(start - base + head, length);
                return true;
            }
        }
    }
#else
    (void)constant;
#endif
    return false;
}

ov::util::PrefetchToken Extension::hint_prefetch(const ov::op::v0::Constant& constant) noexcept {
    return (constant.m_data && constant.m_data->get_descriptor()) ? constant.m_data->hint_prefetch_async()
                                                                  : ov::util::PrefetchToken{};
}

std::shared_ptr<ov::AlignedBuffer> get_source_buffer(const Context& shared_context, const DataID source_id) {
    const auto& weights = shared_context.m_cache_sources;
    if (auto weight_it = weights.find(source_id); weight_it != weights.end()) {
        if (auto source_buffer = weight_it->second.m_weights.lock()) {
            return source_buffer;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::AlignedBuffer> get_buffer(const Context& shared_context,
                                              const DataID source_id,
                                              const DataID constant_id) {
    if (const auto source_it = shared_context.m_cache_sources.find(source_id);
        source_it != shared_context.m_cache_sources.end()) {
        if (auto wt_buffer = source_it->second.m_weights.lock()) {
            if (const auto meta = get_constant_meta(shared_context.m_weight_registry, source_id, constant_id)) {
                OPENVINO_ASSERT(
                    meta->m_offset <= wt_buffer->size() && meta->m_size <= wt_buffer->size() - meta->m_offset,
                    "WeightlessCacheAttribute offset/size is out of bounds for source buffer");
                return std::make_shared<ov::SharedBuffer<WeightBuffer>>(wt_buffer->get_ptr<char>() + meta->m_offset,
                                                                        meta->m_size,
                                                                        wt_buffer);
            }
        }
    }
    return nullptr;
}

std::shared_ptr<ov::AlignedBuffer> get_buffer(const Context& shared_context,
                                              const std::shared_ptr<ov::AlignedBuffer>& source_buffer,
                                              const DataID constant_id) {
    if (source_buffer) {
        const auto& desc = source_buffer->get_descriptor();
        const auto wt_id = desc ? desc->get_id() : ov::wsh::invalid_source_id;
        if (const auto meta_data = get_constant_meta(shared_context.m_weight_registry, wt_id, constant_id)) {
            OPENVINO_ASSERT(meta_data->m_offset <= source_buffer->size() &&
                                meta_data->m_size <= source_buffer->size() - meta_data->m_offset,
                            "WeightlessCacheAttribute offset/size is out of bounds for source buffer");
            return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
                source_buffer->get_ptr<char>() + meta_data->m_offset,
                meta_data->m_size,
                source_buffer);
        }
    }
    return nullptr;
}

std::shared_ptr<ov::AlignedBuffer> get_buffer(const Context& shared_context,
                                              const std::shared_ptr<ov::MappedMemory>& source_buffer,
                                              const DataID constant_id) {
    if (source_buffer) {
        if (const auto source_id = source_buffer->get_id()) {
            if (const auto meta_data = get_constant_meta(shared_context.m_weight_registry, *source_id, constant_id)) {
                OPENVINO_ASSERT(meta_data->m_offset <= source_buffer->size() &&
                                    meta_data->m_size <= source_buffer->size() - meta_data->m_offset,
                                "WeightlessCacheAttribute offset/size is out of bounds for source buffer");
                return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(
                    source_buffer->data() + meta_data->m_offset,
                    meta_data->m_size,
                    source_buffer);
            }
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

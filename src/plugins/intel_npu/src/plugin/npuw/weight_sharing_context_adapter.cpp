// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_sharing_context_adapter.hpp"

#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "orc.hpp"
#include "serialization.hpp"
#include "util.hpp"

using ov::npuw::weights::TransformationWeightContextIDMapper;
using ov::npuw::weights::WeightSharingContextAccessor;

namespace {
/* TODO CVS-199040:
 * Proper implementation of ov::IBufferDescriptor for ov::Tensor.
 * Once that implemented, the entire struct can be removed
 */
struct SharedTensorDescriptor : public ov::IBufferDescriptor {
    size_t get_id() const override {
        return m_source_id;
    }

    size_t get_offset() const override {
        return m_offset;
    }

    std::shared_ptr<ov::AlignedBuffer> get_source_buffer() const override {
        // as long as we store tensor by ourselves,
        // we can safely create a shared buffer from it every time someone asks for the source buffer.
        //
        // I don't want to store the tensor in WeightSharingContextAccessor, because
        // it is not the responsibility of WeightSharingContextAccessor to manage the lifetime of the tensor.
        // The CVS-199040 should address the proper handling of tensor lifetimes in this context,
        // until then we store the tensor here in a temporary place.
        return std::make_shared<ov::SharedBuffer<ov::Tensor>>(
            const_cast<char*>(static_cast<const char*>(m_tensor.data())),
            m_tensor.get_byte_size(),
            m_tensor);
    }

    const ov::Tensor& get_tensor() const {
        return m_tensor;
    }

    ~SharedTensorDescriptor() = default;

    static std::shared_ptr<SharedTensorDescriptor> create(size_t source_id, size_t offset, const ov::Tensor& tensor) {
        return std::shared_ptr<SharedTensorDescriptor>(new SharedTensorDescriptor(source_id, offset, tensor));
    }

private:
    SharedTensorDescriptor(size_t source_id, size_t offset, const ov::Tensor& tensor)
        : m_source_id(source_id),
          m_offset(offset),
          m_tensor(tensor) {}
    size_t m_source_id;
    size_t m_offset;
    ov::Tensor m_tensor;
};

// TODO CVS-199040: Preserve the tensor descriptor until ov::Tensor supports IBufferDescriptor.
// or
// CVS-199039: In this case we woudln't need for SharedTensorDescriptor at all,
// the HostTensor could be created directly from the staging buffer obtained by its source_id
class SharedTensorBuffer final : public ov::SharedBuffer<ov::Tensor> {
public:
    using ov::SharedBuffer<ov::Tensor>::SharedBuffer;

    std::shared_ptr<ov::IBufferDescriptor> get_descriptor() const override {
        if (!m_descriptor) {
            return {};
        }
        return SharedTensorDescriptor::create(m_descriptor->get_id(), m_descriptor->get_offset(), m_shared_object);
    }
};

}  // namespace

ov::Tensor ov::npuw::weights::tensor_factory(std::shared_ptr<ov::IRemoteContext> remote_ctx,
                                             const ov::element::Type& type,
                                             const ov::Shape& shape,
                                             std::shared_ptr<ov::AlignedBuffer> staging_buffer_ptr) {
    if (!remote_ctx) {
        return staging_buffer_ptr ? ov::Tensor(type, shape, staging_buffer_ptr->data_as<char>())
                                  : ov::Tensor(type, shape);
    }

    const auto& device = remote_ctx->get_device_name();
    if (ov::npuw::util::starts_with(device, "NPU")) {
        // TODO CVS-199039, CVS-199076
        // Cannot create neither a host tensor from preexisting staging buffer nor a remote tensor for NPU remote
        // context
        NPUW_ASSERT(!staging_buffer_ptr && "create_tensor_allocator: NPU remote context cannot use the existing "
                                           "staging buffer for its host tensor creation");
    } else if (ov::npuw::util::starts_with(device, "GPU")) {
        // TODO CVS-199039
        NPUW_ASSERT(!staging_buffer_ptr && "create_tensor_allocator: GPU remote context cannot use  the existing "
                                           "staging buffer for its host tensor creation");
    }

    return ov::make_tensor(remote_ctx->create_host_tensor(type, shape));
}

ov::Tensor ov::npuw::weights::WeightSharingContextAccessor::tensor_from_shared_buffer(
    const ov::weight_sharing::WeightBuffer& shared_source) {
    auto source_descriptor = shared_source->get_descriptor();
    auto shared_descriptor = std::dynamic_pointer_cast<SharedTensorDescriptor>(source_descriptor);
    NPUW_ASSERT(shared_descriptor && "WeightSharingContextAccessor: Failed to cast to SharedTensorDescriptor");
    return shared_descriptor->get_tensor();
}

std::optional<TransformationWeightContextIDMapper::WSContextIDs>
ov::npuw::weights::TransformationWeightContextIDMapper::get_ov_context_ids(UID_Type uid) const {
    const auto context_ids = m_ov_context_ids.find(uid);
    if (context_ids == m_ov_context_ids.end()) {
        return std::nullopt;
    }
    return context_ids->second;
}

std::tuple<bool, TransformationWeightContextIDMapper::WSContextIDs>
ov::npuw::weights::TransformationWeightContextIDMapper::get_or_create_ov_context_ids(UID_Type uid) {
    const auto existing = m_ov_context_ids.find(uid);
    if (existing != m_ov_context_ids.end()) {
        return {true, existing->second};
    }
    const auto context_ids = create_ov_context_ids(uid);
    insert_mapping(uid, context_ids);
    return {false, context_ids};
}

TransformationWeightContextIDMapper::UID_Type
ov::npuw::weights::TransformationWeightContextIDMapper::get_transformation_uid(const WSContextIDs& context_ids) const {
    if (context_ids.first > 0 &&
        context_ids.first - 1 <= static_cast<SourceID_Type>(std::numeric_limits<UID_Type>::max())) {
        const auto owner_uid = static_cast<UID_Type>(context_ids.first - 1);
        const auto range = m_transformation_uids.equal_range(context_ids);
        for (auto iter = range.first; iter != range.second; ++iter) {
            if (iter->second == owner_uid) {
                return owner_uid;
            }
        }
    }
    throw std::out_of_range("Unknown transformation context IDs");
}

TransformationWeightContextIDMapper::WSContextIDs
ov::npuw::weights::TransformationWeightContextIDMapper::create_ov_context_ids(UID_Type uid) {
    OPENVINO_ASSERT(uid >= 0, "Transformation UID must be nonnegative: ", uid);
    return {static_cast<SourceID_Type>(uid) + 1, 0};
}

TransformationWeightContextIDMapper::WSContextIDs
ov::npuw::weights::TransformationWeightContextIDMapper::set_ov_context_ids(UID_Type uid) {
    const auto context_ids = create_ov_context_ids(uid);
    set_transformation_uid(context_ids);
    return context_ids;
}

TransformationWeightContextIDMapper::UID_Type
ov::npuw::weights::TransformationWeightContextIDMapper::set_transformation_uid(const WSContextIDs& context_ids) {
    const auto source_id = context_ids.first;
    OPENVINO_ASSERT(source_id > 0 && source_id - 1 <= static_cast<SourceID_Type>(std::numeric_limits<UID_Type>::max()),
                    "Source ID cannot be mapped to a transformation UID: ",
                    source_id);
    const auto uid = static_cast<UID_Type>(source_id - 1);
    insert_mapping(uid, context_ids);
    return uid;
}

void TransformationWeightContextIDMapper::set_shared_source(UID_Type uid, UID_Type owner_uid) {
    OPENVINO_ASSERT(uid >= 0 && owner_uid >= 0, "Transformation UIDs must be nonnegative");
    OPENVINO_ASSERT(uid != owner_uid, "A shared source view cannot own itself");
    const auto existing = m_ov_context_ids.find(uid);
    if (existing != m_ov_context_ids.end()) {
        const auto owner_ids = get_ov_context_ids(owner_uid);
        OPENVINO_ASSERT(owner_ids && existing->second == *owner_ids,
                        "Transformation UID already maps to a different source: ",
                        uid);
    }
    const auto context_ids = std::get<1>(get_or_create_ov_context_ids(owner_uid));
    const auto root_uid = get_transformation_uid(context_ids);
    OPENVINO_ASSERT(uid != root_uid, "A shared source view cannot own itself");
    const auto [it, inserted] = m_ov_context_ids.emplace(uid, context_ids);
    OPENVINO_ASSERT(inserted || it->second == context_ids,
                    "Transformation UID already maps to a different source: ",
                    uid);
}

std::optional<TransformationWeightContextIDMapper::UID_Type>
TransformationWeightContextIDMapper::get_shared_source_owner(UID_Type uid) const {
    const auto context_ids = get_ov_context_ids(uid);
    if (!context_ids) {
        return std::nullopt;
    }
    const auto owner_uid = get_transformation_uid(*context_ids);
    return owner_uid == uid ? std::nullopt : std::optional<UID_Type>{owner_uid};
}

void TransformationWeightContextIDMapper::mark_shared_view_registered(UID_Type uid) {
    const auto mapping = m_ov_context_ids.find(uid);
    OPENVINO_ASSERT(mapping != m_ov_context_ids.end() && get_shared_source_owner(uid),
                    "UID is not a shared source view: ",
                    uid);
    const auto range = m_transformation_uids.equal_range(mapping->second);
    for (auto iter = range.first; iter != range.second; ++iter) {
        if (iter->second == uid) {
            return;
        }
    }
    m_transformation_uids.emplace(mapping->second, uid);
}

TransformationWeightContextIDMapper::RegisteredViews TransformationWeightContextIDMapper::get_registered_shared_views()
    const {
    RegisteredViews views;
    for (const auto& [context_ids, uid] : m_transformation_uids) {
        OPENVINO_ASSERT(context_ids.first > 0 &&
                            context_ids.first - 1 <= static_cast<SourceID_Type>(std::numeric_limits<UID_Type>::max()),
                        "Invalid shared source ID");
        const auto owner_uid = static_cast<UID_Type>(context_ids.first - 1);
        if (uid != owner_uid) {
            views[context_ids].insert(uid);
        }
    }
    return views;
}

void ov::npuw::weights::TransformationWeightContextIDMapper::insert_mapping(UID_Type uid,
                                                                            const WSContextIDs& context_ids) {
    const auto [forward_it, inserted] = m_ov_context_ids.emplace(uid, context_ids);
    OPENVINO_ASSERT(forward_it->second == context_ids,
                    "Transformation UID already maps to different context IDs: ",
                    uid);
    try {
        if (inserted) {
            m_transformation_uids.emplace(context_ids, uid);
        }
    } catch (...) {
        if (inserted) {
            m_ov_context_ids.erase(forward_it);
        }
        throw;
    }
}

ov::weight_sharing::WeightBuffer ov::npuw::weights::WeightSharingContextAccessor::create_shared_buffer(
    ov::weight_sharing::DataID source_id,
    std::size_t size) {
    // Create page aligned buffer to satisfy further GPU-NPU memory sharing requirements
    auto raw = std::make_shared<ov::AlignedBuffer>(size, ov::util::get_system_page_size());
    return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        raw->data_as<char>(),
        raw->size(),
        raw,
        ov::create_base_descriptor(source_id, 0, raw));
}

ov::weight_sharing::WeightBuffer ov::npuw::weights::WeightSharingContextAccessor::create_shared_buffer(
    ov::weight_sharing::DataID source_id,
    const ov::Tensor& tensor) {
    return std::make_shared<SharedTensorBuffer>(const_cast<char*>(static_cast<const char*>(tensor.data())),
                                                tensor.get_byte_size(),
                                                tensor,
                                                SharedTensorDescriptor::create(source_id, 0, tensor));
}

const ov::op::v0::Constant& ov::npuw::weights::WeightSharingContextAccessor::get_transformed_constant(
    const std::string& device,
    UID_Type transformation_uid) const {
    OPENVINO_ASSERT(m_context, "WeightSharingContextAccessor has no weight sharing context");
    auto dev_it = m_transformed_weights_per_device.find(device);
    OPENVINO_ASSERT(dev_it != m_transformed_weights_per_device.end(),
                    "No transformed weights found for device: ",
                    device);
    auto iter = dev_it->second.find(transformation_uid);
    OPENVINO_ASSERT(iter != dev_it->second.end(),
                    "Transformed constant not found for transformation UID: ",
                    transformation_uid,
                    ", on device: ",
                    device);
    return iter->second;
}

bool ov::npuw::weights::WeightSharingContextAccessor::has_transformation_buffer(UID_Type transformation_uid) {
    if (!m_context) {
        return false;
    }

    const auto context_ids = ids_mapper.get_ov_context_ids(transformation_uid);
    if (!context_ids) {
        return false;
    }
    const auto [source_id, constant_id] = *context_ids;
    NPUW_ASSERT(constant_id == 0 &&
                "has_transformation_buffer: Only constant_id 0 is supported for shared weight sources");
    auto shared_weight_source = ov::weight_sharing::get_runtime_weight_source(*m_context, source_id);
    return static_cast<bool>(shared_weight_source.m_weights.lock());
}

ov::weight_sharing::WeightBuffer ov::npuw::weights::WeightSharingContextAccessor::request_shared_weight_source_buffer(
    UID_Type transformation_uid,
    const element::Type& type,
    const ov::Shape& shape,
    const std::string& device) {
    if (!m_context) {
        return {};
    }

    auto size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(size.has_value(), "LazyTensor size overflow, uid: ", transformation_uid, " device: ", device);

    auto [existing, context_ids] = ids_mapper.get_or_create_ov_context_ids(transformation_uid);
    const auto [source_id, constant_id] = context_ids;
    NPUW_ASSERT(constant_id == 0 &&
                "request_shared_weight_source_buffer: Only constant_id 0 is supported for shared weight sources");
    LOG_DEBUG("WeightSharingContextAccessor::request_shared_weight_source_buffer - source id: "
              << source_id << ", device: " << device << ", size: " << *size << ", existed before: " << existing);

    auto shared_weight_source = ov::weight_sharing::get_runtime_weight_source(*m_context, source_id);
    if (auto shared_buffer = shared_weight_source.m_weights.lock(); shared_buffer != nullptr) {
        OPENVINO_ASSERT(shared_weight_source.m_device == device,
                        "Shared weight source exists for the wrong device, expected: ",
                        device,
                        " actual: ",
                        shared_weight_source.m_device);
        if (const auto owner_uid = ids_mapper.get_shared_source_owner(transformation_uid)) {
            const auto& owner = get_transformed_constant(device, *owner_uid);
            OPENVINO_ASSERT(owner.get_element_type() == type &&
                                ov::shape_size(owner.get_shape()) == ov::shape_size(shape) &&
                                shared_buffer->size() == *size,
                            "Shared weight request does not match its owner for UID ",
                            transformation_uid);
        }
        LOG_VERB(
            "WeightSharingContextAccessor::request_shared_weight_source_buffer - reusing shared buffer for source id: "
            << source_id << ", device: " << device);
        return shared_buffer;
    }

    OPENVINO_ASSERT(!ids_mapper.get_shared_source_owner(transformation_uid),
                    "Shared weight owner is not allocated for UID ",
                    transformation_uid);
    auto shared_buffer = WeightSharingContextAccessor::create_shared_buffer(source_id, *size);
    register_shared_weight_source_for_weight(shared_buffer, device);
    register_transformed_constant(shared_buffer, transformation_uid, device, type, shape);
    return shared_buffer;
}

ov::weight_sharing::WeightBuffer
ov::npuw::weights::WeightSharingContextAccessor::register_tensor_as_shared_weight_source(UID_Type transformation_uid,
                                                                                         const std::string& device,
                                                                                         const ov::Tensor& tensor) {
    if (!m_context) {
        return {};
    }

    auto [existing, context_ids] = ids_mapper.get_or_create_ov_context_ids(transformation_uid);
    const auto [source_id, constant_id] = context_ids;
    NPUW_ASSERT(constant_id == 0 &&
                "register_tensor_as_shared_weight_source: Only constant_id 0 is supported for shared weight sources");

    LOG_DEBUG("WeightSharingContextAccessor::register_tensor_as_shared_weight_source - source id: "
              << source_id << ", device: " << device << ", size: " << tensor.get_size()
              << ", existed before: " << existing);

    if (const auto owner_uid = ids_mapper.get_shared_source_owner(transformation_uid)) {
        const auto owner_source = ov::weight_sharing::get_runtime_weight_source(*m_context, source_id);
        const auto owner_buffer = owner_source.m_weights.lock();
        OPENVINO_ASSERT(owner_buffer && owner_source.m_device == device,
                        "Shared weight owner is not allocated on device ",
                        device,
                        " for UID ",
                        transformation_uid);
        const auto& owner_constant = get_transformed_constant(device, *owner_uid);
        OPENVINO_ASSERT(
            tensor && tensor.is_continuous() && tensor.get_element_type() == owner_constant.get_element_type() &&
                tensor.get_size() == ov::shape_size(owner_constant.get_shape()) &&
                tensor.get_byte_size() == owner_buffer->size() && tensor.data() == owner_buffer->data_as<char>(),
            "Shared weight view does not match its owner for UID ",
            transformation_uid);
        register_transformed_constant(owner_buffer,
                                      transformation_uid,
                                      device,
                                      tensor.get_element_type(),
                                      tensor.get_shape(),
                                      false);
        ids_mapper.mark_shared_view_registered(transformation_uid);
        return owner_buffer;
    }

    auto shared_buffer = WeightSharingContextAccessor::create_shared_buffer(source_id, tensor);
    register_shared_weight_source_for_weight(shared_buffer, device);
    register_transformed_constant(shared_buffer,
                                  transformation_uid,
                                  device,
                                  tensor.get_element_type(),
                                  tensor.get_shape());
    return shared_buffer;
}

void ov::npuw::weights::WeightSharingContextAccessor::register_transformed_constant(
    std::shared_ptr<ov::AlignedBuffer> transformation_buffer,
    UID_Type transformation_uid,
    const std::string& device,
    const element::Type& type,
    const ov::Shape& shape,
    bool register_metadata) {
    NPUW_ASSERT(transformation_buffer &&
                "WeightSharingContextAccessor::register_transformed_constant - Transformation buffer must not be null");

    // A transformed constant is never exist in the model as a node.
    // let's create a fake constant using the shared buffer as its data source
    // and register it with the weight sharing context.
    // The current mapping of `uid` to `source_id` and `0` as `constant id` is intendional
    // and must be treated as the private to NPUW.
    //
    // The generic mapping imposed by OV Core as `source_id` to a unique staging buffer and
    // as `constant_id` to an offset within that staging buffer is not applicable here without
    // huge modification. TO satisfy those mapping requirements, NPUW may introduce
    // a new phase in addition to registerLT() and evaluate() as estimate(),
    // which should pre-evaluate LazyTensors by counting a total size of the contiguous memory
    // required to accomodate all evaluated tensors for the closure. After that we
    // can allocate the aligned staging buffer of this total size, assign `source_id` to it,
    // and use `constant_id` to map to the offset within that staging buffer.
    auto transformed_constant = ov::op::v0::Constant(type, shape, transformation_buffer);
    if (register_metadata) {
        ov::weight_sharing::set_constant(*m_context, transformed_constant);
    }

    // CVS-198039 WeightMetaData has no m_shape
    // As weight sharing context doesn't include the shape of the constant in WeightMetaData,
    // we store and remember the transformed constant,
    // so that we can deserialize its ov::Tensor from raw buffer.
    m_transformed_weights_per_device[device].erase(transformation_uid);
    m_transformed_weights_per_device[device].emplace(transformation_uid, std::move(transformed_constant));
    LOG_DEBUG("WeightSharingContextAccessor::register_transformed_constant - m_transformed_weights_per_device: "
              << device << ", counts: " << m_transformed_weights_per_device[device].size());
}

bool ov::npuw::weights::WeightSharingContextAccessor::serialize_native_format(ov::npuw::orc::Stream& stream) {
    using namespace ov::weight_sharing;
    NPUW_ASSERT(stream.output() &&
                "WeightSharingContextAccessor::serialize_native_format must receive an output stream");
    if (!m_context) {
        return false;
    }
    // NPUW serializes the device at first then stores tensor UID within each device section by the incremental order.
    // Let's sort the source_id by device.
    std::map<std::string, std::set<DataID>> weight_sources_per_device;
    // for each source_id we collect constant ids associated with it
    std::map<DataID, std::set<DataID>> constant_ids_per_source_id_ordered;
    for (const auto& elem : m_context->m_runtime_sources) {
        const auto& [source_id, source] = elem;
        weight_sources_per_device[source.m_device].insert(source_id);

        auto weigt_reg_it = m_context->m_weight_registry.find(source_id);
        NPUW_ASSERT(weigt_reg_it != m_context->m_weight_registry.end() && "NPUW: Weight not found in registry");
        const WeightMetaMap& weight_meta_map = weigt_reg_it->second;
        for (const auto& [constant_id, weight_meta] : weight_meta_map) {
            constant_ids_per_source_id_ordered[source_id].insert(constant_id);
        }
    }

    const auto registered_views = ids_mapper.get_registered_shared_views();
    for (const auto& [context_ids, views] : registered_views) {
        const auto source = constant_ids_per_source_id_ordered.find(context_ids.first);
        OPENVINO_ASSERT(source != constant_ids_per_source_id_ordered.end() && source->second.count(context_ids.second),
                        "NPUW: Shared view source is missing from weight context");
    }

    // serialization
    std::size_t bank_size = weight_sources_per_device.size();
    LOG_DEBUG("WeightSharingContextAccessor::serialize_native_format - total devices: " << bank_size);
    stream & bank_size;
    for (const auto& [device, source_ids] : weight_sources_per_device) {
        // 1) serialize the name of the device
        stream & device;

        // 2) serialize the number of UIDs for this device
        size_t num_weights = 0;
        num_weights = std::accumulate(constant_ids_per_source_id_ordered.begin(),
                                      constant_ids_per_source_id_ordered.end(),
                                      num_weights,
                                      [&device_source_ids = source_ids](size_t sum, const auto& pair) {
                                          return device_source_ids.count(pair.first) ? sum + pair.second.size() : sum;
                                      });
        for (const auto& [context_ids, views] : registered_views) {
            if (source_ids.count(context_ids.first)) {
                num_weights += views.size();
            }
        }
        LOG_DEBUG("WeightSharingContextAccessor::serialize_native_format - total weights for device " << device << ": "
                                                                                                      << num_weights);
        stream & num_weights;

        // serialize weights in the incrementing order
        std::map<UID_Type, TransformationWeightContextIDMapper::WSContextIDs> weights;
        for (const auto& [source_id, constant_ids] : constant_ids_per_source_id_ordered) {
            if (!source_ids.count(source_id)) {
                continue;
            }

            // for NPUW we must not serialize constant_ids, which number is always 1,
            // and the only element has constant_id equals to 0 for each weight transformation
            NPUW_ASSERT(constant_ids.size() == 1 &&
                        "NPUW: transformed constant ids for each source must have exactly one constant id");
            for (const auto constant_id : constant_ids) {
                NPUW_ASSERT(constant_id == 0 && "NPUW: constant id must be 0 for each weight transformation");
                const TransformationWeightContextIDMapper::WSContextIDs context_ids{source_id, constant_id};
                weights.emplace(ids_mapper.get_transformation_uid(context_ids), context_ids);
                const auto views = registered_views.find(context_ids);
                if (views != registered_views.end()) {
                    for (const auto uid : views->second) {
                        weights.emplace(uid, context_ids);
                    }
                }
            }
        }

        NPUW_ASSERT(weights.size() == num_weights && "NPUW: shared weight UID count mismatch");
        for (const auto& [uid, context_ids] : weights) {
            const auto [source_id, constant_id] = context_ids;
            stream & uid;
            const WeightMetaData& weight_meta_map =
                m_context->m_weight_registry.find(source_id)->second.find(constant_id)->second;
            bool is_initialized = true;  // once the weight is found in weight_registry, it is initialized
            stream & is_initialized;

            // 4) serialize the weight metadata
            auto type_str = weight_meta_map.m_type.to_string();
            /*CVS-198039 WeightMetaData has no m_shape*/
            const auto& transformed_constant = get_transformed_constant(device, uid);
            auto shape = transformed_constant.get_shape();
            auto byte_size = weight_meta_map.m_size;
            stream & type_str & shape & byte_size;

            // 5) finally serialize the actual weight data
            const WeightSource& data_source = m_context->m_runtime_sources.find(source_id)->second;
            auto source_staging_buffer = data_source.m_weights.lock();
            OPENVINO_ASSERT(source_staging_buffer && weight_meta_map.m_offset <= source_staging_buffer->size() &&
                                weight_meta_map.m_size <= source_staging_buffer->size() - weight_meta_map.m_offset &&
                                transformed_constant.get_element_type() == weight_meta_map.m_type &&
                                transformed_constant.get_byte_size() == weight_meta_map.m_size,
                            "NPUW: Invalid shared weight source for UID ",
                            uid);
            auto source_staging_buffer_descriptor = source_staging_buffer->get_descriptor();
            OPENVINO_ASSERT(
                source_staging_buffer_descriptor && "WeightSharingContextAccessor: staging buffer for source id: ",
                source_id,
                " must have a valid descriptor");
            LOG_VERB("WeightSharingContextAccessor::serialize_native_format - serializing weight data for uid: "
                     << uid << ", source_id: " << source_staging_buffer_descriptor->get_id()
                     << ", size: " << source_staging_buffer->size());
            stream.bytes(source_staging_buffer->data_as<char>() + weight_meta_map.m_offset, weight_meta_map.m_size);
        }
    }
    return true;
}

std::set<WeightSharingContextAccessor::UID_Type> ov::npuw::weights::WeightSharingContextAccessor::consume_from(
    ov::npuw::orc::Stream& stream,
    const ov::ICore& core) {
    NPUW_ASSERT(stream.input() && "WeightSharingContextAccessor::consume_from must receive an input stream");

    // TODO who will create the m_context if it is not already created?
    if (!m_context) {
        return {};
    }

    std::set<UID_Type> deserialized_uids;
    size_t bank_size = 0;
    stream & bank_size;
    LOG_DEBUG("WeightSharingContextAccessor::consume_from - total devices: " << bank_size);
    for (size_t i = 0; i < bank_size; ++i) {
        std::string device;
        stream & device;
        std::size_t storage_size = 0;
        stream & storage_size;
        LOG_DEBUG("WeightSharingContextAccessor::consume_from - total weights for device " << device << ": "
                                                                                           << storage_size);
        auto remote_ctx = device == "CPU" ? nullptr : core.get_default_context(device)._ptr;
        for (std::size_t j = 0; j < storage_size; ++j) {
            UID_Type uid = -1;
            stream & uid;
            NPUW_ASSERT(!this->has_transformation_buffer(uid) &&
                        "WeightSharingContextAccessor::consume_from: Shared weight source must not already exist");

            bool is_initialized = false;
            stream & is_initialized;
            if (is_initialized) {
                std::string type_str;
                ov::Shape shape;
                std::size_t byte_size = 0;
                stream & type_str & shape & byte_size;
                const ov::element::Type type(type_str);
                const auto expected_size = ov::util::get_memory_size_safe(type, shape);
                NPUW_ASSERT(expected_size.has_value() && *expected_size == byte_size &&
                            "Buffer byte size does not match element type and shape");
                std::shared_ptr<ov::AlignedBuffer> buffer;
                if (device == "CPU") {
                    buffer = this->request_shared_weight_source_buffer(uid, type, shape, device);
                } else {
                    ov::Tensor tensor = tensor_factory(remote_ctx, type, shape, nullptr);
                    buffer = this->register_tensor_as_shared_weight_source(uid, device, tensor);
                }
                NPUW_ASSERT(buffer && "Buffer allocator returned an empty buffer");
                NPUW_ASSERT(buffer->size() == byte_size &&
                            "Buffer allocator returned buffer with unexpected byte size");
                stream.bytes(buffer->data_as<char>(), byte_size);
            }
            deserialized_uids.insert(uid);
            LOG_DEBUG("WeightSharingContextAccessor::consume_from - weight data restored, uid: "
                      << uid << ", initialized: " << is_initialized);
        }
    }
    return deserialized_uids;
}

void ov::npuw::weights::WeightSharingContextAccessor::register_shared_weight_source_for_weight(
    ov::weight_sharing::WeightBuffer source_buffer,
    const std::string& device) {
    if (!m_context) {
        return;
    }

    auto buf_descriptor = source_buffer->get_descriptor();
    OPENVINO_ASSERT(buf_descriptor != nullptr,
                    "WeightSharingContextAccessor::register_shared_weight_source_for_weight - must register a source "
                    "buffer, that have a valid descriptor");
    ov::weight_sharing::DataID source_id = buf_descriptor->get_id();
    m_shared_sources[source_id] = source_buffer;
    ov::weight_sharing::set_runtime_weight_source(*m_context, source_buffer, device);
    LOG_DEBUG("WeightSharingContextAccessor::register_shared_weight_source_for_weight - source id: "
              << source_id << ", device: " << device);
}

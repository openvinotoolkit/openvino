// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_sharing_context_adapter.hpp"

#include <limits>
#include <map>
#include <numeric>

#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "orc.hpp"
#include "serialization.hpp"
#include "util.hpp"
#include "weight_sharing_tensor_view.hpp"

using ov::npuw::weights::TransformationWeightContextIDMapper;
using ov::npuw::weights::WeightSharingContextAccessor;

namespace {
// The import granularity of Level Zero (intel_npu::utils::STANDARD_PAGE_SIZE), see ov::intel_npu::import_size
constexpr std::size_t kStandardPageSize = 4096;

// Imports the memory of a shared weight (`weight_buffer`, owning its source) into the NPU: no allocation, no copy.
// The tensor is a WeightSharingTensorView aggregating the view of the weight (host) and the remote tensor (device).
// A refused import is not an error: a new host tensor of the remote context, as without weight sharing.
ov::Tensor import_shared_weight_into_npu(const std::shared_ptr<ov::IRemoteContext>& remote_ctx,
                                         const ov::element::Type& type,
                                         const ov::Shape& shape,
                                         const std::shared_ptr<ov::AlignedBuffer>& weight_buffer,
                                         const ov::AnyMap& shared_view_params) {
    const ov::SoPtr<ov::ITensor> shared_view{ov::make_tensor(type, shape, weight_buffer->data()), weight_buffer};
    NPUW_ASSERT(shared_view->get_byte_size() <= weight_buffer->size() && "A shared weight is out of its buffer");
    try {
        // The public remote-context route, so that no level-zero header is needed here.
        // Level Zero imports only whole standard pages: the imported size must be a multiple of the standard
        // page size even if the weight is not. The memory up to the next page boundary belongs to the same
        // allocation: the copied shared sources are padded to whole pages, a file mapping covers whole pages.
        const std::size_t byte_size = shared_view->get_byte_size();
        const std::size_t import_size = (byte_size + kStandardPageSize - 1) / kStandardPageSize * kStandardPageSize;
        ov::AnyMap params = {{ov::intel_npu::mem_type.name(), ov::intel_npu::MemType::CPU_VA},
                             {ov::intel_npu::mem_handle.name(), static_cast<void*>(weight_buffer->data())},
                             {ov::intel_npu::import_size.name(), import_size},
                             {ov::intel_npu::tensor_type.name(), ov::intel_npu::TensorType::INPUT}};
        LOG_INFO("Importing a shared weight: " << weight_buffer->data() << ", size: " << byte_size
                                               << ", import size: " << import_size);
        auto remote = remote_ctx->create_tensor(type, shape, params);
        // The remote tensor does not own the imported memory: the source of the weight does. A device may keep the
        // remote tensor longer than the WeightSharingTensorView (set_tensor()): it owns the source as well.
        auto owner =
            std::make_shared<std::pair<std::shared_ptr<void>, std::shared_ptr<void>>>(remote._so, weight_buffer);
        ov::SoPtr<ov::ITensor> remote_tensor{remote._ptr, std::move(owner)};
        return ov::make_tensor(ov::SoPtr<ov::ITensor>{
            std::make_shared<ov::npuw::weights::WeightSharingTensorView>(shared_view,
                                                                         shared_view_params,
                                                                         std::move(remote_tensor),
                                                                         std::move(params)),
            nullptr});
    } catch (const std::exception& e) {
        LOG_WARN("[NPUW] could not import a shared weight, falling back to a host tensor allocation: " << e.what());
        return ov::make_tensor(remote_ctx->create_host_tensor(type, shape));
    }
}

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
                                             std::shared_ptr<ov::AlignedBuffer> staging_buffer_ptr,
                                             const ov::AnyMap& shared_view_params) {
    if (!remote_ctx) {
        if (!staging_buffer_ptr) {
            return ov::Tensor(type, shape);
        }
        // The tensor keeps the staging buffer alive: e.g. the view of a shared weight owns its source
        auto view = ov::make_tensor(type, shape, staging_buffer_ptr->data_as<char>());
        return ov::make_tensor(ov::SoPtr<ov::ITensor>{view, staging_buffer_ptr});
    }

    const auto& device = remote_ctx->get_device_name();
    if (ov::npuw::util::starts_with(device, "NPU")) {
        // TODO CVS-199039, CVS-199076
        // A host tensor cannot be created from a preexisting staging buffer: a staging buffer is a shared weight,
        // imported into the device instead
        if (staging_buffer_ptr) {
            return import_shared_weight_into_npu(remote_ctx, type, shape, staging_buffer_ptr, shared_view_params);
        }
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
    return m_transformation_uids.at(context_ids);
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

void ov::npuw::weights::TransformationWeightContextIDMapper::set_mapping(UID_Type uid,
                                                                         const WSContextIDs& context_ids) {
    OPENVINO_ASSERT(uid >= 0, "Transformation UID must be nonnegative: ", uid);
    OPENVINO_ASSERT(context_ids.first != ov::weight_sharing::invalid_source_id,
                    "Cannot map transformation UID ",
                    uid,
                    " to the invalid source ID");
    const auto reverse_it = m_transformation_uids.find(context_ids);
    OPENVINO_ASSERT(reverse_it == m_transformation_uids.end() || reverse_it->second == uid,
                    "Context IDs already map to a different transformation UID: ",
                    reverse_it == m_transformation_uids.end() ? uid : reverse_it->second);
    insert_mapping(uid, context_ids);
}

void ov::npuw::weights::TransformationWeightContextIDMapper::insert_mapping(UID_Type uid,
                                                                            const WSContextIDs& context_ids) {
    const auto [forward_it, inserted] = m_ov_context_ids.emplace(uid, context_ids);
    OPENVINO_ASSERT(forward_it->second == context_ids,
                    "Transformation UID already maps to different context IDs: ",
                    uid);
    try {
        m_transformation_uids.emplace(context_ids, uid);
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
    const std::string& device,
    const std::optional<SharedWeight>& shared_weight) {
    if (!m_context) {
        return {};
    }

    auto size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(size.has_value(), "LazyTensor size overflow, uid: ", transformation_uid, " device: ", device);

    if (shared_weight) {
        // A shared weight is not allocated nor copied: the bank tensor views the shared weight itself. As for the
        // device path, the uid is mapped to the IDs of the shared weight, so the bank serializes it as its own tensor.
        NPUW_ASSERT(shared_weight->buffer->size() == *size && "A shared weight does not match the bank tensor");
        register_external_shared_weight(transformation_uid, device, type, shape, *shared_weight);
        return shared_weight->buffer;
    }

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
        LOG_VERB(
            "WeightSharingContextAccessor::request_shared_weight_source_buffer - reusing shared buffer for source id: "
            << source_id << ", device: " << device);
        return shared_buffer;
    }

    auto shared_buffer = WeightSharingContextAccessor::create_shared_buffer(source_id, *size);
    register_shared_weight_source_for_weight(shared_buffer, device);
    register_transformed_constant(shared_buffer, transformation_uid, device, type, shape);
    return shared_buffer;
}

ov::weight_sharing::WeightBuffer
ov::npuw::weights::WeightSharingContextAccessor::register_tensor_as_shared_weight_source(
    UID_Type transformation_uid,
    const std::string& device,
    const ov::Tensor& tensor,
    const std::optional<SharedWeight>& shared_weight) {
    if (!m_context) {
        return {};
    }

    if (has_device_tensor(ov::get_tensor_impl(tensor))) {
        // The imported shared weight holds the data and owns its source: nothing to copy. As on the CPU path, the uid
        // is mapped to the IDs of the shared weight, so the bank serializes it as its own tensor (from the context:
        // the remote tensor has no host access).
        NPUW_ASSERT(shared_weight && "An imported weight must be a shared weight");
        register_external_shared_weight(transformation_uid,
                                        device,
                                        tensor.get_element_type(),
                                        tensor.get_shape(),
                                        *shared_weight);
        return shared_weight->buffer;
    }

    auto [existing, context_ids] = ids_mapper.get_or_create_ov_context_ids(transformation_uid);
    const auto [source_id, constant_id] = context_ids;
    NPUW_ASSERT(constant_id == 0 &&
                "register_tensor_as_shared_weight_source: Only constant_id 0 is supported for shared weight sources");

    LOG_DEBUG("WeightSharingContextAccessor::register_tensor_as_shared_weight_source - source id: "
              << source_id << ", device: " << device << ", size: " << tensor.get_size()
              << ", existed before: " << existing);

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
    const ov::Shape& shape) {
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
    ov::weight_sharing::set_constant(*m_context, transformed_constant);

    // CVS-198039 WeightMetaData has no m_shape
    // As weight sharing context doesn't include the shape of the constant in WeightMetaData,
    // we store and remember the transformed constant,
    // so that we can deserialize its ov::Tensor from raw buffer.
    m_transformed_weights_per_device[device].erase(transformation_uid);
    m_transformed_weights_per_device[device].emplace(transformation_uid, std::move(transformed_constant));
    LOG_DEBUG("WeightSharingContextAccessor::register_transformed_constant - m_transformed_weights_per_device: "
              << device << ", counts: " << m_transformed_weights_per_device[device].size());
}

std::optional<WeightSharingContextAccessor::SharedWeight>
ov::npuw::weights::WeightSharingContextAccessor::find_shared_weight(
    const std::shared_ptr<ov::op::v0::Constant>& constant) const {
    using ov::weight_sharing::Extension;
    if (!m_context || !constant) {
        return std::nullopt;
    }
    const auto source_id = Extension::get_constant_source_id(*constant);
    if (source_id == ov::weight_sharing::invalid_source_id) {
        return std::nullopt;
    }
    const auto constant_id = Extension::get_constant_id(*constant);
    const auto metas = m_context->m_weight_registry.find(source_id);
    if (metas == m_context->m_weight_registry.end()) {
        return std::nullopt;
    }
    const auto meta = metas->second.find(constant_id);
    if (meta == metas->second.end() || meta->second.m_size != constant->get_byte_size()) {
        return std::nullopt;
    }
    if (m_context->m_runtime_sources.count(source_id) == 0 && m_context->m_cache_sources.count(source_id) == 0) {
        return std::nullopt;
    }
    // The source is taken from the constant itself, not from the context: the context holds its sources weakly and
    // its entry may be a different instance viewing the same memory (each constant of a mapping has its own source).
    // The IDs are not enough: the constant must view exactly the registered region of its source.
    auto source = Extension::get_constant_source_buffer(*constant);
    const auto offset = meta->second.m_offset;
    const auto size = meta->second.m_size;
    if (!source || offset > source->size() || size > source->size() - offset ||
        source->data_as<const char>() + offset != static_cast<const char*>(constant->get_data_ptr())) {
        return std::nullopt;
    }
    auto buffer = std::make_shared<ov::SharedBuffer<ov::weight_sharing::WeightBuffer>>(source->data_as<char>() + offset,
                                                                                       size,
                                                                                       source);
    return SharedWeight{{source_id, constant_id}, std::move(source), std::move(buffer)};
}

void ov::npuw::weights::WeightSharingContextAccessor::register_external_shared_weight(
    UID_Type transformation_uid,
    const std::string& device,
    const element::Type& type,
    const ov::Shape& shape,
    const SharedWeight& shared_weight) {
    if (!m_context) {
        return;
    }
    const auto& context_ids = shared_weight.context_ids;
    ids_mapper.set_mapping(transformation_uid, context_ids);

    // The context holds its sources weakly: an expired entry (e.g. a mapped weights file nobody else holds) is
    // refreshed with the source of the constant, which the bank tensor owns, so that the export finds it.
    for (auto* sources : {&m_context->m_runtime_sources, &m_context->m_cache_sources}) {
        if (const auto it = sources->find(context_ids.first); it != sources->end()) {
            if (it->second.m_weights.expired()) {
                it->second.m_weights = shared_weight.source;
            }
            break;
        }
    }

    // CVS-198039 WeightMetaData has no m_shape: remember the type and shape like for the bank tensors.
    // The constant must not own the shared memory (the bank tensor does): build it over a non-owning buffer.
    auto non_owning_buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(shared_weight.buffer->data_as<char>(),
                                                                  shared_weight.buffer->size(),
                                                                  std::shared_ptr<void>{});
    m_transformed_weights_per_device[device].erase(transformation_uid);
    m_transformed_weights_per_device[device].emplace(transformation_uid,
                                                     ov::op::v0::Constant(type, shape, non_owning_buffer));
    LOG_DEBUG("WeightSharingContextAccessor::register_external_shared_weight - uid: "
              << transformation_uid << ", device: " << device << ", source id: " << context_ids.first
              << ", constant id: " << context_ids.second);
}

bool ov::npuw::weights::WeightSharingContextAccessor::serialize_native_format(ov::npuw::orc::Stream& stream) {
    using namespace ov::weight_sharing;
    NPUW_ASSERT(stream.output() &&
                "WeightSharingContextAccessor::serialize_native_format must receive an output stream");
    if (!m_context) {
        return false;
    }
    // NPUW serializes the device at first then stores tensor UID within each device section by the incremental order.
    // The bank tensors are the uids registered per device: the tensors allocated by the bank (source_id = uid + 1,
    // constant_id = 0) and the views of shared weights (register_external_shared_weight(): the IDs of the shared
    // weight).
    std::map<std::string, std::set<UID_Type>> uids_per_device;
    for (const auto& [device, transformed_weights] : m_transformed_weights_per_device) {
        for (const auto& [uid, transformed_constant] : transformed_weights) {
            uids_per_device[device].insert(uid);
        }
    }

    // serialization
    std::size_t bank_size = uids_per_device.size();
    LOG_DEBUG("WeightSharingContextAccessor::serialize_native_format - total devices: " << bank_size);
    stream & bank_size;
    for (const auto& [device, uids] : uids_per_device) {
        // 1) serialize the name of the device
        auto device_name = device;
        stream & device_name;

        // 2) serialize the number of UIDs for this device
        size_t num_weights = uids.size();
        LOG_DEBUG("WeightSharingContextAccessor::serialize_native_format - total weights for device " << device << ": "
                                                                                                      << num_weights);
        stream & num_weights;

        // serialize weights in the incrementing order of UIDs
        for (auto uid : uids) {
            const auto context_ids = ids_mapper.get_ov_context_ids(uid);
            NPUW_ASSERT(context_ids.has_value() && "NPUW: a bank tensor has no weight sharing context IDs");
            const auto [source_id, constant_id] = *context_ids;
            const auto weight_reg_it = m_context->m_weight_registry.find(source_id);
            NPUW_ASSERT(weight_reg_it != m_context->m_weight_registry.end() && "NPUW: Weight not found in registry");
            const auto weight_meta_it = weight_reg_it->second.find(constant_id);
            NPUW_ASSERT(weight_meta_it != weight_reg_it->second.end() && "NPUW: Weight not found in registry");
            const WeightMetaData& weight_meta = weight_meta_it->second;

            // 3) serialize the uid
            stream & uid;
            bool is_initialized = true;  // once the weight is found in m_weight_registry, it is considered initialized
            stream & is_initialized;

            // 4) serialize the weight metadata
            auto type_str = weight_meta.m_type.to_string();
            /*CVS-198039 WeightMetaData has no m_shape*/
            const auto& transformed_constant = get_transformed_constant(device, uid);
            auto shape = transformed_constant.get_shape();
            auto byte_size = weight_meta.m_size;
            stream & type_str & shape & byte_size;

            // 5) finally serialize the actual weight data: a bank tensor's source is a runtime source, a shared
            // weight's source may be a cache source as well (e.g. a mapped weights file)
            WeightBuffer source_buffer;
            for (const auto* sources : {&m_context->m_runtime_sources, &m_context->m_cache_sources}) {
                if (const auto source_it = sources->find(source_id); source_it != sources->end()) {
                    source_buffer = source_it->second.m_weights.lock();
                    break;
                }
            }
            OPENVINO_ASSERT(source_buffer,
                            "WeightSharingContextAccessor: source buffer for source id: ",
                            source_id,
                            " must exist");
            OPENVINO_ASSERT(weight_meta.m_offset <= source_buffer->size() &&
                                weight_meta.m_size <= source_buffer->size() - weight_meta.m_offset,
                            "WeightSharingContextAccessor: weight of source id: ",
                            source_id,
                            " is out of the source buffer");
            LOG_VERB("WeightSharingContextAccessor::serialize_native_format - serializing weight data for uid: "
                     << uid << ", source_id: " << source_id << ", constant_id: " << constant_id
                     << ", size: " << weight_meta.m_size);
            stream.bytes(source_buffer->data_as<char>() + weight_meta.m_offset, weight_meta.m_size);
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

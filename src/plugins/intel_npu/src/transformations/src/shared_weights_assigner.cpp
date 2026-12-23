// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_weights_assigner.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <sstream>

#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/util/node_util.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/common_util.hpp"
#include "openvino/util/math_util.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

void SharedWeightsAssigner::Statistic::set_collection_statistics(size_t collected_constants_count,
                                                                 size_t constant_cannot_be_shared_count) {
    this->collected_constants_count = collected_constants_count;
    this->constant_cannot_be_shared_count = constant_cannot_be_shared_count;
}

void SharedWeightsAssigner::Statistic::set_partition_statistics(const PartitionedConstants& partitioned_constants,
                                                                size_t alignment) {
    partition_constant_counts.clear();
    partition_constant_counts.reserve(partitioned_constants.size());
    total_shared_constant_bytes = 0;
    total_non_shared_constant_bytes_released = 0;

    for (const auto& partition : partitioned_constants) {
        partition_constant_counts.push_back(partition.size());
        for (const auto& constant : partition) {
            total_shared_constant_bytes += ov::util::align_size_up(constant->get_byte_size(), alignment);
            total_non_shared_constant_bytes_released += constant->get_byte_size();
        }
    }
}

void SharedWeightsAssigner::Statistic::set_already_shared_statistics(
    const AlreadySharedConstants& already_shared_constants) {
    already_shared_constants_count = already_shared_constants.size();
    total_already_shared_constant_bytes = 0;
    for (const auto& already_shared : already_shared_constants) {
        total_already_shared_constant_bytes += already_shared.constant->get_byte_size();
    }
}

std::string SharedWeightsAssigner::Statistic::to_string() const {
    std::ostringstream oss;
    oss << "collected_constants_count=" << collected_constants_count
        << ", constant_cannot_be_shared_count=" << constant_cannot_be_shared_count
        << ", total_shared_constant_bytes=" << total_shared_constant_bytes
        << ", total_non_shared_constant_bytes_released=" << total_non_shared_constant_bytes_released
        << ", already_shared_constants_count=" << already_shared_constants_count
        << ", total_already_shared_constant_bytes=" << total_already_shared_constant_bytes
        << ", partitions=" << partition_constant_counts.size() << " [";
    for (size_t i = 0; i < partition_constant_counts.size(); ++i) {
        if (i != 0) {
            oss << ",";
        }
        oss << partition_constant_counts[i];
    }
    oss << "]";
    return oss.str();
}

StatisticsView SharedWeightsAssigner::Statistic::make_view() const {
    StatisticsView view;
    view.values = {{"partition_constant_counts.size", partition_constant_counts.size()},
                   {"collected_constants_count", collected_constants_count},
                   {"constant_cannot_be_shared_count", constant_cannot_be_shared_count},
                   {"total_shared_constant_bytes", total_shared_constant_bytes},
                   {"total_non_shared_constant_bytes_released", total_non_shared_constant_bytes_released},
                   {"already_shared_constants_count", already_shared_constants_count},
                   {"total_already_shared_constant_bytes", total_already_shared_constant_bytes}};
    return view;
}

SharedWeightsAssigner::SharedWeightsAssigner(Options options) : m_options(std::move(options)) {
    if (!m_options.source_id_generator) {
        m_options.source_id_generator = []() {
            // TODO The randomized counter start only reduces cross-process collision risk; it does not guarantee
            // unique IDs across processes or against mmap source IDs, and IDs are not stable across process runs.
            // Reliable cross-model weight sharing requires IDs that are persistent across processes, unique across
            // weight banks in one process, and distinguishable from mmap source IDs.
            static std::atomic<ov::weight_sharing::DataID> source_id_counter{[] {
                using ov::weight_sharing::DataID;
                std::uniform_int_distribution<DataID> distribution(1, std::numeric_limits<DataID>::max());
                try {
                    std::random_device random_device;
                    return distribution(random_device);
                } catch (const std::exception&) {
                    // std::random_device may throw on some platforms: fall back to a clock-based seed
                    std::mt19937_64 engine(
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
                    return distribution(engine);
                }
            }()};
            // The counter wraps around on overflow: never hand out the reserved invalid ID.
            auto next_valid_source_id = []() {
                ov::weight_sharing::DataID id;
                do {
                    id = source_id_counter.fetch_add(1, std::memory_order_relaxed);
                } while (id == ov::weight_sharing::invalid_source_id);
                return id;
            };
            return next_valid_source_id();
        };
    }
    m_min_relocate_bytes = static_cast<size_t>(::ov::util::get_system_page_size());
}

SharedWeightsAssigner::CollectResult SharedWeightsAssigner::collect_and_partition(
    const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(model, "Model for assigning shared weights must not be null");
    OPENVINO_ASSERT(
        !m_options.single_weight_shared_source_size_max || *m_options.single_weight_shared_source_size_max > 0,
        "single_weight_shared_source_size_max must be greater than zero");

    CollectResult result;

    auto [constants_to_share, already_shared_constants, constant_cannot_be_shared_count] =
        collect_weights_to_share(model);
    result.statistic.set_collection_statistics(constants_to_share.size() + already_shared_constants.size(),
                                               constant_cannot_be_shared_count);

    result.partitioned_constants = partition_constants_by_size(std::move(constants_to_share));
    result.statistic.set_partition_statistics(result.partitioned_constants, m_min_relocate_bytes);

    result.already_shared_constants = std::move(already_shared_constants);
    result.statistic.set_already_shared_statistics(result.already_shared_constants);

    return result;
}

SharedSourcesWithConstants SharedWeightsAssigner::mutate_model_with_constant_sharing(
    PartitionedConstants&& partitioned_constants) {
    // Take ownership: from here on the caller's container is empty and this function holds the only references,
    // so each original constant is released as soon as its replacement is in the model, not at function exit.
    // This keeps the peak extra memory close to one source buffer instead of a full copy of all shared weights.
    PartitionedConstants owned_partitions = std::move(partitioned_constants);

    SharedSourcesWithConstants shared_sources;
    for (auto& partition : owned_partitions) {
        auto shared_source = make_shared_source(partition);
        // By consideration with ov::Core, the constant ID is a weight offset in the shared source buffer
        // The offset allows distinguishing between different constants within the same shared source buffer.
        // Thus the offsets as the constant IDs serves two purposes:
        // 1. provides uniqueness of the constant in terms of source_id
        // 2. keeps consecutive constants properly ordered within the shared source buffer.
        size_t constant_id = 0;
        std::vector<SharedConstant> shared_constants;
        for (auto& constant : partition) {
            auto const_descriptor =
                ::ov::create_base_descriptor(shared_source->get_descriptor()->get_id(), constant_id, shared_source);
            auto constant_shared_buffer = std::make_shared<::ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
                shared_source->data_as<char>() + constant_id,
                constant->get_byte_size(),
                shared_source,
                const_descriptor);
            constant_id += get_constant_aligned_size(*constant);
            auto shared_constant = std::make_shared<ov::op::v0::Constant>(constant->get_element_type(),
                                                                          constant->get_shape(),
                                                                          constant_shared_buffer);
            shared_constant->set_friendly_name(constant->get_friendly_name());
            ov::copy_runtime_info(constant, shared_constant);
            std::memcpy(constant_shared_buffer->data(), constant->get_data_ptr(), constant->get_byte_size());

            // Preserve the weightless-cache attribute: copy_runtime_info drops it (is_copyable()==false).
            if (m_options.preserve_weightless_cache_attr) {
                ov::copy_weightless_cache_attr(constant, shared_constant);
            }

            ov::replace_node(constant, shared_constant);
            ov::weight_sharing::Extension::hint_evict(*constant);
            shared_constants.push_back(shared_constant);
            // Drop our reference to the original: its data can be freed now (unless other holders remain).
            constant.reset();
        }
        partition.clear();
        shared_sources.emplace_back(std::move(shared_source), std::move(shared_constants));
    }
    return shared_sources;
}

bool SharedWeightsAssigner::constant_can_be_shared(const ov::op::v0::Constant& constant) const {
    // Only trivially copyable element types can be relocated with a raw memcpy. A string constant holds
    // std::string objects whose heap pointers would be duplicated (dangling once the original is destroyed)
    // and whose destructors would never run in a plain AlignedBuffer.
    const auto element_type = constant.get_element_type();
    if (element_type == ov::element::string || element_type == ov::element::dynamic) {
        return false;
    }

    if (constant.get_byte_size() < m_min_relocate_bytes) {
        return false;
    }

    bool needs_conversion = false;
    for (auto it = m_options.shared_device_contexts.begin();
         !needs_conversion && it != m_options.shared_device_contexts.end();
         ++it) {
        // get_hetero_devices() does not trim whitespace, so "NPU, GPU" yields " GPU"
        const std::string device_context{ov::util::trim(*it)};

        // Reconcile the constant's data type with the requirements of all shared device contexts
        if (ov::DeviceIDParser(device_context).get_device_name() == "GPU") {
            if (constant.get_output_element_type(0) == ov::element::f64 ||
                constant.get_output_element_type(0) == ov::element::i64 ||
                constant.get_output_element_type(0) == ov::element::u32 ||
                constant.get_output_element_type(0) == ov::element::u16 ||
                constant.get_output_element_type(0) == ov::element::u64 ||
                constant.get_output_element_type(0) == ov::element::i16) {
                needs_conversion = true;
            }
        } else if (ov::DeviceIDParser(device_context).get_device_name() == "NPU") {
            // NPUW converts bf16 weights to f16 before partitioning: a shared bf16 constant would be replaced.
            if (constant.get_output_element_type(0) == ov::element::bf16) {
                needs_conversion = true;
            }
        }
    }
    return !needs_conversion;
}

bool SharedWeightsAssigner::constant_fits_source_limit(const ov::op::v0::Constant& constant) const {
    // Without a per-source limit every constant gets its own source, so there is nothing to exceed.
    return !m_options.single_weight_shared_source_size_max ||
           get_constant_aligned_size(constant) <= *m_options.single_weight_shared_source_size_max;
}

std::optional<AlreadySharedConstant> SharedWeightsAssigner::as_page_aligned_mapped_constant(
    const SharedConstant& constant) const {
    // TODO/REVIEW: the detection relies on OpenVINO core internals. The IR frontend reading with mmap gives every
    // constant a buffer whose descriptor is derived from the mapping descriptor: its source buffer is created by
    // MMapDescriptor::get_source_buffer() as SharedBuffer<std::shared_ptr<void>> over the whole mapping, its source ID
    // is the ID of the mapping and its constant ID is the offset in the mapping. A dedicated core query (e.g.
    // "is this source a file mapping") would be more robust.
    const auto source = ov::weight_sharing::Extension::get_constant_source_buffer(*constant);
    if (!source) {
        return std::nullopt;
    }
    const bool is_mapped =
        dynamic_cast<const ::ov::SharedBuffer<std::shared_ptr<void>>*>(source.get()) != nullptr ||
        dynamic_cast<const ::ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>*>(source.get()) != nullptr;
    if (!is_mapped) {
        return std::nullopt;
    }

    const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*constant);
    if (source_id == ov::weight_sharing::invalid_source_id) {
        // e.g. a read-write mapping has no ID: it cannot be referenced in a context
        return std::nullopt;
    }
    const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*constant);
    const auto data = static_cast<const char*>(constant->get_data_ptr());
    const auto source_begin = source->data_as<const char>();
    // The constant must view the mapping at its constant ID (offset).
    if (constant_id > source->size() || constant->get_byte_size() > source->size() - constant_id ||
        data != source_begin + constant_id) {
        return std::nullopt;
    }
    // A mapping starts at a page boundary; only the constants starting at a page boundary can be shared as they are.
    if (reinterpret_cast<std::uintptr_t>(data) % m_min_relocate_bytes != 0) {
        return std::nullopt;
    }
    return AlreadySharedConstant{constant, source, source_id, constant_id};
}

std::tuple<std::vector<SharedConstant>, AlreadySharedConstants, size_t> SharedWeightsAssigner::collect_weights_to_share(
    const std::shared_ptr<ov::Model>& model) const {
    std::vector<SharedConstant> constants_to_share;
    AlreadySharedConstants already_shared_constants;
    size_t constant_cannot_be_shared_count = 0;
    for (const auto& op : model->get_ops()) {
        auto shared_weight_candidate = std::dynamic_pointer_cast<ov::op::v0::Constant>(op);
        if (!shared_weight_candidate) {
            continue;
        }

        if (!constant_can_be_shared(*shared_weight_candidate)) {
            ++constant_cannot_be_shared_count;
            continue;
        }
        // Not copied, so the per-source limit does not apply
        if (auto already_shared = as_page_aligned_mapped_constant(shared_weight_candidate)) {
            already_shared_constants.push_back(std::move(*already_shared));
            continue;
        }
        if (!constant_fits_source_limit(*shared_weight_candidate)) {
            ++constant_cannot_be_shared_count;
            continue;
        }
        constants_to_share.push_back(shared_weight_candidate);
    }
    return {constants_to_share, already_shared_constants, constant_cannot_be_shared_count};
}

PartitionedConstants SharedWeightsAssigner::partition_constants_by_size(std::vector<SharedConstant>&& constants) const {
    PartitionedConstants partitioned_constants;
    if (!m_options.single_weight_shared_source_size_max) {
        // No per-source limit: one source per constant.
        partitioned_constants.reserve(constants.size());
        for (auto&& constant : constants) {
            partitioned_constants.push_back({std::move(constant)});
        }
        return partitioned_constants;
    }

    std::vector<SharedConstant> current_partition;
    size_t current_partition_size = 0;
    for (auto&& constant : constants) {
        size_t constant_size = get_constant_aligned_size(*constant);
        const size_t max_source_size = *m_options.single_weight_shared_source_size_max;
        // constant_can_be_shared() filters out constants larger than the limit; the subtraction below relies on it
        OPENVINO_ASSERT(constant_size <= max_source_size,
                        "Aligned constant size (",
                        constant_size,
                        " bytes) exceeds the shared source size limit (",
                        max_source_size,
                        " bytes)");
        if (constant_size > max_source_size - current_partition_size) {
            if (!current_partition.empty()) {
                partitioned_constants.emplace_back(std::move(current_partition));
                current_partition.clear();
                current_partition_size = 0;
            }
        }
        current_partition.push_back(constant);
        current_partition_size += constant_size;
    }
    if (!current_partition.empty()) {
        partitioned_constants.emplace_back(std::move(current_partition));
    }
    return partitioned_constants;
}

std::shared_ptr<ov::AlignedBuffer> SharedWeightsAssigner::make_shared_source(
    const std::vector<SharedConstant>& partition) const {
    size_t total_partition_size = 0;
    for (const auto& constant : partition) {
        total_partition_size += get_constant_aligned_size(*constant);
    }

    const ov::weight_sharing::DataID source_id = m_options.source_id_generator();
    auto raw = std::make_shared<ov::AlignedBuffer>(total_partition_size, m_min_relocate_bytes);

    return std::make_shared<::ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        raw->data_as<char>(),
        raw->size(),
        raw,
        ::ov::create_base_descriptor(source_id, 0, raw));
}

size_t SharedWeightsAssigner::get_constant_aligned_size(const ov::op::v0::Constant& constant) const {
    return ov::util::align_size_up(constant.get_byte_size(), m_min_relocate_bytes);
}

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov

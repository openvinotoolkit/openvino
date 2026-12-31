// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "shared_weights_types.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

/**
 * @brief Collects model constants eligible for sharing and replaces them with constants backed by shared sources.
 *
 * Constants smaller than the system page size, larger than the configured per-source limit (if any), or requiring
 * conversion for a configured device context are not shared. Without a per-source limit each constant is placed
 * into its own source.
 *
 * Eligible constants that already view a page-aligned region of a memory-mapped weights file are not copied: they
 * are reported separately (CollectResult::already_shared_constants) and stay in the model as they are.
 */
class SharedWeightsAssigner {
public:
    /// Configuration used when selecting and creating shared weight sources.
    struct Options {
        /// Device contexts whose data type requirements are considered when selecting constants.
        std::vector<std::string> shared_device_contexts;
        /// Maximum aligned size, in bytes, of one shared source buffer.
        /// When empty (default), every constant gets its own source whose size is the page-aligned size of the
        /// constant, so the constant offset within its source is always 0. Set an explicit value to pack several
        /// constants into one source; use std::numeric_limits<size_t>::max() to put all eligible constants of the
        /// model into a single source.
        std::optional<size_t> single_weight_shared_source_size_max;
        /// Whether to copy the weightless-cache runtime attribute to replacement constants.
        bool preserve_weightless_cache_attr = true;
        /// Generates source IDs for newly allocated shared source buffers.
        std::function<ov::weight_sharing::DataID()> source_id_generator;
    };

    /// Counts and byte totals describing collection and partitioning results.
    struct Statistic {
        /// Number of eligible constants in each shared source.
        std::vector<size_t> partition_constant_counts;
        /// Number of constants selected for sharing.
        size_t collected_constants_count = 0;
        /// Number of model constants rejected for sharing.
        size_t constant_cannot_be_shared_count = 0;
        /// Total aligned size, in bytes, of the constants in shared sources.
        size_t total_shared_constant_bytes = 0;
        /// Sum of original constant data sizes represented by shared constants.
        size_t total_non_shared_constant_bytes_released = 0;
        /// Number of eligible constants already page-aligned in a memory-mapped file (shared without a copy).
        size_t already_shared_constants_count = 0;
        /// Sum of the data sizes of the constants already page-aligned in a memory-mapped file.
        size_t total_already_shared_constant_bytes = 0;

        /// Sets the counts recorded during constant collection.
        /// @param collected_constants_count Number of constants selected for sharing.
        /// @param constant_cannot_be_shared_count Number of constants rejected for sharing.
        void set_collection_statistics(size_t collected_constants_count, size_t constant_cannot_be_shared_count);

        /// Computes per-partition counts and byte totals.
        /// @param partitioned_constants Constants grouped by shared source.
        /// @param alignment Alignment in bytes used for each constant in a source.
        void set_partition_statistics(const PartitionedConstants& partitioned_constants, size_t alignment);

        /// Computes the count and byte total of the constants already page-aligned in a memory-mapped file.
        /// @param already_shared_constants Constants shared without a copy.
        void set_already_shared_statistics(const AlreadySharedConstants& already_shared_constants);

        /// Formats the recorded statistics as a string.
        /// @return A human-readable representation of the statistics.
        std::string to_string() const;

        /// Creates a view of the recorded statistics: each value is named after its variable.
        /// partition_constant_counts is a list: its size (the number of shared sources) is named
        /// "partition_constant_counts.size".
        /// @return The named statistic values.
        StatisticsView make_view() const;
    };

    /// Collection statistics and the constants grouped for sharing.
    struct CollectResult {
        Statistic statistic;
        /// Eligible constants to copy into newly allocated page-aligned sources.
        PartitionedConstants partitioned_constants;
        /// Eligible constants already page-aligned in a memory-mapped file: shared as they are, not copied.
        AlreadySharedConstants already_shared_constants;
    };

    /// Creates an assigner with the supplied configuration.
    /// @param options Device compatibility, source sizing, and attribute-preservation options.
    explicit SharedWeightsAssigner(Options options);

    /// Selects constants eligible for sharing and groups them within the configured source-size limit.
    /// @param model Model whose constants are inspected.
    /// @return Collection statistics and the resulting constant partitions.
    CollectResult collect_and_partition(const std::shared_ptr<ov::Model>& model);

    /// Replaces each partition's constants in the model with constants backed by a shared source buffer.
    /// Takes ownership of @p partitioned_constants: the caller's container is empty after the call.
    /// The constants must come from collect_and_partition() on the same model, which must not have been modified
    /// in between.
    /// @param partitioned_constants Constants grouped by shared source, typically from collect_and_partition().
    /// @return Each allocated source buffer paired with the replacement constants backed by it.
    SharedSourcesWithConstants mutate_model_with_constant_sharing(PartitionedConstants&& partitioned_constants);

private:
    bool constant_can_be_shared(const ov::op::v0::Constant& constant) const;

    bool constant_fits_source_limit(const ov::op::v0::Constant& constant) const;

    std::optional<AlreadySharedConstant> as_page_aligned_mapped_constant(const SharedConstant& constant) const;

    std::tuple<std::vector<SharedConstant>, AlreadySharedConstants, size_t> collect_weights_to_share(
        const std::shared_ptr<ov::Model>& model) const;

    PartitionedConstants partition_constants_by_size(std::vector<SharedConstant>&& constants) const;

    std::shared_ptr<ov::AlignedBuffer> make_shared_source(const std::vector<SharedConstant>& partition) const;

    size_t get_constant_aligned_size(const ov::op::v0::Constant& constant) const;

    Options m_options;
    size_t m_min_relocate_bytes = 0;
};

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

using SharedConstant = std::shared_ptr<ov::op::v0::Constant>;
using PartitionedConstants = std::vector<std::vector<SharedConstant>>;
using SharedSourceAndConstants = std::pair<std::shared_ptr<ov::AlignedBuffer>, std::vector<SharedConstant>>;
using SharedSourcesWithConstants = std::vector<SharedSourceAndConstants>;

/// A constant that already views a page-aligned region of a memory-mapped weights file.
/// It is shared as it is: the model keeps it, no copy is made.
struct AlreadySharedConstant {
    /// The constant of the model.
    SharedConstant constant;
    /// The buffer of the whole mapping the constant views (Extension::get_constant_source_buffer()).
    ov::weight_sharing::WeightBuffer source;
    /// ID of the mapping (the source ID of the constant's buffer descriptor).
    ov::weight_sharing::DataID source_id = ov::weight_sharing::invalid_source_id;
    /// Offset of the constant in the mapping (the constant ID of the constant's buffer descriptor).
    ov::weight_sharing::DataID constant_id = ov::weight_sharing::invalid_constant_id;
};
using AlreadySharedConstants = std::vector<AlreadySharedConstant>;

/// Named statistic values (e.g. counts and byte totals of the shared weights assignment), detached from the type
/// which collected them.
struct StatisticsView {
    /// Formats the values, one "name: value" per line sorted by name; the values whose name contains "bytes" in MiB.
    /// @return A human-readable representation of the values.
    std::string to_string() const;
    /// The values by name (the name of the statistic variable).
    std::unordered_map<std::string, std::size_t> values;
};

struct SharedWeightsResult {
    /// Source buffers allocated for the copied constants.
    std::vector<std::shared_ptr<ov::AlignedBuffer>> sources;
    /// Context registering every shared constant: the copied ones (runtime sources) and the ones already page-aligned
    /// in a mapped file (cache sources: the mappings). The context holds the sources weakly: the mappings stay alive
    /// only as long as their constants, take strong references to them while the model is alive if needed.
    std::shared_ptr<ov::weight_sharing::Context> context;
    /// Statistics of the constants collection and partitioning (SharedWeightsAssigner::Statistic::make_view()).
    StatisticsView statistics;
};

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
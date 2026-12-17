// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/rank_weights.hpp"

#include <numeric>
#include <unordered_map>

#include "mp_transformations/annotations.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/util/math_util.hpp"

namespace ov::mp::tp {
namespace {

size_t device_bytes(const ov::op::v0::Constant& constant, const ov::element::Type& constant_precision) {
    const auto type = constant.get_element_type();
    if (type.is_real() && constant_precision.is_real() && constant_precision.bitwidth() < type.bitwidth())
        return ov::util::get_memory_size(constant_precision, ov::shape_size(constant.get_shape()));
    return constant.get_byte_size();
}

}  // namespace

RankWeights rank_weights(const ov::Model& analyzed, uint32_t world_size, const ov::element::Type& constant_precision) {
    // The constants each rank holds a share of, with the annotation that says which.
    std::unordered_map<const ov::Node*, const ShardAnnotation*> split;
    for (const auto& node : analyzed.get_ops()) {
        const auto* annotation = get_shard(*node);
        if (annotation && annotation->elements.empty() && ov::is_type<ov::op::v0::Constant>(node))
            split.emplace(node.get(), annotation);
    }

    RankWeights weights;
    weights.per_rank.assign(world_size, 0);
    for (const auto& node : analyzed.get_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!constant)
            continue;
        const size_t bytes = device_bytes(*constant, constant_precision);
        const auto it = split.find(node.get());
        if (it == split.end()) {
            weights.replicated += bytes;
            continue;
        }
        weights.split += bytes;
        const auto& segments = it->second->segments;
        const size_t total =
            std::accumulate(segments.begin(), segments.end(), size_t{0}, [](size_t sum, const Segment& s) {
                return sum + s.length;
            });
        for (uint32_t rank = 0; rank < world_size; ++rank)
            weights.per_rank[rank] += total == 0 ? bytes
                                                 : bytes / total * rank_length(segments, rank, world_size) +
                                                       bytes % total * rank_length(segments, rank, world_size) / total;
    }
    for (auto& bytes : weights.per_rank)
        bytes += weights.replicated;
    return weights;
}

size_t min_world_size(const RankWeights& weights, size_t free_bytes) {
    if (weights.replicated >= free_bytes)
        return 0;
    const size_t room = free_bytes - weights.replicated;
    return std::max<size_t>(1, ov::util::ceil_div<size_t>(weights.split, room));
}

}  // namespace ov::mp::tp

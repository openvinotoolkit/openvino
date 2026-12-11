// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/rank_weights.hpp"

#include <numeric>
#include <unordered_map>

#include "openvino/core/except.hpp"
#include "openvino/op/constant.hpp"
#include "mp_transformations/annotations.hpp"

namespace ov {
namespace mp {
namespace tp {
namespace {

size_t device_bytes_for_elements(ov::element::Type type, size_t elements) {
    OPENVINO_ASSERT(type.is_static(), "[MP][TP] Cannot compute device weight size for dynamic element type");
    if (type == ov::element::f32 || type == ov::element::f64)
        return elements * 2;
    const size_t bitwidth = type.bitwidth();
    if (bitwidth >= 8)
        return elements * (bitwidth / 8);
    return (elements * bitwidth + 7) / 8;
}

size_t device_bytes(const ov::op::v0::Constant& constant) {
    const auto type = constant.get_element_type();
    if (type == ov::element::f32 || type == ov::element::f64)
        return ov::shape_size(constant.get_shape()) * 2;
    return constant.get_byte_size();
}

}  // namespace

RankWeights rank_weights(const ov::Model& analyzed, uint32_t world_size) {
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
        const size_t bytes = device_bytes(*constant);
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
        const size_t elements = ov::shape_size(constant->get_shape());
        const auto type = constant->get_element_type();
        for (uint32_t rank = 0; rank < world_size; ++rank) {
            if (total == 0) {
                weights.per_rank[rank] += bytes;
            } else if (elements % total == 0 && type != ov::element::string) {
                const size_t rank_elems = elements / total * rank_length(segments, rank, world_size);
                weights.per_rank[rank] += device_bytes_for_elements(type, rank_elems);
            } else {
                const size_t len = rank_length(segments, rank, world_size);
                weights.per_rank[rank] += bytes / total * len + bytes % total * len / total;
            }
        }
    }
    for (auto& bytes : weights.per_rank)
        bytes += weights.replicated;
    return weights;
}

size_t min_world_size(const RankWeights& weights, size_t free_bytes) {
    if (weights.replicated >= free_bytes)
        return 0;
    const size_t room = free_bytes - weights.replicated;
    return std::max<size_t>(1, (weights.split + room - 1) / room);
}

}  // namespace tp
}  // namespace mp
}  // namespace ov

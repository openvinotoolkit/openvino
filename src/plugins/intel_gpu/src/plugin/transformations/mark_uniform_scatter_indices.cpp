// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mark_uniform_scatter_indices.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

bool is_unit_dim(const ov::Dimension& dim) {
    return dim.is_static() && dim.get_length() == 1;
}

bool are_aligned_non_scatter_dims_unit(const ov::PartialShape& src_shape, const ov::PartialShape& dst_shape, int64_t start_axis, int64_t axis) {
    const int64_t src_rank = src_shape.rank().get_length();
    const int64_t dst_rank = dst_shape.rank().get_length();
    if (start_axis < 0) {
        return false;
    }
    for (int64_t d = start_axis; d < dst_rank; ++d) {
        const int64_t src_d = d - start_axis;
        if (d != axis && !is_unit_dim(dst_shape[d]) && src_d < src_rank && !is_unit_dim(src_shape[src_d])) {
            return false;
        }
    }
    return true;
}

std::optional<int64_t> get_normalized_scatter_axis(const std::shared_ptr<ov::Node>& scatter) {
    const auto& data_rank = scatter->get_input_partial_shape(0).rank();
    if (data_rank.is_dynamic()) {
        return std::nullopt;
    }
    const auto axis_const = ov::as_type_ptr<ov::op::v0::Constant>(scatter->get_input_node_shared_ptr(3));
    if (!axis_const) {
        return std::nullopt;
    }
    const auto axis_values = axis_const->cast_vector<int64_t>();
    if (axis_values.size() != 1) {
        return std::nullopt;
    }
    return ov::util::try_normalize_axis(axis_values[0], data_rank, *scatter);
}

std::shared_ptr<ov::Node> get_indices_producer(const std::shared_ptr<ov::Node>& scatter) {
    auto indices_node = scatter->get_input_node_shared_ptr(1);
    if (ov::is_type<ov::op::v0::Convert>(indices_node)) {
        return indices_node->get_input_node_shared_ptr(0);
    }
    return indices_node;
}

ov::pass::pattern::op::Predicate has_reduction() {
    using namespace ov::pass::pattern;
    return attrs_match({{"reduction", "sum"}}) || attrs_match({{"reduction", "prod"}}) || attrs_match({{"reduction", "min"}}) ||
           attrs_match({{"reduction", "max"}}) || attrs_match({{"reduction", "mean"}});
}

}  // namespace

MarkUniformScatterIndicesAlignedBroadcast::MarkUniformScatterIndicesAlignedBroadcast() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    auto src_m = any_input(has_static_rank());
    const auto is_aligned_broadcast = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto broadcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(output.get_node_shared_ptr());
            if (!broadcast) {
                return false;
            }
            const auto type = broadcast->get_broadcast_spec().m_type;
            return type == ov::op::BroadcastType::NUMPY || type == ov::op::BroadcastType::BIDIRECTIONAL || type == ov::op::BroadcastType::PDPD;
        },
        "is_aligned_broadcast");
    // v3::Broadcast has 2 inputs for NUMPY/BIDIRECTIONAL/PDPD, while v1::Broadcast adds a dummy 3rd axes_mapping input.
    auto producer_m = wrap_type<ov::op::util::BroadcastBase>({src_m, any_input()}, rank_more_than(0) && is_aligned_broadcast) |
                      wrap_type<ov::op::util::BroadcastBase>({src_m, any_input(), any_input()}, rank_more_than(0) && is_aligned_broadcast);
    auto indices_m = optional<ov::op::v0::Convert>({producer_m});
    auto axis_m = wrap_const();

    const auto uniform_indices = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto scatter = output.get_node_shared_ptr();
            const auto axis = get_normalized_scatter_axis(scatter);
            const auto broadcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(get_indices_producer(scatter));
            if (!axis || !broadcast) {
                return false;
            }
            const auto& spec = broadcast->get_broadcast_spec();
            if (spec.m_type != ov::op::BroadcastType::NUMPY && spec.m_type != ov::op::BroadcastType::BIDIRECTIONAL &&
                spec.m_type != ov::op::BroadcastType::PDPD) {
                return false;
            }
            const auto& src_shape = broadcast->get_input_partial_shape(0);
            const auto& dst_shape = broadcast->get_output_partial_shape(0);
            if (src_shape.rank().is_dynamic() || dst_shape.rank().is_dynamic()) {
                return false;
            }
            const int64_t src_rank = src_shape.rank().get_length();
            const int64_t dst_rank = dst_shape.rank().get_length();
            const int64_t start_axis = (spec.m_type == ov::op::BroadcastType::PDPD && spec.m_axis != -1) ? spec.m_axis : (dst_rank - src_rank);
            return are_aligned_non_scatter_dims_unit(src_shape, dst_shape, start_axis, *axis);
        },
        "aligned_broadcast_uniform_along_non_scatter_axes");

    auto scatter_m =
        wrap_type<ov::op::v12::ScatterElementsUpdate>({any_input(has_static_rank()), indices_m, any_input(), axis_m}, has_reduction() && uniform_indices);

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        const auto scatter = m.get_match_root();
        if (transformation_callback(scatter)) {
            return false;
        }
        scatter->get_rt_info()[SCATTER_UNIFORM_INDICES_KEY] = true;
        return false;
    };

    register_matcher(std::make_shared<Matcher>(scatter_m, "MarkUniformScatterIndicesAlignedBroadcast"), callback);
}

MarkUniformScatterIndicesExplicitBroadcast::MarkUniformScatterIndicesExplicitBroadcast() {
    using namespace ov::pass::pattern;

    auto src_m = any_input(has_static_rank());
    const auto is_explicit_broadcast = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto broadcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(output.get_node_shared_ptr());
            return broadcast && broadcast->get_broadcast_spec().m_type == ov::op::BroadcastType::NONE;
        },
        "is_explicit_broadcast");
    auto producer_m = wrap_type<ov::op::util::BroadcastBase>({src_m, any_input(), any_input()}, rank_more_than(0) && is_explicit_broadcast);
    auto indices_m = optional<ov::op::v0::Convert>({producer_m});
    auto axis_m = wrap_const();

    const auto uniform_indices = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto scatter = output.get_node_shared_ptr();
            const auto axis = get_normalized_scatter_axis(scatter);
            const auto broadcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(get_indices_producer(scatter));
            if (!axis || !broadcast || broadcast->get_broadcast_spec().m_type != ov::op::BroadcastType::NONE) {
                return false;
            }
            const auto& src_shape = broadcast->get_input_partial_shape(0);
            const auto& dst_shape = broadcast->get_output_partial_shape(0);
            if (src_shape.rank().is_dynamic() || dst_shape.rank().is_dynamic()) {
                return false;
            }
            const int64_t src_rank = src_shape.rank().get_length();
            const int64_t dst_rank = dst_shape.rank().get_length();
            if (src_rank == dst_rank) {
                return are_aligned_non_scatter_dims_unit(src_shape, dst_shape, 0, *axis);
            }
            const auto [axes_known, broadcast_axes] = broadcast->get_broadcast_axes();
            if (!axes_known) {
                return false;
            }
            size_t src_idx = 0;
            for (int64_t d = 0; d < dst_rank; ++d) {
                if (broadcast_axes.count(static_cast<size_t>(d)) != 0) {
                    continue;
                }
                if (src_idx >= src_shape.size()) {
                    return false;
                }
                const auto& src_dim = src_shape[src_idx++];
                if (d != *axis && !is_unit_dim(dst_shape[d]) && !is_unit_dim(src_dim)) {
                    return false;
                }
            }
            return src_idx == src_shape.size();
        },
        "explicit_broadcast_uniform_along_non_scatter_axes");

    auto scatter_m =
        wrap_type<ov::op::v12::ScatterElementsUpdate>({any_input(has_static_rank()), indices_m, any_input(), axis_m}, has_reduction() && uniform_indices);

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        const auto scatter = m.get_match_root();
        if (transformation_callback(scatter)) {
            return false;
        }
        scatter->get_rt_info()[SCATTER_UNIFORM_INDICES_KEY] = true;
        return false;
    };

    register_matcher(std::make_shared<Matcher>(scatter_m, "MarkUniformScatterIndicesExplicitBroadcast"), callback);
}

MarkUniformScatterIndicesTile::MarkUniformScatterIndicesTile() {
    using namespace ov::pass::pattern;

    auto src_m = any_input(has_static_rank());
    auto producer_m = wrap_type<ov::op::v0::Tile>({src_m, any_input()}, rank_more_than(0));
    auto indices_m = optional<ov::op::v0::Convert>({producer_m});
    auto axis_m = wrap_const();

    const auto uniform_indices = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto scatter = output.get_node_shared_ptr();
            const auto axis = get_normalized_scatter_axis(scatter);
            const auto tile = ov::as_type_ptr<ov::op::v0::Tile>(get_indices_producer(scatter));
            if (!axis || !tile) {
                return false;
            }
            const auto& src_shape = tile->get_input_partial_shape(0);
            const auto& dst_shape = tile->get_output_partial_shape(0);
            if (src_shape.rank().is_dynamic() || dst_shape.rank().is_dynamic()) {
                return false;
            }
            const int64_t src_rank = src_shape.rank().get_length();
            const int64_t dst_rank = dst_shape.rank().get_length();
            if (src_rank > dst_rank) {
                return false;
            }
            return are_aligned_non_scatter_dims_unit(src_shape, dst_shape, dst_rank - src_rank, *axis);
        },
        "tile_uniform_along_non_scatter_axes");

    auto scatter_m =
        wrap_type<ov::op::v12::ScatterElementsUpdate>({any_input(has_static_rank()), indices_m, any_input(), axis_m}, has_reduction() && uniform_indices);

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        const auto scatter = m.get_match_root();
        if (transformation_callback(scatter)) {
            return false;
        }
        scatter->get_rt_info()[SCATTER_UNIFORM_INDICES_KEY] = true;
        return false;
    };

    register_matcher(std::make_shared<Matcher>(scatter_m, "MarkUniformScatterIndicesTile"), callback);
}

MarkUniformScatterIndices::MarkUniformScatterIndices() {
    add_matcher<MarkUniformScatterIndicesAlignedBroadcast>();
    add_matcher<MarkUniformScatterIndicesExplicitBroadcast>();
    add_matcher<MarkUniformScatterIndicesTile>();
}

}  // namespace ov::intel_gpu

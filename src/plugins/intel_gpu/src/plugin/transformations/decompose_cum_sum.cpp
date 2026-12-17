// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decompose_cum_sum.hpp"

#include <algorithm>
#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"

namespace ov::intel_gpu {

namespace {

bool resolve_scan_axis(const ov::op::v0::CumSum* cum_sum, int64_t& resolved_axis) {
    const auto& input_pshape = cum_sum->get_input_partial_shape(0);
    if (input_pshape.rank().is_dynamic()) {
        return false;
    }
    const auto axis_const = ov::util::get_constant_from_source(cum_sum->input_value(1));
    if (!axis_const) {
        return false;
    }
    const auto axis_values = axis_const->cast_vector<int64_t>();
    if (axis_values.size() != 1) {
        return false;
    }
    const auto input_rank = input_pshape.rank().get_length();
    const int64_t raw_axis = axis_values[0];
    if (!ov::util::is_axis_valid(raw_axis, input_rank)) {
        return false;
    }
    resolved_axis = static_cast<int64_t>(ov::util::normalize_axis(raw_axis, input_rank));
    return true;
}

bool is_unit_axis_slice(const ov::Node* node, int64_t expected_axis) {
    const auto* slice = ov::as_type<const ov::op::v8::Slice>(node);
    if (!slice || slice->get_input_size() < 5) {
        return false;
    }
    const auto axes_const = ov::util::get_constant_from_source(slice->input_value(4));
    if (!axes_const) {
        return false;
    }
    const auto axes = axes_const->cast_vector<int64_t>();
    return axes.size() == 1 && axes[0] == expected_axis;
}

bool is_decomposed_block_offset(const ov::op::v0::CumSum* cum_sum, int64_t scan_axis) {
    if (!cum_sum->is_exclusive()) {
        return false;
    }
    const auto& input_pshape = cum_sum->get_input_partial_shape(0);
    if (input_pshape.rank().is_dynamic() || scan_axis + 1 >= input_pshape.rank().get_length()) {
        return false;
    }
    const auto* producer = cum_sum->get_input_node_ptr(0);
    const bool from_edge_slice =
        is_unit_axis_slice(producer, scan_axis + 1) ||
        (ov::is_type<ov::op::v1::Add>(producer) && is_unit_axis_slice(producer->get_input_node_ptr(0), scan_axis + 1) &&
         is_unit_axis_slice(producer->get_input_node_ptr(1), scan_axis + 1));
    if (!from_edge_slice) {
        return false;
    }
    const auto target_inputs = cum_sum->output(0).get_target_inputs();
    if (target_inputs.size() != 1) {
        return false;
    }
    const auto* consumer_node = target_inputs.begin()->get_node();
    if (!ov::is_type<ov::op::v1::Add>(consumer_node)) {
        return false;
    }
    const size_t sibling_port = target_inputs.begin()->get_index() == 0 ? 1 : 0;
    const auto* sibling_cum_sum =
        ov::as_type<const ov::op::v0::CumSum>(consumer_node->get_input_node_ptr(sibling_port));
    if (!sibling_cum_sum) {
        return false;
    }
    int64_t sibling_axis = 0;
    return resolve_scan_axis(sibling_cum_sum, sibling_axis) && sibling_axis == scan_axis + 1;
}

bool is_part_of_blocked_scan(const ov::op::v0::CumSum* cum_sum, int64_t scan_axis) {
    if (is_decomposed_block_offset(cum_sum, scan_axis)) {
        return true;
    }
    if (scan_axis < 1) {
        return false;
    }
    for (const auto& target_input : cum_sum->output(0).get_target_inputs()) {
        const auto* consumer_node = target_input.get_node();
        if (!ov::is_type<ov::op::v1::Add>(consumer_node)) {
            continue;
        }
        const size_t sibling_port = target_input.get_index() == 0 ? 1 : 0;
        const auto* sibling_cum_sum =
            ov::as_type<const ov::op::v0::CumSum>(consumer_node->get_input_node_ptr(sibling_port));
        int64_t sibling_axis = 0;
        if (sibling_cum_sum && resolve_scan_axis(sibling_cum_sum, sibling_axis) && sibling_axis == scan_axis - 1 &&
            is_decomposed_block_offset(sibling_cum_sum, sibling_axis)) {
            return true;
        }
    }
    return false;
}

}  // namespace

DecomposeCumSum::DecomposeCumSum(int64_t block_size) {
    OPENVINO_ASSERT(block_size > 1, "DecomposeCumSum block_size must be greater than 1");
    using namespace ov::pass::pattern;
    using ov::pass::pattern::op::Predicate;

    auto data_m = any_input(class_other_than<ov::op::v0::Constant>() && has_static_rank() && rank_more_than(0) &&
                            type_matches_any({ov::element::u8,
                                              ov::element::i16,
                                              ov::element::u16,
                                              ov::element::i32,
                                              ov::element::u32,
                                              ov::element::i64,
                                              ov::element::u64,
                                              ov::element::u4}) &&
                            Predicate(
                                [](const ov::Output<ov::Node>& output) {
                                    const auto& pshape = output.get_partial_shape();
                                    return pshape.rank().is_static() && pshape.rank().get_length() <= 6 &&
                                           std::none_of(pshape.begin(), pshape.end(), [](const ov::Dimension& dim) {
                                               return dim.is_static() && dim.get_length() == 0;
                                           });
                                },
                                "rank_at_most_6_and_non_empty"));
    auto axis_m = any_input();
    auto cum_sum_m = wrap_type<ov::op::v0::CumSum>(
        {data_m, axis_m},
        Predicate(
            [block_size](const ov::Output<ov::Node>& output) {
                const auto* cum_sum = ov::as_type<const ov::op::v0::CumSum>(output.get_node());
                if (!cum_sum) {
                    return false;
                }
                int64_t scan_axis = 0;
                if (!resolve_scan_axis(cum_sum, scan_axis)) {
                    return false;
                }
                const auto& axis_dim = cum_sum->get_input_partial_shape(0)[scan_axis];
                if (axis_dim.get_interval().has_upper_bound() && axis_dim.get_max_length() <= block_size) {
                    return false;
                }
                return !is_part_of_blocked_scan(cum_sum, scan_axis);
            },
            "axis_may_exceed_block_size"));

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& matcher) {
        const auto& pattern_map = matcher.get_pattern_value_map();
        const auto cum_sum = ov::as_type_ptr<ov::op::v0::CumSum>(pattern_map.at(cum_sum_m).get_node_shared_ptr());
        OPENVINO_ASSERT(cum_sum, "DecomposeCumSum: matched node is expected to be v0::CumSum");
        if (transformation_callback(cum_sum)) {
            return false;
        }

        const auto input = pattern_map.at(data_m);
        const auto& element_type = input.get_element_type();
        const auto& input_pshape = input.get_partial_shape();
        const auto input_rank = input_pshape.rank().get_length();

        int64_t scan_axis = 0;
        const bool axis_resolved = resolve_scan_axis(cum_sum.get(), scan_axis);
        OPENVINO_ASSERT(axis_resolved, "DecomposeCumSum: scan axis must be resolved by the matcher predicate");

        ov::pass::NodeRegistry registry;
        const auto zero_1d = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 0);
        const auto one_1d = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
        const auto block_1d = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, block_size);

        const bool has_outer = scan_axis > 0;
        const bool has_inner = scan_axis + 1 < input_rank;
        const bool needs_flatten = scan_axis > 1 || (input_rank - 1 - scan_axis) > 1;
        const bool may_be_shorter_than_block = input_pshape[scan_axis].get_min_length() < block_size;

        const auto orig_shape = registry.make<ov::op::v3::ShapeOf>(input, ov::element::i64);
        ov::Output<ov::Node> axis_len;
        if (input_rank == 1) {
            axis_len = orig_shape;
        } else {
            const auto axis_idx = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, scan_axis);
            const auto zero_scalar = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
            axis_len = registry.make<ov::op::v8::Gather>(orig_shape, axis_idx, zero_scalar);
        }

        ov::Output<ov::Node> outer_dim;
        if (has_outer) {
            const auto axis_end = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, scan_axis);
            const auto outer_slice = registry.make<ov::op::v8::Slice>(orig_shape, zero_1d, axis_end, one_1d);
            if (scan_axis == 1) {
                outer_dim = outer_slice;
            } else {
                outer_dim = registry.make<ov::op::v1::ReduceProd>(outer_slice, zero_1d, true);
            }
        }

        ov::Output<ov::Node> inner_dim;
        if (has_inner) {
            const auto inner_begin = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, scan_axis + 1);
            const auto rank_end = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, input_rank);
            const auto inner_slice = registry.make<ov::op::v8::Slice>(orig_shape, inner_begin, rank_end, one_1d);
            if (input_rank - 1 - scan_axis == 1) {
                inner_dim = inner_slice;
            } else {
                inner_dim = registry.make<ov::op::v1::ReduceProd>(inner_slice, zero_1d, true);
            }
        }

        auto make_shape = [&](const ov::OutputVector& middle_dims) -> ov::Output<ov::Node> {
            ov::OutputVector shape_parts;
            if (has_outer) {
                shape_parts.push_back(outer_dim);
            }
            shape_parts.insert(shape_parts.end(), middle_dims.begin(), middle_dims.end());
            if (has_inner) {
                shape_parts.push_back(inner_dim);
            }
            if (shape_parts.size() == 1) {
                return shape_parts[0];
            }
            return registry.make<ov::op::v0::Concat>(shape_parts, 0);
        };

        ov::Output<ov::Node> reshaped_input = input;
        if (needs_flatten) {
            reshaped_input = registry.make<ov::op::v1::Reshape>(input, make_shape({axis_len}), false);
        }

        const auto work_rank = static_cast<size_t>(1 + (has_outer ? 1 : 0) + (has_inner ? 1 : 0));
        const int64_t work_axis = has_outer ? 1 : 0;

        // Clamp the block length to axis_len when axis_len can be below block_size, avoiding padding short inputs.
        ov::Output<ov::Node> effective_block = block_1d;
        if (may_be_shorter_than_block) {
            const auto nonzero_axis_len = registry.make<ov::op::v1::Maximum>(axis_len, one_1d);
            effective_block = registry.make<ov::op::v1::Minimum>(nonzero_axis_len, block_1d);
        }

        const auto neg_len = registry.make<ov::op::v0::Negative>(axis_len);
        const auto pad_len = registry.make<ov::op::v1::FloorMod>(neg_len, effective_block);
        const auto padded_len = registry.make<ov::op::v1::Add>(axis_len, pad_len);
        const auto num_blocks = registry.make<ov::op::v1::Divide>(padded_len, effective_block, true);

        const auto pads_begin = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{work_rank}, 0);
        ov::Output<ov::Node> pads_end;
        if (work_rank == 1) {
            pads_end = pad_len;
        } else {
            ov::OutputVector pads_end_parts;
            if (has_outer) {
                pads_end_parts.push_back(zero_1d);
            }
            pads_end_parts.push_back(pad_len);
            if (has_inner) {
                pads_end_parts.push_back(zero_1d);
            }
            pads_end = registry.make<ov::op::v0::Concat>(pads_end_parts, 0);
        }
        const auto pad_value = registry.make<ov::op::v0::Constant>(element_type, ov::Shape{}, 0);
        const auto padded_input =
            registry.make<ov::op::v1::Pad>(reshaped_input, pads_begin, pads_end, pad_value, ov::op::PadMode::CONSTANT);

        const auto blocks =
            registry.make<ov::op::v1::Reshape>(padded_input, make_shape({num_blocks, effective_block}), false);

        const int64_t block_axis = work_axis;
        const int64_t in_block_axis = work_axis + 1;
        const bool is_exclusive = cum_sum->is_exclusive();
        const bool is_reverse = cum_sum->is_reverse();

        const auto in_block_axis_scalar =
            registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, in_block_axis);
        const auto in_block_axis_1d =
            registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, in_block_axis);
        const auto block_axis_scalar = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, block_axis);

        const auto in_block = registry.make<ov::op::v0::CumSum>(blocks, in_block_axis_scalar, is_exclusive, is_reverse);

        ov::Output<ov::Node> edge_start;
        ov::Output<ov::Node> edge_stop;
        if (is_reverse) {
            edge_start = zero_1d;
            edge_stop = one_1d;
        } else if (may_be_shorter_than_block) {
            edge_start = registry.make<ov::op::v1::Subtract>(effective_block, one_1d);
            edge_stop = effective_block;
        } else {
            edge_start = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, block_size - 1);
            edge_stop = block_1d;
        }
        ov::Output<ov::Node> block_total =
            registry.make<ov::op::v8::Slice>(in_block, edge_start, edge_stop, one_1d, in_block_axis_1d);
        if (is_exclusive) {
            const auto edge_val =
                registry.make<ov::op::v8::Slice>(blocks, edge_start, edge_stop, one_1d, in_block_axis_1d);
            block_total = registry.make<ov::op::v1::Add>(block_total, edge_val);
        }

        const auto block_offset = registry.make<ov::op::v0::CumSum>(block_total, block_axis_scalar, true, is_reverse);
        const auto block_sums = registry.make<ov::op::v1::Add>(in_block, block_offset);
        const auto unblocked = registry.make<ov::op::v1::Reshape>(block_sums, make_shape({padded_len}), false);

        const auto work_axis_1d = registry.make<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, work_axis);
        std::shared_ptr<ov::Node> output_node =
            registry.make<ov::op::v8::Slice>(unblocked, zero_1d, axis_len, one_1d, work_axis_1d);
        if (needs_flatten) {
            output_node = registry.make<ov::op::v1::Reshape>(output_node, orig_shape, false);
        }

        output_node->set_friendly_name(cum_sum->get_friendly_name());
        ov::copy_runtime_info(cum_sum, registry.get());
        ov::replace_node(cum_sum, output_node);
        return true;
    };

    auto matcher = std::make_shared<Matcher>(cum_sum_m, "DecomposeCumSum");
    register_matcher(matcher, callback);
}

}  // namespace ov::intel_gpu

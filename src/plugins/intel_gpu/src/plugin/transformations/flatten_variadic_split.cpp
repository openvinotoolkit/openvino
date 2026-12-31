// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "flatten_variadic_split.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

std::vector<int64_t> const_values(const ov::Output<ov::Node>& value) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr());
    OPENVINO_ASSERT(constant, "FlattenVariadicSplit: the split axis and lengths are expected to be Constants");
    return constant->cast_vector<int64_t>();
}

}  // namespace

FlattenVariadicSplit::FlattenVariadicSplit() {
    using namespace ov::pass::pattern;

    // A -1 length (the rest of the axis) is not carried over: the merged split could get two of them.
    const auto non_negative = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto lengths = const_values(out);
            return std::all_of(lengths.begin(), lengths.end(), [](int64_t l) {
                return l >= 0;
            });
        },
        "non_negative_lengths");

    auto parent_axis_m = wrap_type<ov::op::v0::Constant>();
    auto parent_lengths_m = wrap_type<ov::op::v0::Constant>(non_negative);
    // The merged split no longer produces the piece itself, so the nested split must be its only consumer.
    auto parent_m = wrap_type<ov::op::v1::VariadicSplit>({any_input(has_static_rank()), parent_axis_m, parent_lengths_m}, consumers_count(1));
    auto child_axis_m = wrap_type<ov::op::v0::Constant>();
    auto child_lengths_m = wrap_type<ov::op::v0::Constant>(non_negative);
    auto child_m = wrap_type<ov::op::v1::VariadicSplit>({parent_m, child_axis_m, child_lengths_m});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto parent_output = pm.at(parent_m);
        const auto parent = ov::as_type_ptr<ov::op::v1::VariadicSplit>(parent_output.get_node_shared_ptr());
        const auto child = ov::as_type_ptr<ov::op::v1::VariadicSplit>(pm.at(child_m).get_node_shared_ptr());
        OPENVINO_ASSERT(parent && child, "FlattenVariadicSplit: matched nodes are expected to be VariadicSplit");

        // VariadicSplit validates the axis against the (static) data rank.
        const auto rank = static_cast<int64_t>(parent_output.get_partial_shape().size());
        const auto normalized_axis = [rank](const ov::Output<ov::Node>& axis) {
            const auto value = const_values(axis).at(0);
            return value < 0 ? value + rank : value;
        };
        const auto axis = normalized_axis(pm.at(parent_axis_m));
        if (axis != normalized_axis(pm.at(child_axis_m))) {
            return false;
        }
        const auto parent_lengths = const_values(pm.at(parent_lengths_m));
        const auto child_lengths = const_values(pm.at(child_lengths_m));

        const size_t piece = parent_output.get_index();
        const size_t child_outputs = child->get_output_size();
        std::vector<int64_t> lengths;
        for (size_t i = 0; i < parent_lengths.size(); ++i) {
            if (i == piece) {
                lengths.insert(lengths.end(), child_lengths.begin(), child_lengths.end());
            } else {
                lengths.push_back(parent_lengths[i]);
            }
        }

        const auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
        const auto lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{lengths.size()}, lengths);
        const auto merged = std::make_shared<ov::op::v1::VariadicSplit>(parent->input_value(0), axis_const, lengths_const);
        merged->set_friendly_name(parent->get_friendly_name());
        ov::copy_runtime_info({parent, child}, merged);

        for (size_t i = 0; i < parent->get_output_size(); ++i) {
            if (i == piece) {
                continue;
            }
            const size_t merged_idx = i < piece ? i : i + child_outputs - 1;
            parent->output(i).replace(merged->output(merged_idx));
        }
        for (size_t j = 0; j < child_outputs; ++j) {
            child->output(j).replace(merged->output(piece + j));
        }
        // The merged split may itself be the piece of a further nested split.
        register_new_node(merged);
        return true;
    };

    auto m = std::make_shared<Matcher>(child_m, "FlattenVariadicSplit");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

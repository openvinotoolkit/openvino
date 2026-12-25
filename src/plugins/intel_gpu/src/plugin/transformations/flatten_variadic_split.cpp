// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "flatten_variadic_split.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

struct SplitDesc {
    int64_t axis;
    std::vector<int64_t> lengths;
};

/// Axis (normalized against the data rank) and lengths of a VariadicSplit with constant, non-negative lengths.
std::optional<SplitDesc> get_split_desc(const std::shared_ptr<ov::op::v1::VariadicSplit>& split) {
    const auto axis_const = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(1));
    const auto lengths_const = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(2));
    const auto& data_shape = split->get_input_partial_shape(0);
    if (!axis_const || !lengths_const || data_shape.rank().is_dynamic() || ov::shape_size(axis_const->get_shape()) != 1) {
        return std::nullopt;
    }
    const auto rank = static_cast<int64_t>(data_shape.size());
    auto axis = axis_const->cast_vector<int64_t>()[0];
    if (axis < 0) {
        axis += rank;
    }
    auto lengths = lengths_const->cast_vector<int64_t>();
    if (axis < 0 || axis >= rank || std::any_of(lengths.begin(), lengths.end(), [](int64_t l) {
            return l < 0;
        })) {
        return std::nullopt;
    }
    return SplitDesc{axis, std::move(lengths)};
}

}  // namespace

FlattenVariadicSplit::FlattenVariadicSplit() {
    using namespace ov::pass::pattern;

    auto parent_m = wrap_type<ov::op::v1::VariadicSplit>({any_input(), wrap_type<ov::op::v0::Constant>(), wrap_type<ov::op::v0::Constant>()});
    auto child_m = wrap_type<ov::op::v1::VariadicSplit>({parent_m, wrap_type<ov::op::v0::Constant>(), wrap_type<ov::op::v0::Constant>()});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto child = ov::as_type_ptr<ov::op::v1::VariadicSplit>(m.get_match_root());
        if (!child) {
            return false;
        }
        const auto parent_output = child->input_value(0);
        const auto parent = ov::as_type_ptr<ov::op::v1::VariadicSplit>(parent_output.get_node_shared_ptr());
        if (!parent) {
            return false;
        }
        // The piece must be consumed by the nested split only, otherwise the merge would leave it without a producer.
        if (parent_output.get_target_inputs().size() != 1) {
            return false;
        }

        const auto parent_desc = get_split_desc(parent);
        const auto child_desc = get_split_desc(child);
        if (!parent_desc || !child_desc || parent_desc->axis != child_desc->axis) {
            return false;
        }

        const size_t piece = parent_output.get_index();
        const size_t child_outputs = child->get_output_size();
        std::vector<int64_t> lengths;
        for (size_t i = 0; i < parent_desc->lengths.size(); ++i) {
            if (i == piece) {
                lengths.insert(lengths.end(), child_desc->lengths.begin(), child_desc->lengths.end());
            } else {
                lengths.push_back(parent_desc->lengths[i]);
            }
        }

        const auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {parent_desc->axis});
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

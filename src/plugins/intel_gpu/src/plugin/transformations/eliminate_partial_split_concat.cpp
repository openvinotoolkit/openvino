// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "eliminate_partial_split_concat.hpp"

#include <memory>
#include <optional>

#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

bool is_split(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type_any_of<ov::op::v1::Split, ov::op::v1::VariadicSplit>(node);
}

// Returns the normalized split axis, or nullopt if it is not a scalar constant or the data rank is dynamic.
// The Split/VariadicSplit shape inference has already rejected an out-of-range constant axis.
std::optional<int64_t> get_split_axis(const std::shared_ptr<ov::Node>& split) {
    const auto& rank = split->get_input_partial_shape(0).rank();
    if (rank.is_dynamic()) {
        return std::nullopt;
    }
    const auto axis_const = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(1));
    if (!axis_const || ov::shape_size(axis_const->get_shape()) != 1) {
        return std::nullopt;
    }
    const auto axis = axis_const->cast_vector<int64_t>()[0];
    return static_cast<int64_t>(ov::util::normalize_axis(axis, rank.get_length()));
}

}  // namespace

EliminatePartialSplitConcat::EliminatePartialSplitConcat() {
    using namespace ov::pass::pattern;

    auto concat_m = wrap_type<ov::op::v0::Concat>(has_static_rank());

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(m.get_match_root());
        OPENVINO_ASSERT(concat, "EliminatePartialSplitConcat: the matched root is not a v0::Concat");
        if (transformation_callback(concat)) {
            return false;
        }

        // Concat shape inference has already rejected an out-of-range axis.
        const auto rank_len = concat->get_output_partial_shape(0).rank().get_length();
        const auto concat_axis = static_cast<int64_t>(ov::util::normalize_axis(concat->get_axis(), rank_len));

        const auto inputs = concat->input_values();
        ov::OutputVector new_inputs;
        new_inputs.reserve(inputs.size());
        bool replaced = false;

        for (size_t i = 0; i < inputs.size();) {
            const auto node = inputs[i].get_node_shared_ptr();
            const size_t num_outputs = node->get_output_size();
            // A run must start at output 0 and consume every split output in order: only then is the
            // concatenation of the run identical to the split data input.
            bool run_found = false;
            if (is_split(node) && inputs[i].get_index() == 0 && i + num_outputs <= inputs.size()) {
                const auto split_axis = get_split_axis(node);
                run_found = split_axis && *split_axis == concat_axis;
                for (size_t j = 1; run_found && j < num_outputs; ++j) {
                    run_found = inputs[i + j].get_node() == node.get() && inputs[i + j].get_index() == j;
                }
            }

            if (run_found) {
                new_inputs.push_back(node->input_value(0));
                replaced = true;
                i += num_outputs;
            } else {
                new_inputs.push_back(inputs[i]);
                ++i;
            }
        }

        // A Concat made only of the split run is handled by ov::pass::EliminateSplitConcat.
        if (!replaced || new_inputs.size() < 2) {
            return false;
        }

        auto new_concat = register_new_node(concat->clone_with_new_inputs(new_inputs));
        new_concat->set_friendly_name(concat->get_friendly_name());
        ov::copy_runtime_info(concat, new_concat);
        ov::replace_node(concat, new_concat);
        return true;
    };

    auto m = std::make_shared<Matcher>(concat_m, "EliminatePartialSplitConcat");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

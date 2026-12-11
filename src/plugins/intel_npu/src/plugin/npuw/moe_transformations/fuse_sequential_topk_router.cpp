// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_sequential_topk_router.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "../logging.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/topk_base.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

#define MATCHER_SCOPE(region) const std::string matcher_name = std::string(typeid(*this).name()) + "_" + #region

namespace ov {
namespace npuw {
namespace pass {
namespace {

std::optional<int64_t> scalar_integer(const ov::Output<ov::Node>& value) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(value.get_node_shared_ptr());
    if (!constant || !constant->get_element_type().is_integral_number() || ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    return constant->cast_vector<int64_t>().front();
}

std::optional<int64_t> normalized_axis(int64_t axis, const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return std::nullopt;
    }
    const auto rank = shape.rank().get_length();
    if (axis < -rank || axis >= rank) {
        return std::nullopt;
    }
    return axis < 0 ? axis + rank : axis;
}

bool is_one(const ov::Output<ov::Node>& value) {
    return scalar_integer(value) == std::optional<int64_t>{1};
}

bool is_max_topk(const ov::Output<ov::Node>& value) {
    const auto topk = ov::as_type_ptr<ov::op::util::TopKBase>(value.get_node_shared_ptr());
    return topk && topk->get_mode() == ov::op::TopKMode::MAX;
}

bool has_no_reduction(const ov::Output<ov::Node>& value) {
    const auto v12 = ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(value.get_node_shared_ptr());
    return !v12 || v12->get_reduction() == ov::op::v12::ScatterElementsUpdate::Reduction::NONE;
}

// True if every element of `value` is -inf or the lowest finite value of its element type (ScatterElementsUpdate
// requires the updates to have the type of the masked logits). The value can be a constant seen through
// Broadcast/Slice/Reshape-like views and real-to-real Converts. Other Converts (e.g. to boolean) change the
// value, so they stop the search.
bool is_lowest_value(const ov::Output<ov::Node>& updates) {
    const auto data_type = updates.get_element_type();
    float lowest = -std::numeric_limits<float>::infinity();
    if (data_type == ov::element::f32) {
        lowest = std::numeric_limits<float>::lowest();
    } else if (data_type == ov::element::f16) {
        lowest = static_cast<float>(std::numeric_limits<ov::float16>::lowest());
    } else if (data_type == ov::element::bf16) {
        lowest = static_cast<float>(std::numeric_limits<ov::bfloat16>::lowest());
    }
    auto value = updates;
    for (size_t hop = 0; hop < 8; ++hop) {
        const auto node = value.get_node_shared_ptr();
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            if (!constant->get_element_type().is_real()) {
                return false;
            }
            const auto data = constant->cast_vector<float>();
            return !data.empty() && std::all_of(data.begin(), data.end(), [&](float x) {
                return (std::isinf(x) && x < 0.0f) || x == lowest;
            });
        }
        if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
            if (!convert->get_input_element_type(0).is_real() || !convert->get_destination_type().is_real()) {
                return false;
            }
        } else if (!ov::is_type<ov::op::v1::Broadcast>(node) && !ov::is_type<ov::op::v3::Broadcast>(node) &&
                   !ov::is_type<ov::op::v8::Slice>(node) && !ov::is_type<ov::op::v1::StridedSlice>(node) &&
                   !ov::is_type<ov::op::v1::Reshape>(node) && !ov::is_type<ov::op::v0::Unsqueeze>(node) &&
                   !ov::is_type<ov::op::v0::Squeeze>(node)) {
            return false;
        }
        value = node->input_value(0);
    }
    return false;
}

}  // namespace

FuseSequentialTopKRouter::FuseSequentialTopKRouter() {
    MATCHER_SCOPE(FuseSequentialTopKRouter);
    namespace opp = ov::pass::pattern;

    // wrap_type_strict_index binds a pattern node to one producer, so both steps must read the same logits and
    // the Concat and the mask must use the same first step.
    const auto logits_m = opp::wrap_type_strict_index<ov::op::v0::MatMul>();
    const auto first_m = opp::wrap_type_strict_index<ov::op::v1::TopK, ov::op::v3::TopK, ov::op::v11::TopK>(
        {logits_m, opp::any_input(is_one)},
        is_max_topk);
    const auto index_type = opp::type_matches_any({ov::element::i32, ov::element::i64});
    const auto mask_indices_m = opp::optional<ov::op::v0::Convert>({first_m->output(1)}, index_type);
    const auto scatter_m = opp::wrap_type<ov::op::v3::ScatterElementsUpdate, ov::op::v12::ScatterElementsUpdate>(
        {logits_m, mask_indices_m, opp::any_input(is_lowest_value), opp::wrap_type<ov::op::v0::Constant>()},
        has_no_reduction);
    const auto second_m = opp::wrap_type_strict_index<ov::op::v1::TopK, ov::op::v3::TopK, ov::op::v11::TopK>(
        {scatter_m, opp::any_input(is_one)},
        is_max_topk);
    const auto selection_m =
        opp::wrap_type<ov::op::v0::Concat>({opp::optional<ov::op::v0::Convert>({first_m->output(1)}, index_type),
                                            opp::optional<ov::op::v0::Convert>({second_m->output(1)}, index_type)});

    auto callback = [=](opp::Matcher& m) {
        const auto& nodes = m.get_pattern_map();
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(m.get_match_root());
        const auto first = ov::as_type_ptr<ov::op::util::TopKBase>(nodes.at(first_m));
        const auto second = ov::as_type_ptr<ov::op::util::TopKBase>(nodes.at(second_m));
        const auto scatter = nodes.at(scatter_m);
        if (!concat || !first || !second) {
            return false;
        }

        // The same axis everywhere, with at least two candidates for every shape the model accepts.
        const auto& logits_shape = first->get_input_partial_shape(0);
        const auto axis = normalized_axis(first->get_provided_axis(), logits_shape);
        const auto scatter_axis = scalar_integer(scatter->input_value(3));
        if (!axis || !scatter_axis || normalized_axis(*scatter_axis, logits_shape) != axis ||
            normalized_axis(second->get_provided_axis(), logits_shape) != axis ||
            normalized_axis(concat->get_axis(), logits_shape) != axis || logits_shape[*axis].get_min_length() < 2) {
            return false;
        }
        auto selection_shape = logits_shape;
        selection_shape[*axis] = 2;
        if (!selection_shape.compatible(concat->get_output_partial_shape(0))) {
            return false;
        }

        // stable=true: equal logits keep the lower index first, as the two argmax steps do in the reference.
        const auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
        const auto topk = std::make_shared<ov::op::v11::TopK>(first->input_value(0),
                                                              k,
                                                              *axis,
                                                              ov::op::TopKMode::MAX,
                                                              ov::op::TopKSortType::SORT_VALUES,
                                                              first->get_index_element_type(),
                                                              true);
        topk->set_friendly_name(first->get_friendly_name() + "/npuw_topk2");
        ov::NodeVector new_nodes{k, topk};

        // The selection: the new TopK indices, in the Concat's element type, under the Concat's name.
        ov::Output<ov::Node> selection = topk->output(1);
        if (selection.get_element_type() != concat->get_output_element_type(0)) {
            selection = std::make_shared<ov::op::v0::Convert>(selection, concat->get_output_element_type(0));
            new_nodes.push_back(selection.get_node_shared_ptr());
        }
        selection.get_node()->set_friendly_name(concat->get_friendly_name());
        concat->output(0).replace(selection);

        // Every other user of a step (the routing-weight math) reads its slot of the new TopK.
        const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {*axis});
        const auto step = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        new_nodes.insert(new_nodes.end(), {axes, step});
        const std::vector<std::shared_ptr<ov::op::util::TopKBase>> steps{first, second};
        for (size_t slot = 0; slot < steps.size(); ++slot) {
            const auto start = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {slot});
            const auto stop = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {slot + 1});
            new_nodes.insert(new_nodes.end(), {start, stop});
            for (size_t port = 0; port < 2; ++port) {
                auto old_output = steps[slot]->output(port);
                const auto users = old_output.get_target_inputs();
                if (std::all_of(users.begin(), users.end(), [&](const ov::Input<ov::Node>& user) {
                        return user.get_node() == concat.get();
                    })) {
                    continue;
                }
                const auto name = steps[slot]->get_friendly_name() + (port == 0 ? "/npuw_values" : "/npuw_indices");
                const auto slice = std::make_shared<ov::op::v8::Slice>(topk->output(port), start, stop, step, axes);
                slice->set_friendly_name(name);
                new_nodes.push_back(slice);
                ov::Output<ov::Node> value = slice;
                if (value.get_element_type() != old_output.get_element_type()) {
                    value = std::make_shared<ov::op::v0::Convert>(value, old_output.get_element_type());
                    value.get_node()->set_friendly_name(name + "_convert");
                    new_nodes.push_back(value.get_node_shared_ptr());
                }
                old_output.replace(value);
            }
        }
        ov::copy_runtime_info({concat, first, second}, new_nodes);
        LOG_DEBUG("Derived two-step router selection " << concat->get_friendly_name() << " from one TopK(k=2)");
        return true;
    };

    register_matcher(std::make_shared<opp::Matcher>(selection_m, matcher_name), callback);
}

}  // namespace pass
}  // namespace npuw
}  // namespace ov

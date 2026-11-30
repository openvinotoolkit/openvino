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

namespace ov {
namespace npuw {
namespace pass {
namespace {

// Follow integer Converts up to the source value (index outputs often go through i64 -> i32).
ov::Output<ov::Node> skip_integer_converts(ov::Output<ov::Node> value) {
    while (auto convert = ov::as_type_ptr<ov::op::v0::Convert>(value.get_node_shared_ptr())) {
        const auto type = convert->get_destination_type();
        if (type != ov::element::i32 && type != ov::element::i64) {
            break;
        }
        value = convert->input_value(0);
    }
    return value;
}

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

// The value of a TopK index output: the TopK must be k=1, mode MAX, and use a known axis.
struct ArgMax {
    std::shared_ptr<ov::op::util::TopKBase> topk;
    int64_t axis = 0;
};

std::optional<ArgMax> as_argmax(const ov::Output<ov::Node>& value) {
    const auto source = skip_integer_converts(value);
    const auto topk = ov::as_type_ptr<ov::op::util::TopKBase>(source.get_node_shared_ptr());
    if (!topk || source.get_index() != 1 || topk->get_mode() != ov::op::TopKMode::MAX ||
        scalar_integer(topk->input_value(1)) != std::optional<int64_t>{1}) {
        return std::nullopt;
    }
    const auto axis = normalized_axis(topk->get_provided_axis(), topk->get_input_partial_shape(0));
    if (!axis) {
        return std::nullopt;
    }
    return ArgMax{topk, *axis};
}

// True if every element of the masking value is -inf or the lowest finite value of `data_type` (the type of
// the masked logits). The value can be a constant, or a constant seen through Broadcast/Slice/Reshape-like views.
bool is_lowest_value(ov::Output<ov::Node> value, const ov::element::Type& data_type) {
    float lowest = -std::numeric_limits<float>::infinity();
    if (data_type == ov::element::f32) {
        lowest = std::numeric_limits<float>::lowest();
    } else if (data_type == ov::element::f16) {
        lowest = static_cast<float>(std::numeric_limits<ov::float16>::lowest());
    } else if (data_type == ov::element::bf16) {
        lowest = static_cast<float>(std::numeric_limits<ov::bfloat16>::lowest());
    }
    for (size_t hop = 0; hop < 8; ++hop) {
        const auto node = value.get_node_shared_ptr();
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            const auto type = constant->get_element_type();
            if (!type.is_real()) {
                return false;
            }
            const auto data = constant->cast_vector<float>();
            return !data.empty() && std::all_of(data.begin(), data.end(), [&](float x) {
                return (std::isinf(x) && x < 0.0f) || x == lowest;
            });
        }
        if (!ov::is_type<ov::op::v1::Broadcast>(node) && !ov::is_type<ov::op::v3::Broadcast>(node) &&
            !ov::is_type<ov::op::v8::Slice>(node) && !ov::is_type<ov::op::v1::StridedSlice>(node) &&
            !ov::is_type<ov::op::v1::Reshape>(node) && !ov::is_type<ov::op::v0::Unsqueeze>(node) &&
            !ov::is_type<ov::op::v0::Squeeze>(node) && !ov::is_type<ov::op::v0::Convert>(node)) {
            return false;
        }
        value = node->input_value(0);
    }
    return false;
}

// True if `masked` is ScatterElementsUpdate(first.data, first.indices, lowest, first.axis).
bool masks_first_choice(const ov::Output<ov::Node>& masked, const ArgMax& first) {
    const auto scatter = masked.get_node_shared_ptr();
    if (!ov::is_type<ov::op::v3::ScatterElementsUpdate>(scatter) &&
        !ov::is_type<ov::op::v12::ScatterElementsUpdate>(scatter)) {
        return false;
    }
    if (const auto v12 = ov::as_type_ptr<ov::op::v12::ScatterElementsUpdate>(scatter)) {
        if (v12->get_reduction() != ov::op::v12::ScatterElementsUpdate::Reduction::NONE) {
            return false;
        }
    }
    const auto axis = scalar_integer(scatter->input_value(3));
    return scatter->input_value(0) == first.topk->input_value(0) &&
           skip_integer_converts(scatter->input_value(1)) == first.topk->output(1) && axis &&
           normalized_axis(*axis, scatter->get_input_partial_shape(0)) == std::optional<int64_t>{first.axis} &&
           is_lowest_value(scatter->input_value(2), scatter->get_input_element_type(0));
}

bool fuse(const std::shared_ptr<ov::op::v0::Concat>& concat) {
    if (concat->get_input_size() != 2) {
        return false;
    }
    const auto first = as_argmax(concat->input_value(0));
    const auto second = as_argmax(concat->input_value(1));
    if (!first || !second || first->topk == second->topk || first->axis != second->axis) {
        return false;
    }
    const auto concat_axis = normalized_axis(concat->get_axis(), concat->get_input_partial_shape(0));
    if (concat_axis != std::optional<int64_t>{first->axis} ||
        !masks_first_choice(second->topk->input_value(0), *first)) {
        return false;
    }
    // The dimension where the selection happens must hold at least two candidates.
    const auto& logits_shape = first->topk->get_input_partial_shape(0);
    const auto& candidates = logits_shape[first->axis];
    if (candidates.is_static() && candidates.get_length() < 2) {
        return false;
    }
    auto selection_shape = logits_shape;
    selection_shape[first->axis] = 2;
    if (!selection_shape.compatible(concat->get_output_partial_shape(0))) {
        return false;
    }

    // stable=true: equal logits keep the lower index first, as the two argmax steps do. The routing weights
    // still use the original TopK outputs, so the selection must pair with them also when logits are equal.
    const auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
    const auto topk = std::make_shared<ov::op::v11::TopK>(first->topk->input_value(0),
                                                          k,
                                                          first->axis,
                                                          ov::op::TopKMode::MAX,
                                                          ov::op::TopKSortType::SORT_VALUES,
                                                          first->topk->get_index_element_type(),
                                                          true);
    topk->set_friendly_name(first->topk->get_friendly_name() + "/npuw_topk2");
    ov::NodeVector new_nodes{k, topk};
    ov::Output<ov::Node> indices = topk->output(1);
    if (indices.get_element_type() != concat->get_output_element_type(0)) {
        const auto convert = std::make_shared<ov::op::v0::Convert>(indices, concat->get_output_element_type(0));
        convert->set_friendly_name(concat->get_friendly_name() + "/npuw_convert");
        new_nodes.push_back(convert);
        indices = convert;
    }
    ov::copy_runtime_info({concat, first->topk, second->topk}, new_nodes);
    concat->output(0).replace(indices);
    LOG_DEBUG("Fused two-step router selection " << concat->get_friendly_name() << " into TopK(k=2)");
    return true;
}

}  // namespace

bool FuseSequentialTopKRouter::run_on_model(const std::shared_ptr<ov::Model>& model) {
    size_t fused = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node)) {
            fused += fuse(concat) ? 1 : 0;
        }
    }
    if (fused > 0) {
        LOG_INFO("Fused " << fused << " two-step MoE router selection(s) into TopK(k=2)");
    }
    return fused > 0;
}

}  // namespace pass
}  // namespace npuw
}  // namespace ov

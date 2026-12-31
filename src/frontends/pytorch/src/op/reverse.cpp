// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <functional>
#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/frontend/sequence_erase.hpp"
#include "openvino/frontend/sequence_insert.hpp"
#include "openvino/frontend/sequence_mark.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

OutputVector translate_reverse(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto input = context.get_input(0);
    const auto input_type = context.get_input_type(0);
    const auto scalar_list =
        input_type.is<type::List>() && input_type.as<type::List>().element_type.is<type::PyScalar>();
    if (const auto sequence = ov::as_type_ptr<SequenceMark>(input.get_node_shared_ptr())) {
        bool has_packed_input = false;
        std::function<bool(const Output<Node>&, bool)> can_enumerate = [&](const Output<Node>& value,
                                                                           bool allow_packed) {
            const auto node = value.get_node_shared_ptr();
            if (const auto mark = ov::as_type_ptr<SequenceMark>(node)) {
                for (const auto& item : mark->input_values()) {
                    if ((ov::is_type<SequenceInsert>(item.get_node()) || ov::is_type<SequenceErase>(item.get_node())) &&
                        !can_enumerate(item, allow_packed)) {
                        return false;
                    }
                }
                return true;
            }
            if (const auto insert = ov::as_type_ptr<SequenceInsert>(node)) {
                return can_enumerate(insert->get_input_sequence(), allow_packed && !insert->has_position());
            }
            if (const auto erase = ov::as_type_ptr<SequenceErase>(node)) {
                return can_enumerate(erase->get_input_sequence(), false);
            }
            // ShapeOf and other packed scalar lists occupy one slot during enumeration.
            if (allow_packed && value.get_partial_shape().rank() == 1 &&
                !ov::is_type<ov::op::util::FrameworkNode>(node)) {
                has_packed_input = true;
                return true;
            }
            return false;
        };
        PYTORCH_OP_CONVERSION_CHECK(can_enumerate(input, scalar_list), "Cannot reverse an unresolved list.");
        auto elements = sequence->get_sequence();
        for (const auto& element : elements) {
            PYTORCH_OP_CONVERSION_CHECK(
                !ov::is_type<SequenceInsert>(element.get_node()) && !ov::is_type<SequenceErase>(element.get_node()),
                "Cannot reverse a list with dynamic insertions or removals.");
        }
        if (!has_packed_input) {
            std::reverse(elements.begin(), elements.end());
            auto result = context.mark_node(make_list_construct(elements));
            context.mutate_input(0, result);
            return {result};
        }

        auto axis = context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{}, {0}));
        for (auto& element : elements) {
            if (element.get_partial_shape().rank() == 0) {
                element = context.mark_node(std::make_shared<ov::op::v0::Unsqueeze>(element, axis));
            }
        }
        input = context.mark_node(std::make_shared<ov::op::v0::Concat>(elements, 0));
    } else {
        PYTORCH_OP_CONVERSION_CHECK(
            !input_type.is<type::List>() || !input_type.as<type::List>().element_type.is<type::Tensor>(),
            "Cannot reverse a dynamically sized tensor list.");
        PYTORCH_OP_CONVERSION_CHECK(!ov::is_type<ov::op::util::FrameworkNode>(input.get_node()),
                                    "Cannot reverse an unresolved list.");
    }

    auto neg_one = context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto stop =
        context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::min()}));
    Output<Node> result = context.mark_node(std::make_shared<ov::op::v8::Slice>(input, neg_one, stop, neg_one));
    if (scalar_list) {
        result.get_rt_info()[conditional_list_reverse_key] = true;
    }
    context.mutate_input(0, result);
    return {result};
}

}  // namespace ov::frontend::pytorch::op

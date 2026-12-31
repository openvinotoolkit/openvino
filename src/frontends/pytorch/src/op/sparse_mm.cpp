// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/openvino.hpp"
#include "pt_framework_node.hpp"
#include "utils.hpp"

namespace ov {
namespace frontend {
namespace pytorch {
namespace op {

using namespace ov::op;

namespace {

bool is_true_attr(const NodeContext& context, const std::string& name) {
    const auto value = context.get_decoder()->get_attribute(name);
    return value.is<std::string>() && value.as<std::string>() == "true";
}

Output<Node> sparse_mm_skip_zeros(const NodeContext& context, const Output<Node>& lhs, const Output<Node>& rhs) {
    // Reduce over K one column/row at a time so the working buffers stay O(M*N),
    // while still skipping implicit zeros (0 * Inf must not become NaN).
    const auto lhs_rank = lhs.get_partial_shape().rank();
    const auto rhs_rank = rhs.get_partial_shape().rank();
    PYTORCH_OP_CONVERSION_CHECK(!lhs_rank.is_static() || lhs_rank.get_length() == 2,
                                "aten::_sparse_mm expects a 2D sparse operand.");
    PYTORCH_OP_CONVERSION_CHECK(!rhs_rank.is_static() || rhs_rank.get_length() == 2,
                                "aten::_sparse_mm expects a 2D dense operand.");

    auto axis_0 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto k_index = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto lhs_shape = context.mark_node(std::make_shared<v3::ShapeOf>(lhs, element::i32));
    auto rhs_shape = context.mark_node(std::make_shared<v3::ShapeOf>(rhs, element::i32));
    auto m = context.mark_node(std::make_shared<v8::Gather>(lhs_shape, axis_0, axis_0));
    auto k = context.mark_node(std::make_shared<v8::Gather>(lhs_shape, k_index, axis_0));
    auto n = context.mark_node(std::make_shared<v8::Gather>(rhs_shape, k_index, axis_0));

    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, lhs));
    auto m_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(m, axis_0));
    auto n_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(n, axis_0));
    auto out_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{m_1d, n_1d}, 0));
    auto acc_init = context.mark_node(std::make_shared<v1::Broadcast>(zero, out_shape));

    Output<Node> trip_count = k;
    if (trip_count.get_element_type() != element::i32) {
        trip_count = context.mark_node(std::make_shared<v0::Convert>(trip_count, element::i32));
    }
    auto exec_cond = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
    auto always_true = v0::Constant::create(element::boolean, Shape{}, {true});

    auto loop = std::make_shared<v5::Loop>(trip_count, exec_cond);
    auto iter = std::make_shared<v0::Parameter>(element::i32, PartialShape{});
    auto acc = std::make_shared<v0::Parameter>(lhs.get_element_type(), PartialShape{-1, -1});
    auto lhs_body = std::make_shared<v0::Parameter>(lhs.get_element_type(), lhs.get_partial_shape());
    auto rhs_body = std::make_shared<v0::Parameter>(rhs.get_element_type(), rhs.get_partial_shape());

    // Body constants must live in the Loop subgraph, not the outer model.
    auto body_axis_0 = v0::Constant::create(element::i32, Shape{}, {0});
    auto zero_1d = v0::Constant::create(element::i32, Shape{1}, {0});
    auto one_1d = v0::Constant::create(element::i32, Shape{1}, {1});
    auto max_int_1d = v0::Constant::create(element::i32, Shape{1}, {std::numeric_limits<int32_t>::max()});
    auto axes_01 = v0::Constant::create(element::i32, Shape{2}, {0, 1});
    auto steps_11 = v0::Constant::create(element::i32, Shape{2}, {1, 1});
    auto body_zero = std::make_shared<v1::ConvertLike>(v0::Constant::create(element::f32, Shape{}, {0}), lhs_body);

    auto iter_1d = std::make_shared<v0::Unsqueeze>(iter, body_axis_0);
    auto k1_1d = std::make_shared<v1::Add>(iter_1d, one_1d);
    auto lhs_start = std::make_shared<v0::Concat>(OutputVector{zero_1d, iter_1d}, 0);
    auto lhs_stop = std::make_shared<v0::Concat>(OutputVector{max_int_1d, k1_1d}, 0);
    auto rhs_start = std::make_shared<v0::Concat>(OutputVector{iter_1d, zero_1d}, 0);
    auto rhs_stop = std::make_shared<v0::Concat>(OutputVector{k1_1d, max_int_1d}, 0);
    auto lhs_k = std::make_shared<v8::Slice>(lhs_body, lhs_start, lhs_stop, steps_11, axes_01);
    auto rhs_k = std::make_shared<v8::Slice>(rhs_body, rhs_start, rhs_stop, steps_11, axes_01);
    auto lhs_is_zero = std::make_shared<v1::Equal>(lhs_k, body_zero);
    auto prod = std::make_shared<v1::Multiply>(lhs_k, rhs_k);
    auto masked_prod = std::make_shared<v1::Select>(lhs_is_zero, body_zero, prod);
    auto new_acc = std::make_shared<v1::Add>(acc, masked_prod);

    auto body =
        std::make_shared<Model>(OutputVector{always_true, new_acc}, ParameterVector{iter, acc, lhs_body, rhs_body});
    loop->set_function(body);
    loop->set_special_body_ports({0, 0});
    loop->set_merged_input(acc, acc_init, new_acc);
    loop->set_invariant_input(lhs_body, lhs);
    loop->set_invariant_input(rhs_body, rhs);

    auto result = loop->get_iter_value(new_acc, -1);
    context.mark_node(loop);
    return context.mark_node(result.get_node_shared_ptr());
}

}  // namespace

OutputVector translate_sparse_mm(const NodeContext& context) {
    // aten::_sparse_mm(Tensor sparse, Tensor dense) -> Tensor
    //
    // Dense-input export pattern torch.sparse.mm(lhs.to_sparse(), rhs): skip
    // implicit zeros in lhs with a K-loop so Inf RHS values match sparse mm
    // without materializing an [M,K,N] product. Direct dense _sparse_mm (no
    // to_sparse) keeps IEEE MatMul semantics, including 0 * Inf -> NaN.
    num_inputs_check(context, 2, 2);
    PYTORCH_OP_CONVERSION_CHECK(!context.input_is_none(0) && !context.input_is_none(1),
                                "aten::_sparse_mm inputs should not be None.");
    auto lhs = context.get_input(0);
    auto rhs = context.get_input(1);
    PYTORCH_OP_CONVERSION_CHECK(!ov::as_type_ptr<PtFrameworkNode>(lhs.get_node_shared_ptr()) &&
                                    !ov::as_type_ptr<PtFrameworkNode>(rhs.get_node_shared_ptr()),
                                "aten::_sparse_mm on unconverted sparse tensors is not supported.");

    if (is_true_attr(context, "__openvino_sparse_mm_lhs_from_to_sparse")) {
        return {sparse_mm_skip_zeros(context, lhs, rhs)};
    }
    return {context.mark_node(std::make_shared<v0::MatMul>(lhs, rhs))};
}

}  // namespace op
}  // namespace pytorch
}  // namespace frontend
}  // namespace ov

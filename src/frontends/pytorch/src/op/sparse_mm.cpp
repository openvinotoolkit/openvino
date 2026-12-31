// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/is_finite.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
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

    auto exec_cond = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
    auto always_true = v0::Constant::create(element::boolean, Shape{}, {true});

    auto loop = std::make_shared<v5::Loop>(k, exec_cond);
    auto iter = std::make_shared<v0::Parameter>(element::i32, PartialShape{});
    auto acc = std::make_shared<v0::Parameter>(lhs.get_element_type(), PartialShape{-1, -1});
    auto lhs_body = std::make_shared<v0::Parameter>(lhs.get_element_type(), lhs.get_partial_shape());
    auto rhs_body = std::make_shared<v0::Parameter>(rhs.get_element_type(), rhs.get_partial_shape());

    // Body constants must live in the Loop subgraph, not the outer model.
    auto body_axis_0 = v0::Constant::create(element::i32, Shape{}, {0});
    auto body_axis_1 = v0::Constant::create(element::i32, Shape{}, {1});
    auto body_zero = std::make_shared<v1::ConvertLike>(v0::Constant::create(element::f32, Shape{}, {0}), lhs_body);
    auto iter_1d = std::make_shared<v0::Unsqueeze>(iter, body_axis_0);
    auto lhs_k = std::make_shared<v8::Gather>(lhs_body, iter_1d, body_axis_1);
    auto rhs_k = std::make_shared<v8::Gather>(rhs_body, iter_1d, body_axis_0);
    auto lhs_is_zero = std::make_shared<v1::Equal>(lhs_k, body_zero);
    auto prod = std::make_shared<v1::Multiply>(lhs_k, rhs_k);
    auto masked_prod = std::make_shared<v1::Select>(lhs_is_zero, body_zero, prod);
    auto new_acc = std::make_shared<v1::Add>(acc, masked_prod);

    auto body =
        std::make_shared<Model>(OutputVector{always_true, new_acc}, ParameterVector{iter, acc, lhs_body, rhs_body});
    context.mark_nodes(body->get_ops());
    loop->set_function(body);
    loop->set_special_body_ports({0, 0});
    loop->set_merged_input(acc, acc_init, new_acc);
    loop->set_invariant_input(lhs_body, lhs);
    loop->set_invariant_input(rhs_body, rhs);

    auto result = loop->get_iter_value(new_acc, -1);
    context.mark_node(loop);
    return result;
}

Output<Node> sparse_mm(const NodeContext& context, const Output<Node>& lhs, const Output<Node>& rhs) {
    const auto lhs_rank = lhs.get_partial_shape().rank();
    const auto rhs_rank = rhs.get_partial_shape().rank();
    PYTORCH_OP_CONVERSION_CHECK(!lhs_rank.is_static() || lhs_rank.get_length() == 2,
                                "aten::_sparse_mm expects a 2D sparse operand.");
    PYTORCH_OP_CONVERSION_CHECK(!rhs_rank.is_static() || rhs_rank.get_length() == 2,
                                "aten::_sparse_mm expects a 2D dense operand.");

    // MatMul validates static dimensions and returns zeros for an empty reduction.
    if ((lhs_rank.is_static() && lhs.get_partial_shape()[1] == 0) ||
        (rhs_rank.is_static() && rhs.get_partial_shape()[0] == 0) || lhs.get_element_type().is_integral()) {
        return context.mark_node(std::make_shared<v0::MatMul>(lhs, rhs));
    }

    auto a = std::make_shared<v0::Parameter>(lhs.get_element_type(), lhs.get_partial_shape());
    auto b = std::make_shared<v0::Parameter>(rhs.get_element_type(), rhs.get_partial_shape());
    auto mm = std::make_shared<v0::MatMul>(a, b);

    // Route mismatched runtime dimensions to MatMul as well. Reading only K rows
    // in the Loop would otherwise silently ignore extra RHS rows.
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto lhs_shape = context.mark_node(std::make_shared<v3::ShapeOf>(lhs));
    auto rhs_shape = context.mark_node(std::make_shared<v3::ShapeOf>(rhs));
    auto k = context.mark_node(std::make_shared<v8::Gather>(lhs_shape, one, zero));
    auto rows = context.mark_node(std::make_shared<v8::Gather>(rhs_shape, zero, zero));
    auto mismatch = context.mark_node(std::make_shared<v1::NotEqual>(k, rows));
    auto empty = context.mark_node(std::make_shared<v1::Equal>(k, zero));
    auto bypass = context.mark_node(std::make_shared<v1::LogicalOr>(empty, mismatch));
    auto axes = context.mark_node(v0::Constant::create(element::i64, Shape{2}, {0, 1}));
    auto finite = context.mark_node(std::make_shared<v10::IsFinite>(rhs));
    auto all_finite = context.mark_node(std::make_shared<v1::ReduceLogicalAnd>(finite, axes));
    auto use_mm = context.mark_node(std::make_shared<v1::LogicalOr>(bypass, all_finite));

    auto fast = std::make_shared<Model>(OutputVector{mm}, ParameterVector{a, b});
    context.mark_nodes(fast->get_ops());
    auto x = std::make_shared<v0::Parameter>(lhs.get_element_type(), lhs.get_partial_shape());
    auto y = std::make_shared<v0::Parameter>(rhs.get_element_type(), rhs.get_partial_shape());
    auto masked = sparse_mm_skip_zeros(context, x, y);
    auto slow = std::make_shared<Model>(OutputVector{masked}, ParameterVector{x, y});
    context.mark_nodes({x, y, slow->get_results().front()});
    auto branch = std::make_shared<v8::If>(use_mm);
    branch->set_then_body(fast);
    branch->set_else_body(slow);
    branch->set_input(lhs, a, x);
    branch->set_input(rhs, b, y);
    auto output = branch->set_output(fast->get_results().front(), slow->get_results().front());
    context.mark_node(branch);
    return output;
}

}  // namespace

OutputVector translate_sparse_mm(const NodeContext& context) {
    // aten::_sparse_mm(Tensor sparse, Tensor dense) -> Tensor
    //
    // Dense-input export pattern torch.sparse.mm(lhs.to_sparse(), rhs): skip
    // implicit zeros with a K-loop only for non-finite RHS values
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
        return {sparse_mm(context, lhs, rhs)};
    }
    PYTORCH_OP_CONVERSION_CHECK(!is_true_attr(context, "__openvino_sparse_mm_has_sparse_layout"),
                                "aten::_sparse_mm requires dense inputs and output for MatMul.");
    return {context.mark_node(std::make_shared<v0::MatMul>(lhs, rhs))};
}

}  // namespace op
}  // namespace pytorch
}  // namespace frontend
}  // namespace ov

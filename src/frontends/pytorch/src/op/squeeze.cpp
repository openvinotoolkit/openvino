// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/squeeze.hpp"

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_squeeze(const NodeContext& context) {
    num_inputs_check(context, 1, 2);
    auto x = context.get_input(0);
    auto out_rank = context.get_decoder()->get_output_shape(0).rank();
    if (out_rank.is_dynamic()) {
        if (context.input_is_none(1)) {
            return {context.mark_node(std::make_shared<v0::Squeeze>(x))};
        }
        return {context.mark_node(std::make_shared<v0::Squeeze>(x, context.get_input(1)))};
    }

    auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto one_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto keep = context.mark_node(std::make_shared<v1::NotEqual>(shape, one_i64));

    if (!context.input_is_none(1)) {
        auto rank_vec = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));
        auto zero_i64_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto one_i64_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto rank_scalar = context.mark_node(std::make_shared<v0::Squeeze>(rank_vec));
        auto axes =
            context.mark_node(std::make_shared<v4::Range>(zero_i64_scalar, rank_scalar, one_i64_scalar, element::i64));

        auto dims = context.mark_node(std::make_shared<v0::Convert>(context.get_input(1), element::i64));
        auto neg_mask = context.mark_node(std::make_shared<v1::Less>(dims, zero_i64_scalar));
        auto dims_plus_rank = context.mark_node(std::make_shared<v1::Add>(dims, rank_vec));
        auto norm_dims = context.mark_node(std::make_shared<v1::Select>(neg_mask, dims_plus_rank, dims));

        auto axes_unsqueezed = context.mark_node(std::make_shared<v0::Unsqueeze>(axes, one_i64));
        auto dims_unsqueezed = context.mark_node(std::make_shared<v0::Unsqueeze>(norm_dims, zero_i64_scalar));
        auto eq_mask = context.mark_node(std::make_shared<v1::Equal>(axes_unsqueezed, dims_unsqueezed));
        auto in_dims = context.mark_node(std::make_shared<v1::ReduceLogicalOr>(eq_mask, one_i64));

        auto not_in_dims = context.mark_node(std::make_shared<v1::LogicalNot>(in_dims));
        keep = context.mark_node(std::make_shared<v1::LogicalOr>(keep, not_in_dims));
    }

    auto non_zero = context.mark_node(std::make_shared<v3::NonZero>(keep, element::i64));
    auto flat_shape = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto idx = context.mark_node(std::make_shared<v1::Reshape>(non_zero, flat_shape, false));

    auto gather_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto gathered = context.mark_node(std::make_shared<v8::Gather>(shape, idx, gather_axis));
    auto target_shape = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {out_rank.get_length()}));
    auto target = context.mark_node(std::make_shared<v1::Reshape>(gathered, target_shape, false));

    return {context.mark_node(std::make_shared<v1::Reshape>(x, target, false))};
}

}  // namespace ov::frontend::pytorch::op

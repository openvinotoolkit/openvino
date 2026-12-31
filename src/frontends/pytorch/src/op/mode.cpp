// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_mode(const NodeContext& context) {
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);

    int64_t dim = -1;
    if (!context.input_is_none(1)) {
        dim = context.const_input<int64_t>(1);
    }

    bool keepdim = false;
    if (!context.input_is_none(2)) {
        keepdim = context.const_input<bool>(2);
    }

    const auto rank = x.get_partial_shape().rank();
    if (dim < 0) {
        PYTORCH_OP_CONVERSION_CHECK(rank.is_static(), "Dynamic rank with negative dim is not supported for mode.");
        dim += rank.get_length();
    }

    auto dim_const = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
    auto dim_plus_one_const = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim + 1}));
    auto zero_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto minus_one_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {-1}));

    auto shape_x = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto n = context.mark_node(std::make_shared<v8::Gather>(shape_x, dim_const, zero_i64));

    auto x_unsq_next = context.mark_node(std::make_shared<v0::Unsqueeze>(x, dim_plus_one_const));
    auto x_unsq_dim = context.mark_node(std::make_shared<v0::Unsqueeze>(x, dim_const));
    auto eq = context.mark_node(std::make_shared<v1::Equal>(x_unsq_next, x_unsq_dim));
    auto eq_i64 = context.mark_node(std::make_shared<v0::Convert>(eq, element::i64));
    auto count = context.mark_node(std::make_shared<v1::ReduceSum>(eq_i64, dim_plus_one_const, false));

    auto maxc = context.mark_node(std::make_shared<v1::ReduceMax>(count, dim_const, true));
    auto is_cand = context.mark_node(std::make_shared<v1::Equal>(count, maxc));

    auto big = context.mark_node(std::make_shared<v1::ReduceMax>(x, dim_const, true));
    auto masked_x = context.mark_node(std::make_shared<v1::Select>(is_cand, x, big));
    auto value_k = context.mark_node(std::make_shared<v1::ReduceMin>(masked_x, dim_const, true));

    auto x_eq_value = context.mark_node(std::make_shared<v1::Equal>(x, value_k));
    auto match = context.mark_node(std::make_shared<v0::Convert>(x_eq_value, element::i32));
    auto n_minus_1 = context.mark_node(std::make_shared<v1::Subtract>(n, one_i64));
    auto rev = context.mark_node(std::make_shared<v4::Range>(n_minus_1, minus_one_i64, minus_one_i64, element::i64));
    auto match_rev = context.mark_node(std::make_shared<v8::Gather>(match, rev, dim_const));
    auto topk = context.mark_node(std::make_shared<v11::TopK>(match_rev,
                                                              one_i64,
                                                              dim,
                                                              v11::TopK::Mode::MAX,
                                                              v11::TopK::SortType::SORT_VALUES,
                                                              element::i64,
                                                              true));
    auto first_rev = topk->output(1);
    auto index_k = context.mark_node(std::make_shared<v1::Subtract>(n_minus_1, first_rev));

    if (keepdim) {
        return {value_k, index_k};
    }

    return {context.mark_node(std::make_shared<v0::Squeeze>(value_k, dim_const)),
            context.mark_node(std::make_shared<v0::Squeeze>(index_k, dim_const))};
}

}  // namespace ov::frontend::pytorch::op

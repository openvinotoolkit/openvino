// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {

OutputVector translate_median_common(const NodeContext& context, bool ignore_nan) {
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);

    bool no_dim = context.input_is_none(1);
    int64_t dim = 0;
    bool keepdim = false;

    if (no_dim) {
        auto flat_shape = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
        x = context.mark_node(std::make_shared<v1::Reshape>(x, flat_shape, false));
    } else {
        dim = context.const_input<int64_t>(1);
        if (!context.input_is_none(2)) {
            keepdim = context.const_input<bool>(2);
        }
    }

    auto dim_const = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
    auto gather_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto shape_x = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto n = context.mark_node(std::make_shared<v8::Gather>(shape_x, dim_const, gather_axis));

    const bool is_real = x.get_element_type().is_real();
    Output<Node> is_nan;
    Output<Node> x_for_sort = x;

    if (is_real) {
        is_nan = context.mark_node(std::make_shared<v10::IsNaN>(x));
        auto inf_f32 = v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::infinity()});
        auto inf_like = context.mark_node(std::make_shared<v1::ConvertLike>(inf_f32, x));
        x_for_sort = context.mark_node(std::make_shared<v1::Select>(is_nan, inf_like, x));
    }

    auto topk = context.mark_node(std::make_shared<v11::TopK>(x_for_sort,
                                                              n,
                                                              dim,
                                                              v11::TopK::Mode::MIN,
                                                              v11::TopK::SortType::SORT_VALUES,
                                                              element::i64,
                                                              true));
    Output<Node> sorted_vals = topk->output(0);
    Output<Node> sorted_idx = topk->output(1);

    Output<Node> value;
    Output<Node> index;

    if (ignore_nan && is_real) {
        auto not_nan = context.mark_node(std::make_shared<v1::LogicalNot>(is_nan));
        auto not_nan_i64 = context.mark_node(std::make_shared<v0::Convert>(not_nan, element::i64));
        auto m = context.mark_node(std::make_shared<v1::ReduceSum>(not_nan_i64, dim_const, true));

        auto one_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto two_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {2}));
        auto zero_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));

        auto m_minus_1 = context.mark_node(std::make_shared<v1::Subtract>(m, one_i64));
        auto k_raw = context.mark_node(std::make_shared<v1::Divide>(m_minus_1, two_i64));
        auto k = context.mark_node(std::make_shared<v1::Maximum>(k_raw, zero_i64));

        auto gathered_vals = context.mark_node(std::make_shared<v6::GatherElements>(sorted_vals, k, dim));
        auto gathered_idx = context.mark_node(std::make_shared<v6::GatherElements>(sorted_idx, k, dim));
        value = context.mark_node(std::make_shared<v0::Squeeze>(gathered_vals, dim_const));
        index = context.mark_node(std::make_shared<v0::Squeeze>(gathered_idx, dim_const));

        auto m_squeezed = context.mark_node(std::make_shared<v0::Squeeze>(m, dim_const));
        auto all_nan = context.mark_node(std::make_shared<v1::Equal>(m_squeezed, zero_i64));

        auto nan_f32 = v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::quiet_NaN()});
        auto nan_like = context.mark_node(std::make_shared<v1::ConvertLike>(nan_f32, x));
        auto zero_idx = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));

        value = context.mark_node(std::make_shared<v1::Select>(all_nan, nan_like, value));
        index = context.mark_node(std::make_shared<v1::Select>(all_nan, zero_idx, index));
    } else {
        auto one_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto two_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {2}));
        auto n_minus_1 = context.mark_node(std::make_shared<v1::Subtract>(n, one_i64));
        auto k = context.mark_node(std::make_shared<v1::Divide>(n_minus_1, two_i64));

        value = context.mark_node(std::make_shared<v8::Gather>(sorted_vals, k, dim_const));
        index = context.mark_node(std::make_shared<v8::Gather>(sorted_idx, k, dim_const));

        if (is_real) {
            auto has_nan = context.mark_node(std::make_shared<v1::ReduceLogicalOr>(is_nan, dim_const, false));
            auto nan_i32 = context.mark_node(std::make_shared<v0::Convert>(is_nan, element::i32));
            auto k_one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
            auto nan_topk = context.mark_node(std::make_shared<v11::TopK>(nan_i32,
                                                                          k_one,
                                                                          dim,
                                                                          v11::TopK::Mode::MAX,
                                                                          v11::TopK::SortType::SORT_VALUES,
                                                                          element::i64,
                                                                          true));
            auto first_nan = context.mark_node(std::make_shared<v0::Squeeze>(nan_topk->output(1), dim_const));

            auto nan_f32 = v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::quiet_NaN()});
            auto nan_like = context.mark_node(std::make_shared<v1::ConvertLike>(nan_f32, x));

            value = context.mark_node(std::make_shared<v1::Select>(has_nan, nan_like, value));
            index = context.mark_node(std::make_shared<v1::Select>(has_nan, first_nan, index));
        }
    }

    if (no_dim) {
        return {value};
    }

    if (keepdim) {
        value = context.mark_node(std::make_shared<v0::Unsqueeze>(value, dim_const));
        index = context.mark_node(std::make_shared<v0::Unsqueeze>(index, dim_const));
    }

    return {value, index};
}

}  // namespace

OutputVector translate_median(const NodeContext& context) {
    return translate_median_common(context, false);
}

OutputVector translate_nanmedian(const NodeContext& context) {
    return translate_median_common(context, true);
}

}  // namespace ov::frontend::pytorch::op

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/sdpa_util.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;

ov::pass::ScaledDotProductAttentionDecomposition::ScaledDotProductAttentionDecomposition() {
    MATCHER_SCOPE(ScaledDotProductAttentionDecomposition);
    auto pattern_node = ov::pass::pattern::wrap_type<v13::ScaledDotProductAttention>();

    matcher_pass_callback callback = [=, this](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto node =
            ov::as_type_ptr<v13::ScaledDotProductAttention>(pattern_to_output.at(pattern_node).get_node_shared_ptr());

        if (node == nullptr || transformation_callback(node)) {
            return false;
        }

        auto new_output_node = decompose(node);
        ov::replace_node(node, new_output_node);
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}

std::shared_ptr<ov::Node> ov::pass::ScaledDotProductAttentionDecomposition::decompose(
    std::shared_ptr<v13::ScaledDotProductAttention> node) {
    auto query = node->input_value(0);
    auto key = node->input_value(1);
    auto value = node->input_value(2);
    // An integer key or value is converted to the query's type, as the op specification defines.
    // ConvertLike keeps following the query when its type is only refined after this pass. A dynamic
    // key or value type may itself be refined to an integer one later, so it is converted too.
    const auto converted_like_query = [](const element::Type& type) {
        return type.is_dynamic() || ov::op::util::is_sdpa_integer_kv_type(type);
    };
    if (converted_like_query(key.get_element_type())) {
        key = register_new_node<v1::ConvertLike>(key, query);
    }
    if (converted_like_query(value.get_element_type())) {
        value = register_new_node<v1::ConvertLike>(value, query);
    }
    auto q_shape = register_new_node<v3::ShapeOf>(query, element::i32);
    auto k_shape = register_new_node<v3::ShapeOf>(key, element::i32);
    auto minus_one = register_new_node(v0::Constant::create(element::i32, Shape{}, {-1}));
    auto minus_two = register_new_node(v0::Constant::create(element::i32, Shape{}, {-2}));
    auto zero_i = register_new_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto one_i = register_new_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto one_f = register_new_node<v1::ConvertLike>(one_i, query);
    auto zero_f = register_new_node<v1::ConvertLike>(zero_i, query);

    auto build_extract_dim_subgraph = [this, &zero_i](const std::shared_ptr<v3::ShapeOf>& shape_of,
                                                      const int64_t idx) -> std::shared_ptr<ov::Node> {
        const auto dim_to_extract_const = v0::Constant::create(element::i32, Shape{}, {idx});
        const auto gather = std::make_shared<v8::Gather>(shape_of, dim_to_extract_const, zero_i);
        // When dim_to_extract is static but the whole shape is dynamic,
        // ConstantFolding can't fold ShapeOf->Gather subgraph in this case.
        // So it's better to explicitly extract the needed dimension.
        if (auto constant = ov::util::get_constant_from_source(gather)) {
            return register_new_node(constant);
        }
        register_new_node(dim_to_extract_const);
        return register_new_node(gather);
    };

    Output<Node> scale;
    Output<Node> sink;
    bool has_sink = false;
    if (node->get_input_size() < 5) {
        scale = build_extract_dim_subgraph(q_shape, -1);
        scale = register_new_node<v1::ConvertLike>(scale, query);
        auto sqrt_scale = register_new_node<v0::Sqrt>(scale);
        scale = register_new_node<v1::Divide>(one_f, sqrt_scale);
    } else {
        scale = node->input_value(4);
        if (node->get_input_size() == 6) {
            sink = node->input_value(5);
            has_sink = true;
        }
    }

    auto k_rank = register_new_node<v3::ShapeOf>(k_shape, element::i32)->output(0);
    auto k_last_dim = register_new_node<v1::Add>(k_rank, minus_one);
    auto k_next_dim = register_new_node<v1::Add>(k_rank, minus_two)->output(0);
    k_rank = register_new_node<v0::Squeeze>(k_rank, zero_i);
    auto minus_inf =
        register_new_node(v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}))
            ->output(0);
    auto keep_dim_last = register_new_node<v0::Squeeze>(k_next_dim, zero_i);
    auto k_dims_before_transpose = register_new_node<v4::Range>(zero_i, keep_dim_last, one_i, element::i32);

    auto transpose_dims =
        register_new_node<v0::Concat>(OutputVector{k_dims_before_transpose, k_last_dim, k_next_dim}, 0);
    auto k_transposed = register_new_node<v1::Transpose>(key, transpose_dims);

    // Apply scale after MatMul(Q, K^T) per SDPA specification:
    //   attn_weight = Q @ K^T * scale
    // Scale is scalar or single-element tensor, so Multiply broadcasts safely over [S_q, S_kv].
    auto atten = register_new_node<v0::MatMul>(query, k_transposed)->output(0);
    auto scaled_atten = register_new_node<v1::Multiply>(atten, scale)->output(0);

    // Folded when the type is known: ConvertLike has no evaluate().
    minus_inf = register_new_node(ov::op::util::make_try_fold<v1::ConvertLike>(minus_inf, scaled_atten));

    Output<Node> fully_masked_row;
    if (node->get_causal() || node->get_input_size() > 3) {
        Output<Node> mask;
        Output<Node> atten_mask;
        if (!node->get_causal()) {
            mask = node->input_value(3);

            // two types of masks are supported. A boolean mask where a value of True indicates that the element should
            // take part in attention. A float mask of the same type as query, key, value that is added to the attention
            // score.
            Output<Node> is_masked;
            if (mask.get_element_type() == element::boolean) {
                atten_mask = register_new_node<v1::Select>(mask, zero_f, minus_inf);
                is_masked = register_new_node<v1::LogicalNot>(mask);
            } else {
                atten_mask = mask;
                is_masked = register_new_node<v1::Equal>(mask, minus_inf);
            }
            // Softmax gives NaN for a query row masked at every key, while SDPA must give zeros. The row is found from
            // the mask, since a second consumer of the scores would prevent the MHA tokenization in Snippets.
            // A scalar mask means "no mask", and a finite sink already leaves zeros for the masked keys.
            if (!has_sink && mask.get_partial_shape().rank() != 0) {
                fully_masked_row = register_new_node<v1::ReduceLogicalAnd>(is_masked, minus_one, true);
            }
        } else {
            auto target_s_len = build_extract_dim_subgraph(q_shape, -2);
            auto source_s_len = build_extract_dim_subgraph(k_shape, -2);
            auto ssl = register_new_node<v0::Unsqueeze>(source_s_len, zero_i);
            auto tsl = register_new_node<v0::Unsqueeze>(target_s_len, zero_i);
            auto mask_shape = register_new_node<v0::Concat>(OutputVector{tsl, ssl}, 0);
            mask = register_new_node<v1::Broadcast>(minus_inf, mask_shape);
            auto horizontal_range = register_new_node<v4::Range>(zero_i, source_s_len, one_i, element::i32)->output(0);
            horizontal_range = register_new_node<v0::Unsqueeze>(horizontal_range, zero_i);
            auto stop = register_new_node<v1::Add>(target_s_len, one_i);
            auto vertical_range = register_new_node<v4::Range>(one_i, stop, one_i, element::i32)->output(0);
            vertical_range = register_new_node<v0::Unsqueeze>(vertical_range, one_i);
            auto triu = register_new_node<v1::GreaterEqual>(horizontal_range, vertical_range);
            atten_mask = register_new_node<v1::Select>(triu, mask, zero_f);
        }
        scaled_atten = register_new_node<v1::Add>(scaled_atten, atten_mask);
    }

    if (has_sink) {
        auto minus_two = register_new_node(v0::Constant::create(element::i32, Shape{1}, {-2}));
        auto minus_one = register_new_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
        auto zero_i = register_new_node(v0::Constant::create(element::i32, Shape{1}, {0}));
        auto one_i = register_new_node(v0::Constant::create(element::i32, Shape{1}, {1}));

        auto q_last_but_one_dim = register_new_node<v1::Subtract>(register_new_node<v0::ShapeOf>(q_shape),
                                                                  v0::Constant::create(element::i64, Shape{}, {1}));
        auto sink_target_shape_1 = register_new_node<v8::Slice>(q_shape, zero_i, q_last_but_one_dim, one_i);
        auto sink_target_shape = register_new_node<v0::Concat>(OutputVector{sink_target_shape_1, one_i}, 0);
        auto sink_broadcast = register_new_node<v1::Broadcast>(sink, sink_target_shape);

        auto scaled_attn_sink = register_new_node<v0::Concat>(OutputVector{scaled_atten, sink_broadcast}, -1);
        scaled_atten = register_new_node<v8::Softmax>(scaled_attn_sink, -1);

        auto prev_seq_len = register_new_node<v8::Gather>(k_shape, minus_two, zero_i);
        scaled_atten = register_new_node<v8::Slice>(scaled_atten, zero_i, prev_seq_len, one_i, minus_one);
    } else {
        scaled_atten = register_new_node<v8::Softmax>(scaled_atten, -1);
    }

    if (fully_masked_row.get_node()) {
        // Not zero_f: Snippets cannot compile a scalar shared by the Selects before and after Softmax.
        auto zero = register_new_node(ov::op::util::make_try_fold<v1::ConvertLike>(zero_i, scaled_atten));
        scaled_atten = register_new_node<v1::Select>(fully_masked_row, zero, scaled_atten);
    }

    auto result = register_new_node<v0::MatMul>(scaled_atten, value);
    result->set_friendly_name(node->get_friendly_name());
    copy_runtime_info(node, get_new_nodes());
    return result;
}

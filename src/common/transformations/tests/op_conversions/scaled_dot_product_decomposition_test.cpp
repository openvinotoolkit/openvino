// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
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
#include "openvino/pass/manager.hpp"
#include "openvino/pass/visualize_tree.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;
const std::shared_ptr<ov::Node> scaled_dot_product_attention_decomposition(std::shared_ptr<ov::Node> query,
                                                                           std::shared_ptr<ov::Node> key,
                                                                           std::shared_ptr<ov::Node> value,
                                                                           std::shared_ptr<ov::Node> attention_mask,
                                                                           std::shared_ptr<ov::Node> scale,
                                                                           bool casual,
                                                                           std::shared_ptr<ov::Node> sinks = nullptr);

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionStaticBasic) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);

    const PartialShape query_shape{1, 32, 32};
    const PartialShape key_shape{1, 32, 32};
    const PartialShape value_shape{1, 32, 32};
    const PartialShape attention_mask_shape{1, 32, 32};
    const PartialShape scale_shape{1};

    const auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    const auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    const auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);
    const auto scale = std::make_shared<v0::Parameter>(element::f32, scale_shape);
    const auto casual = false;
    {
        const auto scaled_dot_product_attention =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);

        model = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                            ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        const auto scaled_dot_product_attention =
            scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                                ParameterVector{query, key, value, attention_mask, scale});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionStaticBroadcastKey) {
    const PartialShape query_shape{2, 1, 3, 1};
    const PartialShape key_shape{1, 7, 4, 1};
    const PartialShape value_shape{2, 7, 4, 1};
    const PartialShape attention_mask_shape{1, 1, 3, 4};
    const PartialShape scale_shape{1};

    const auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    const auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    const auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);
    const auto scale = std::make_shared<v0::Parameter>(element::f32, scale_shape);
    const auto casual = false;
    {
        const auto scaled_dot_product_attention =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);

        model = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                            ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        const auto scaled_dot_product_attention =
            scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                                ParameterVector{query, key, value, attention_mask, scale});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionStaticBroadcastQuery) {
    const PartialShape query_shape{1, 7, 3, 4};
    const PartialShape key_shape{2, 1, 1, 4};
    const PartialShape value_shape{1, 1, 1, 6};
    const PartialShape attention_mask_shape{1, 1, 3, 1};
    const PartialShape scale_shape{};

    const auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    const auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    const auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);
    const auto scale = std::make_shared<v0::Parameter>(element::f32, scale_shape);
    const auto casual = false;
    {
        const auto scaled_dot_product_attention =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);

        model = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                            ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        const auto scaled_dot_product_attention =
            scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                                ParameterVector{query, key, value, attention_mask, scale});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionCasualPartiallyDynamic) {
    const PartialShape query_shape{-1, -1, 24, 64};
    const PartialShape key_shape{-1, -1, 24, 64};
    const PartialShape value_shape{-1, -1, -1, 64};
    const PartialShape attention_mask_shape{-1, -1, -1, -1};
    const auto casual = true;

    const auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    const auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    const auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);
    {
        const auto scaled_dot_product_attention =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, casual);

        model = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                            ParameterVector{query, key, value, attention_mask});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        const auto scaled_dot_product_attention =
            scaled_dot_product_attention_decomposition(query, key, value, attention_mask, nullptr, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                                ParameterVector{query, key, value, attention_mask});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionDynamic) {
    const PartialShape query_shape{-1, -1, -1};
    const PartialShape key_shape{-1, -1, -1};
    const PartialShape value_shape{-1, -1, -1};
    const PartialShape attention_mask_shape{-1, -1, -1};
    const PartialShape scale_shape{};

    const auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    const auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    const auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);
    const auto scale = std::make_shared<v0::Parameter>(element::f32, scale_shape);
    const auto casual = false;
    {
        const auto scaled_dot_product_attention =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);

        model = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                            ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        const auto scaled_dot_product_attention =
            scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_dot_product_attention},
                                                ParameterVector{query, key, value, attention_mask, scale});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_ScalarScale_MultiplyAfterMatMul) {
    const PartialShape query_shape{1, 32, 64};
    const PartialShape key_shape{1, 32, 64};
    const PartialShape value_shape{1, 32, 64};
    const PartialShape attention_mask_shape{1, 32, 32};

    // Constant scalar scale
    auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});

    auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);

    const bool casual = false;

    {
        auto sdp = std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);
        model = std::make_shared<ov::Model>(OutputVector{sdp}, ParameterVector{query, key, value, attention_mask});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        auto ref = scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref = std::make_shared<ov::Model>(OutputVector{ref}, ParameterVector{query, key, value, attention_mask});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_DynamicScale) {
    const PartialShape query_shape{-1, -1, 64};
    const PartialShape key_shape{-1, -1, 64};
    const PartialShape value_shape{-1, -1, 64};
    const PartialShape attention_mask_shape{-1, -1, -1};
    const PartialShape scale_shape{1};

    auto scale = std::make_shared<v0::Parameter>(element::f32, scale_shape);
    auto query = std::make_shared<v0::Parameter>(element::f32, query_shape);
    auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);

    const bool casual = false;

    {
        auto sdp = std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, casual);
        model =
            std::make_shared<ov::Model>(OutputVector{sdp}, ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        auto ref = scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual);
        model_ref =
            std::make_shared<ov::Model>(OutputVector{ref}, ParameterVector{query, key, value, attention_mask, scale});
    }
}

const std::shared_ptr<ov::Node> scaled_dot_product_attention_decomposition(std::shared_ptr<ov::Node> query,
                                                                           std::shared_ptr<ov::Node> key,
                                                                           std::shared_ptr<ov::Node> value,
                                                                           std::shared_ptr<ov::Node> attention_mask,
                                                                           std::shared_ptr<ov::Node> scale,
                                                                           bool casual,
                                                                           std::shared_ptr<ov::Node> sinks) {
    const auto q_shape = std::make_shared<v3::ShapeOf>(query, element::i32);
    const auto k_shape = std::make_shared<v3::ShapeOf>(key, element::i32);
    const auto minus_one = v0::Constant::create(element::i32, Shape{}, {-1});
    const auto minus_two = v0::Constant::create(element::i32, Shape{}, {-2});
    const auto zero_i = v0::Constant::create(element::i32, Shape{}, {0});
    const auto one_i = v0::Constant::create(element::i32, Shape{}, {1});
    const auto one_f = std::make_shared<v1::ConvertLike>(one_i, query);
    const auto zero_f = std::make_shared<v1::ConvertLike>(zero_i, query);

    auto extract_dim = [&zero_i](const std::shared_ptr<v3::ShapeOf>& shape_of,
                                 const int64_t idx) -> std::shared_ptr<ov::Node> {
        const auto& shape = shape_of->get_input_partial_shape(0);
        const auto& dim = shape[idx];
        if (dim.is_static()) {
            return v0::Constant::create(element::i32, Shape{}, {dim.get_length()});
        }
        const auto dim_to_extract_const = v0::Constant::create(element::i32, Shape{}, {idx});
        return std::make_shared<v8::Gather>(shape_of, dim_to_extract_const, zero_i);
    };

    if (scale == nullptr) {
        scale = extract_dim(q_shape, -1);
        scale = std::make_shared<v1::ConvertLike>(scale, query);
        auto sqrt_scale = std::make_shared<v0::Sqrt>(scale);
        scale = std::make_shared<v1::Divide>(one_f, sqrt_scale);
    }
    auto k_rank = std::make_shared<v3::ShapeOf>(k_shape, element::i32)->output(0);
    const auto k_last_dim = std::make_shared<v1::Add>(k_rank, minus_one);
    const auto k_next_dim = std::make_shared<v1::Add>(k_rank, minus_two)->output(0);
    k_rank = std::make_shared<v0::Squeeze>(k_rank, zero_i);
    auto minus_inf = v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()})->output(0);
    const auto keep_dim_last = std::make_shared<v0::Squeeze>(k_next_dim, zero_i);
    const auto k_dims_before_transpose = std::make_shared<v4::Range>(zero_i, keep_dim_last, one_i, element::i32);

    const auto transpose_dims =
        std::make_shared<v0::Concat>(OutputVector{k_dims_before_transpose, k_last_dim, k_next_dim}, 0);
    const auto k_transposed = std::make_shared<v1::Transpose>(key, transpose_dims);

    const auto atten = std::make_shared<v0::MatMul>(query, k_transposed)->output(0);
    Output<Node> scaled_atten = std::make_shared<v1::Multiply>(atten, scale);
    minus_inf = ov::op::util::make_try_fold<v1::ConvertLike>(minus_inf, scaled_atten);

    Output<Node> mask;
    Output<Node> atten_mask;
    Output<Node> fully_masked_row;
    if (!casual) {
        mask = attention_mask;
        Output<Node> is_masked;
        if (mask.get_element_type() == element::boolean) {
            atten_mask = std::make_shared<v1::Select>(mask, zero_f, minus_inf);
            is_masked = std::make_shared<v1::LogicalNot>(mask);
        } else {
            atten_mask = mask;
            is_masked = std::make_shared<v1::Equal>(mask, minus_inf);
        }
        if (!sinks && mask.get_partial_shape().rank() != 0) {
            fully_masked_row = std::make_shared<v1::ReduceLogicalAnd>(is_masked, minus_one, true);
        }
    } else {
        const auto target_s_len = extract_dim(q_shape, -2);
        const auto source_s_len = extract_dim(k_shape, -2);
        const auto ssl = std::make_shared<v0::Unsqueeze>(source_s_len, zero_i);
        const auto tsl = std::make_shared<v0::Unsqueeze>(target_s_len, zero_i);
        const auto mask_shape = std::make_shared<v0::Concat>(OutputVector{tsl, ssl}, 0);
        mask = std::make_shared<v1::Broadcast>(minus_inf, mask_shape);
        auto horizontal_range = std::make_shared<v4::Range>(zero_i, source_s_len, one_i, element::i32)->output(0);
        horizontal_range = std::make_shared<v0::Unsqueeze>(horizontal_range, zero_i);
        const auto stop = std::make_shared<v1::Add>(target_s_len, one_i);
        auto vertical_range = std::make_shared<v4::Range>(one_i, stop, one_i, element::i32)->output(0);
        vertical_range = std::make_shared<v0::Unsqueeze>(vertical_range, one_i);
        const auto triu = std::make_shared<v1::GreaterEqual>(horizontal_range, vertical_range);
        atten_mask = std::make_shared<v1::Select>(triu, mask, zero_f);
    }
    scaled_atten = std::make_shared<v1::Add>(scaled_atten, atten_mask);

    if (sinks) {
        auto minus_two = v0::Constant::create(element::i32, Shape{1}, {-2});
        auto minus_one = v0::Constant::create(element::i32, Shape{1}, {-1});
        auto zero_i = v0::Constant::create(element::i32, Shape{1}, {0});
        auto one_i = v0::Constant::create(element::i32, Shape{1}, {1});

        auto q_last_but_one_dim = std::make_shared<v1::Subtract>(std::make_shared<v0::ShapeOf>(q_shape),
                                                                 v0::Constant::create(ov::element::i64, Shape{}, {1}));
        auto sinks_target_shape_1 = std::make_shared<v8::Slice>(q_shape, zero_i, q_last_but_one_dim, one_i);
        auto sinks_target_shape = std::make_shared<v0::Concat>(OutputVector{sinks_target_shape_1, one_i}, 0);
        auto sinks_broadcast = std::make_shared<v1::Broadcast>(sinks, sinks_target_shape);

        auto scaled_attn_sink = std::make_shared<v0::Concat>(OutputVector{scaled_atten, sinks_broadcast}, -1);
        scaled_atten = std::make_shared<v8::Softmax>(scaled_attn_sink, -1);

        auto prev_seq_len = std::make_shared<v8::Gather>(k_shape, minus_two, zero_i);
        scaled_atten = std::make_shared<v8::Slice>(scaled_atten, zero_i, prev_seq_len, one_i, minus_one);
    } else {
        scaled_atten = std::make_shared<v8::Softmax>(scaled_atten, -1);
    }

    if (fully_masked_row.get_node()) {
        const auto zero = ov::op::util::make_try_fold<v1::ConvertLike>(zero_i, scaled_atten);
        scaled_atten = std::make_shared<v1::Select>(fully_masked_row, zero, scaled_atten);
    }

    const std::shared_ptr<ov::Node> result = std::make_shared<v0::MatMul>(scaled_atten, value);
    return result;
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_PreScaledQuery) {
    // Scale is always applied after MatMul(Q, K^T) per SDPA specification,
    // regardless of whether Q is pre-scaled.
    // This produces: (Q_prescaled @ K^T) * scale.
    const PartialShape raw_query_shape{1, 6, 101, 64};
    const PartialShape key_shape{1, 6, 101, 64};
    const PartialShape value_shape{1, 6, 101, 64};
    const PartialShape attention_mask_shape{1, 6, 101, 101};

    auto raw_query = std::make_shared<v0::Parameter>(element::f32, raw_query_shape);
    auto key = std::make_shared<v0::Parameter>(element::f32, key_shape);
    auto value = std::make_shared<v0::Parameter>(element::f32, value_shape);
    auto attention_mask = std::make_shared<v0::Parameter>(element::f32, attention_mask_shape);

    // Q is pre-scaled by a scalar constant (as SDPAFusion leaves it)
    auto q_scale_const = v0::Constant::create(element::f32, Shape{}, {0.353553f});
    auto query_prescaled = std::make_shared<v1::Multiply>(raw_query, q_scale_const);

    // SDPA scale = the K-side scale that was absorbed by SDPAFusion
    auto sdpa_scale = v0::Constant::create(element::f32, Shape{}, {0.353553f});

    const bool casual = false;

    {
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(query_prescaled,
                                                                     key,
                                                                     value,
                                                                     attention_mask,
                                                                     sdpa_scale,
                                                                     casual);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{raw_query, key, value, attention_mask});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        // Expected: scale applied after MatMul(Q, K^T) per SDPA spec
        auto ref =
            scaled_dot_product_attention_decomposition(query_prescaled, key, value, attention_mask, sdpa_scale, casual);
        model_ref =
            std::make_shared<ov::Model>(OutputVector{ref}, ParameterVector{raw_query, key, value, attention_mask});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_BooleanMask) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);

    const auto query = std::make_shared<v0::Parameter>(element::f32, PartialShape{-1, 2, -1, 8});
    const auto key = std::make_shared<v0::Parameter>(element::f32, PartialShape{-1, 2, -1, 8});
    const auto value = std::make_shared<v0::Parameter>(element::f32, PartialShape{-1, 2, -1, 8});
    const auto attention_mask = std::make_shared<v0::Parameter>(element::boolean, PartialShape{-1, 1, -1, -1});
    const ParameterVector parameters{query, key, value, attention_mask};
    {
        const auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, parameters);
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }
    {
        const auto ref = scaled_dot_product_attention_decomposition(query, key, value, attention_mask, nullptr, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{ref}, parameters);
    }
}

// One query over two keys with equal scores and the values 2 and 4.
float attend(const std::vector<float>& mask, const std::vector<float>& sink = {}) {
    const auto constant = [](const Shape& shape, const std::vector<float>& data) {
        return v0::Constant::create(element::f32, shape, data);
    };
    OutputVector inputs{constant({1, 1, 1}, {1}),
                        constant({1, 2, 1}, {1, 1}),
                        constant({1, 2, 1}, {2, 4}),
                        constant({1, 1, 2}, mask),
                        constant({}, {1})};
    if (!sink.empty()) {
        inputs.push_back(constant({1, 1, 1}, sink));
    }
    const auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(inputs, false);
    const auto model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{});
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.run_passes(model);
    TensorVector outputs(1);
    OPENVINO_ASSERT(model->evaluate(outputs, {}));
    return outputs[0].data<float>()[0];
}

TEST(TransformationTests, ScaledDotProductAttentionDecomposition_FullyMaskedRow) {
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_FLOAT_EQ(attend({-inf, 0}), 4.0f);
    EXPECT_EQ(attend({-inf, -inf}), 0.0f);
    // A finite sink takes all the attention. A non-finite one gives a genuine NaN, which must be kept.
    EXPECT_EQ(attend({-inf, -inf}, {0.5f}), 0.0f);
    EXPECT_TRUE(std::isnan(attend({-inf, -inf}, {std::numeric_limits<float>::quiet_NaN()})));
    EXPECT_TRUE(std::isnan(attend({-inf, -inf}, {inf})));
}

// A scalar zero mask means "no mask". It has no key axis to reduce over.
TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_ScalarMask) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);

    const auto query = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 2, 4, 8});
    const auto key = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 2, 4, 8});
    const auto value = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 2, 4, 8});
    const auto attention_mask = v0::Constant::create(element::f32, Shape{}, {0.0f});
    const auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
    const ParameterVector parameters{query, key, value};
    {
        const auto sdpa =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, parameters);
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }
    {
        const auto ref = scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{ref}, parameters);
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecomposition_Sinks) {
    const PartialShape query_shape{-1, 64, -1, 64};
    const PartialShape key_shape{-1, 64, -1, 64};
    const PartialShape value_shape{-1, 64, -1, 64};
    const PartialShape attention_mask_shape{-1, 1, -1, -1};
    const PartialShape scale_shape{1};
    const PartialShape sinks_shape{1, 64, 1, 1};

    auto scale = std::make_shared<v0::Parameter>(element::f16, scale_shape);
    auto query = std::make_shared<v0::Parameter>(element::f16, query_shape);
    auto key = std::make_shared<v0::Parameter>(element::f16, key_shape);
    auto value = std::make_shared<v0::Parameter>(element::f16, value_shape);
    auto attention_mask = std::make_shared<v0::Parameter>(element::f16, attention_mask_shape);
    auto sinks = std::make_shared<v0::Parameter>(element::f16, sinks_shape);

    const bool casual = false;

    {
        auto sdpa =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, sinks, casual);
        model = std::make_shared<ov::Model>(OutputVector{sdpa},
                                            ParameterVector{query, key, value, attention_mask, scale, sinks});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }

    {
        auto ref = scaled_dot_product_attention_decomposition(query, key, value, attention_mask, scale, casual, sinks);
        model_ref = std::make_shared<ov::Model>(OutputVector{ref},
                                                ParameterVector{query, key, value, attention_mask, scale, sinks});
    }
}

TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionIntegerKeyValue) {
    const auto query = std::make_shared<v0::Parameter>(element::f16, PartialShape{1, 32, 32});
    const auto key = std::make_shared<v0::Parameter>(element::i8, PartialShape{1, 32, 32});
    const auto value = std::make_shared<v0::Parameter>(element::u4, PartialShape{1, 32, 32});
    const auto attention_mask = std::make_shared<v0::Parameter>(element::f16, PartialShape{1, 32, 32});
    const auto scale = std::make_shared<v0::Parameter>(element::f16, PartialShape{1});
    {
        const auto sdpa =
            std::make_shared<v13::ScaledDotProductAttention>(query, key, value, attention_mask, scale, false);
        model =
            std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{query, key, value, attention_mask, scale});
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    }
    {
        const auto ref = scaled_dot_product_attention_decomposition(query,
                                                                    std::make_shared<v1::ConvertLike>(key, query),
                                                                    std::make_shared<v1::ConvertLike>(value, query),
                                                                    attention_mask,
                                                                    scale,
                                                                    false);
        model_ref =
            std::make_shared<ov::Model>(OutputVector{ref}, ParameterVector{query, key, value, attention_mask, scale});
    }
}

// Not in an anonymous namespace: GCC rejects the hidden visibility that the RTTI macro gives to an internal type.
namespace sdpa_decomposition_test {
// Sets the parameter types of the model after the decomposition, as when a model is decomposed before they are
// known. Validation fails if a MatMul of the decomposition then gets operands of different types.
class RefineParameterTypes : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("RefineParameterTypes");
    explicit RefineParameterTypes(std::vector<element::Type> types) : m_types(std::move(types)) {}

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override {
        const auto& parameters = model->get_parameters();
        for (size_t i = 0; i < m_types.size(); ++i) {
            parameters[i]->set_element_type(m_types[i]);
        }
        model->validate_nodes_and_infer_types();
        return true;
    }

private:
    std::vector<element::Type> m_types;
};
}  // namespace sdpa_decomposition_test

namespace {
// Query, key, value, attention mask and scale, of the given types.
ParameterVector make_sdpa_parameters(const std::vector<element::Type>& types) {
    const std::vector<PartialShape> shapes{{1, 32, 32}, {1, 32, 32}, {1, 32, 32}, {1, 32, 32}, {1}};
    ParameterVector parameters;
    for (size_t i = 0; i < shapes.size(); ++i) {
        parameters.push_back(std::make_shared<v0::Parameter>(types[i], shapes[i]));
    }
    return parameters;
}

// Decomposes an SDPA with the `before` types, then refines them to `after`. The reference is refined the same way, and
// its key and value both go through a ConvertLike to the query.
void decompose_then_refine(std::shared_ptr<ov::Model>& model,
                           std::shared_ptr<ov::Model>& model_ref,
                           ov::pass::Manager& manager,
                           const std::vector<element::Type>& before,
                           const std::vector<element::Type>& after) {
    const auto p = make_sdpa_parameters(before);
    const auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(p[0], p[1], p[2], p[3], p[4], false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, p);
    manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.register_pass<sdpa_decomposition_test::RefineParameterTypes>(after);

    const auto r = make_sdpa_parameters(before);
    const auto ref = scaled_dot_product_attention_decomposition(r[0],
                                                                std::make_shared<v1::ConvertLike>(r[1], r[0]),
                                                                std::make_shared<v1::ConvertLike>(r[2], r[0]),
                                                                r[3],
                                                                r[4],
                                                                false);
    model_ref = std::make_shared<ov::Model>(OutputVector{ref}, r);
    sdpa_decomposition_test::RefineParameterTypes(after).run_on_model(model_ref);
}
}  // namespace

// The integer key follows the query's type when that type is only set after the decomposition.
TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionIntegerKeyFollowsRefinedQueryType) {
    const auto dyn = element::dynamic;
    decompose_then_refine(model,
                          model_ref,
                          manager,
                          {dyn, element::i8, dyn, dyn, dyn},
                          {element::f32, element::i8, element::f32, element::f32, element::f32});
}

// A key and a value of dynamic type may be refined to integer types after the decomposition.
TEST_F(TransformationTestsF, ScaledDotProductAttentionDecompositionDynamicKeyValueRefinedToInteger) {
    const auto dyn = element::dynamic;
    decompose_then_refine(model,
                          model_ref,
                          manager,
                          {element::f32, dyn, dyn, element::f32, element::f32},
                          {element::f32, element::i8, element::u4, element::f32, element::f32});
}

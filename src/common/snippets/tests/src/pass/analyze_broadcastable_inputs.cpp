// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/pass/analyze_broadcastable_inputs.hpp"

#include <gtest/gtest.h>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"
#include "snippets/op/rank_normalization.hpp"

namespace ov::test::snippets {
namespace {

using BroadcastableInputs = ov::snippets::pass::AnalyzeBroadcastableInputs::BroadcastableInputs;

std::shared_ptr<ov::op::v0::Parameter> make_param() {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
}

std::shared_ptr<ov::Node> make_transpose(const ov::Output<ov::Node>& input, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{order.size()}, order));
}

std::shared_ptr<ov::Node> make_mha(const ov::Output<ov::Node>& query,
                                   const ov::Output<ov::Node>& key,
                                   const ov::Output<ov::Node>& value,
                                   bool transpose_b) {
    const auto matmul0 = std::make_shared<ov::op::v0::MatMul>(query, key, false, transpose_b);
    const auto softmax = std::make_shared<ov::op::v8::Softmax>(matmul0, -1);
    return std::make_shared<ov::op::v0::MatMul>(softmax, value);
}

BroadcastableInputs analyze(const std::shared_ptr<ov::Node>& output, const ov::ParameterVector& params) {
    BroadcastableInputs inputs;
    const auto body = std::make_shared<ov::Model>(ov::OutputVector{output}, params);
    ov::snippets::pass::AnalyzeBroadcastableInputs(inputs).run_on_model(body);
    return inputs;
}

}  // namespace

TEST(AnalyzeBroadcastableInputs, Binary) {
    const auto param0 = make_param();
    const auto param1 = make_param();
    const auto add = std::make_shared<ov::op::v1::Add>(param0, param1);
    EXPECT_EQ(analyze(add, {param0, param1}), (BroadcastableInputs{{0, 0}, {1, 0}}));
}

TEST(AnalyzeBroadcastableInputs, UnaryWithSingleInput) {
    const auto param = make_param();
    EXPECT_EQ(analyze(std::make_shared<ov::op::v0::Relu>(param), {param}), (BroadcastableInputs{{0, 0}}));
}

TEST(AnalyzeBroadcastableInputs, MHA) {
    const auto query = make_param();
    const auto key = make_param();
    const auto value = make_param();
    EXPECT_EQ(analyze(make_mha(query, key, value, false), {query, key, value}),
              (BroadcastableInputs{{0, 0}, {1, 0}, {2, 0}}));
    EXPECT_EQ(analyze(make_mha(query, key, value, true), {query, key, value}),
              (BroadcastableInputs{{0, 0}, {1, 1}, {2, 0}}));
}

TEST(AnalyzeBroadcastableInputs, MHAWithTransposes) {
    const auto query = make_param();
    const auto key = make_param();
    const auto value = make_param();
    const auto mha = make_mha(make_transpose(query, {0, 2, 1, 3}),
                              make_transpose(key, {0, 2, 3, 1}),
                              make_transpose(value, {0, 2, 1, 3}),
                              false);
    EXPECT_EQ(analyze(make_transpose(mha, {0, 2, 1, 3}), {query, key, value}),
              (BroadcastableInputs{{0, 0}, {1, 2}, {2, 0}}));
}

TEST(AnalyzeBroadcastableInputs, MHAWithEltwiseOnTransposedInput) {
    const auto query = make_param();
    const auto key = make_param();
    const auto value = make_param();
    const auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(1));
    const auto rank_norm = std::make_shared<ov::snippets::op::RankNormalization>(scale, 3, 0);
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(key, rank_norm);
    // `scale` doesn't have the dimension which is the last one for MatMul0
    EXPECT_EQ(analyze(make_mha(query, multiply, value, true), {query, key, value, scale}),
              (BroadcastableInputs{{0, 0}, {1, 0}, {1, 1}, {2, 0}, {3, 0}}));
}

TEST(AnalyzeBroadcastableInputs, RankNormalizationWithAppendedDimension) {
    const auto blocked = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(5));
    const auto planar = make_param();
    const auto rank_norm = std::make_shared<ov::snippets::op::RankNormalization>(planar, 0, 1);
    const auto add = std::make_shared<ov::op::v1::Add>(blocked, rank_norm);
    EXPECT_EQ(analyze(add, {blocked, planar}), (BroadcastableInputs{{0, 0}}));
}

}  // namespace ov::test::snippets

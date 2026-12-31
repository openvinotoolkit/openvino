// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/unroll_shared_query_pooling.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softmax.hpp"

namespace {

constexpr int64_t HIDDEN = 4;

template <typename T>
std::size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    std::size_t n = 0u;
    for (const auto& op : model->get_ops()) {
        n += ov::is_type<T>(op) ? 1u : 0u;
    }
    return n;
}

struct PoolingOptions {
    int64_t queries = 1;
    bool learned_query = true;
    bool separate_values = false;  // the weighted sum is taken over another tensor than the scored one
    int64_t broadcast_to = 0;      // non-zero: the scaling of the scores broadcasts the query dimension
};

// pooled = MatMul(Softmax(MatMul(q, K, transpose_b) * 0.5), K), where K is [batch, seq, states, HIDDEN]
std::shared_ptr<ov::Model> build_pooling_model(const PoolingOptions& options) {
    const ov::PartialShape keys_shape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 3, HIDDEN};
    const auto keys = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, keys_shape);
    ov::ParameterVector parameters{keys};

    std::shared_ptr<ov::Node> query;
    const ov::Shape query_shape{1, 1, static_cast<std::size_t>(options.queries), HIDDEN};
    if (options.learned_query) {
        std::vector<float> values;
        for (int64_t i = 0; i < options.queries * HIDDEN; ++i) {
            values.push_back(0.1f * static_cast<float>(i + 1));
        }
        query = ov::op::v0::Constant::create(ov::element::f32, query_shape, values);
    } else {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, query_shape));
        query = parameters.back();
    }

    std::shared_ptr<ov::Node> values = keys;
    if (options.separate_values) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, keys_shape));
        values = parameters.back();
    }

    const auto scores = std::make_shared<ov::op::v0::MatMul>(query, keys, false, true);
    const ov::Shape scale_shape =
        options.broadcast_to == 0 ? ov::Shape{} : ov::Shape{1, 1, static_cast<std::size_t>(options.broadcast_to), 1};
    const auto temperature = ov::op::v0::Constant::create(ov::element::f32,
                                                          scale_shape,
                                                          std::vector<float>(ov::shape_size(scale_shape), 0.5f));
    const auto scaled = std::make_shared<ov::op::v1::Multiply>(scores, temperature);
    const auto weights = std::make_shared<ov::op::v8::Softmax>(scaled, -1);
    const auto pooled = std::make_shared<ov::op::v0::MatMul>(weights, values);
    pooled->set_friendly_name("pooled");

    return std::make_shared<ov::Model>(ov::OutputVector{pooled}, parameters);
}

std::vector<float> evaluate(const std::shared_ptr<ov::Model>& model, const ov::Tensor& keys) {
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{0})};
    model->evaluate(outputs, {keys});
    const float* data = outputs.front().data<float>();
    return std::vector<float>(data, data + outputs.front().get_size());
}

class UnrollSharedQueryPoolingTest : public ::testing::TestWithParam<int64_t> {};

TEST_P(UnrollSharedQueryPoolingTest, RewritesAndKeepsTheResult) {
    const auto model = build_pooling_model({GetParam()});
    const auto reference = model->clone();

    ov::npuw::UnrollSharedQueryPooling pass;
    EXPECT_TRUE(pass.run_on_model(model));
    EXPECT_EQ(pass.rewritten_poolings(), 1u);
    // Only the flattened scores are left as a MatMul, the weighted sum is one ReduceSum per query
    EXPECT_EQ(count_ops<ov::op::v0::MatMul>(model), 1u);
    EXPECT_EQ(count_ops<ov::op::v1::ReduceSum>(model), static_cast<std::size_t>(GetParam()));
    EXPECT_EQ(model->get_results().front()->input_value(0).get_node()->get_friendly_name(), "pooled");

    ov::Tensor keys(ov::element::f32, ov::Shape{2, 3, 3, HIDDEN});
    for (std::size_t i = 0u; i < keys.get_size(); ++i) {
        keys.data<float>()[i] = std::sin(static_cast<float>(i));
    }
    const auto expected = evaluate(reference, keys);
    const auto actual = evaluate(model, keys);
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_EQ(actual.size(), static_cast<std::size_t>(2 * 3 * GetParam() * HIDDEN));
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "at " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Queries, UnrollSharedQueryPoolingTest, ::testing::Values(1, 3, 8));

void expect_untouched(const PoolingOptions& options) {
    const auto model = build_pooling_model(options);

    ov::npuw::UnrollSharedQueryPooling pass;
    EXPECT_FALSE(pass.run_on_model(model));
    EXPECT_EQ(pass.rewritten_poolings(), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::MatMul>(model), 2u);
}

TEST(UnrollSharedQueryPoolingNegativeTest, LeavesAttentionWithActivationQuery) {
    PoolingOptions options;
    options.learned_query = false;
    expect_untouched(options);
}

TEST(UnrollSharedQueryPoolingNegativeTest, LeavesPoolingOfAnotherTensor) {
    PoolingOptions options;
    options.separate_values = true;
    expect_untouched(options);
}

TEST(UnrollSharedQueryPoolingNegativeTest, LeavesBroadcastQueryDimension) {
    PoolingOptions options;
    options.broadcast_to = 3;
    expect_untouched(options);
}

TEST(UnrollSharedQueryPoolingNegativeTest, LeavesManyQueries) {
    PoolingOptions options;
    options.queries = 9;
    expect_untouched(options);
}

}  // namespace

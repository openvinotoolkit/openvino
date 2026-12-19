// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/common/pass/disable_bf16_comp_sin_cos_embedding.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_set>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace sin_cos_embedding_test {
namespace {

const std::string name_scale_mul = "scale_mul";
const std::string name_unsqueeze = "unsqueeze";
const std::string name_reshape = "reshape";
const std::string name_freq_mul = "freq_mul";
const std::string name_sin = "sin";
const std::string name_cos = "cos";
const std::string name_concat = "concat";
const std::string name_relu = "relu";

std::shared_ptr<ov::Model> getModelSinCos(const ov::Output<ov::Node>& angle,
                                          const ov::ParameterVector& params,
                                          bool with_cos = true,
                                          bool with_concat = true) {
    auto sin = std::make_shared<ov::op::v0::Sin>(angle);
    sin->set_friendly_name(name_sin);
    if (!with_cos) {
        return std::make_shared<ov::Model>(ov::OutputVector{sin}, params);
    }
    auto cos = std::make_shared<ov::op::v0::Cos>(angle);
    cos->set_friendly_name(name_cos);
    if (!with_concat) {
        return std::make_shared<ov::Model>(ov::OutputVector{sin, cos}, params);
    }
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{sin, cos}, -1);
    concat->set_friendly_name(name_concat);
    return std::make_shared<ov::Model>(ov::OutputVector{concat}, params);
}

std::shared_ptr<ov::Model> getModelTimestepEmbedding(bool freq_on_first_input,
                                                      bool use_reshape = false,
                                                      bool with_concat = true) {
    auto timestep = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});

    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1000.0f});
    auto scale_mul = std::make_shared<ov::op::v1::Multiply>(timestep, scale);
    scale_mul->set_friendly_name(name_scale_mul);

    std::shared_ptr<ov::Node> x;
    if (use_reshape) {
        auto target_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 1});
        x = std::make_shared<ov::op::v1::Reshape>(scale_mul, target_shape, false);
        x->set_friendly_name(name_reshape);
    } else {
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        x = std::make_shared<ov::op::v0::Unsqueeze>(scale_mul, axis);
        x->set_friendly_name(name_unsqueeze);
    }

    auto freqs = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 128}, {0.5f});
    auto freq_mul = freq_on_first_input ? std::make_shared<ov::op::v1::Multiply>(freqs, x)
                                        : std::make_shared<ov::op::v1::Multiply>(x, freqs);
    freq_mul->set_friendly_name(name_freq_mul);

    return getModelSinCos(freq_mul, {timestep}, true, with_concat);
}

std::shared_ptr<ov::Model> getModelAngle(const ov::PartialShape& x_shape,
                                         const ov::Shape& freq_shape,
                                         bool with_cos = true) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, x_shape);
    auto freqs = ov::op::v0::Constant::create(ov::element::f32, freq_shape, {0.5f});
    auto freq_mul = std::make_shared<ov::op::v1::Multiply>(x, freqs);
    freq_mul->set_friendly_name(name_freq_mul);
    return getModelSinCos(freq_mul, {x}, with_cos);
}

std::shared_ptr<ov::Model> getModelMulWithoutConstant() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1});
    auto freqs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 128});
    auto freq_mul = std::make_shared<ov::op::v1::Multiply>(x, freqs);
    freq_mul->set_friendly_name(name_freq_mul);
    return getModelSinCos(freq_mul, {x, freqs});
}

std::shared_ptr<ov::Model> getModelSinAfterRelu() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 128});
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    relu->set_friendly_name(name_relu);
    return getModelSinCos(relu, {input});
}

}  // namespace

class DisableBF16CompSinCosEmbeddingTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_cpu::DisableBF16CompSinCosEmbedding>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (HasFatalFailure()) {
            return;
        }
        for (const auto& op : model->get_ops()) {
            EXPECT_EQ(ov::is_conversion_disabled(op, ov::element::f16),
                      expected_marked.count(op->get_friendly_name()) > 0)
                << "Unexpected precision conversion mark on node: " << op->get_friendly_name();
            EXPECT_FALSE(ov::is_conversion_disabled(op, ov::element::f32, ov::element::bf16));
        }
    }

    void expect_marked(const std::unordered_set<std::string>& names) {
        expected_marked = names;
        for (const auto& op : model_ref->get_ops()) {
            if (names.count(op->get_friendly_name())) {
                ov::disable_conversion(op, ov::element::f16);
            }
        }
    }

    std::unordered_set<std::string> expected_marked;
};

class DisableBF16CompSinCosEmbeddingTimestepTest : public DisableBF16CompSinCosEmbeddingTest,
                                                   public testing::WithParamInterface<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& info) {
        return info.param ? "ConstantOnFirstInput" : "ConstantOnSecondInput";
    }

protected:
    void SetUp() override {
        DisableBF16CompSinCosEmbeddingTest::SetUp();
        model = getModelTimestepEmbedding(GetParam());
        model_ref = getModelTimestepEmbedding(GetParam());
        expect_marked({name_scale_mul, name_unsqueeze, name_freq_mul, name_sin, name_cos, name_concat});
    }
};

TEST_P(DisableBF16CompSinCosEmbeddingTimestepTest, TimestepEmbedding) {}

INSTANTIATE_TEST_SUITE_P(DisableBF16CompSinCosEmbedding,
                         DisableBF16CompSinCosEmbeddingTimestepTest,
                         ::testing::Bool(),
                         DisableBF16CompSinCosEmbeddingTimestepTest::getTestCaseName);

TEST_F(DisableBF16CompSinCosEmbeddingTest, ReshapeToColumn) {
    model = getModelTimestepEmbedding(false, true);
    model_ref = getModelTimestepEmbedding(false, true);
    expect_marked({name_scale_mul, name_reshape, name_freq_mul, name_sin, name_cos, name_concat});
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, ParameterInput) {
    model = getModelAngle({-1, 1}, {1, 128});
    model_ref = getModelAngle({-1, 1}, {1, 128});
    expect_marked({name_freq_mul, name_sin, name_cos, name_concat});
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, SinCosWithoutConcatConsumer) {
    model = getModelTimestepEmbedding(false, false, false);
    model_ref = getModelTimestepEmbedding(false, false, false);
    expect_marked({name_scale_mul, name_unsqueeze, name_freq_mul, name_sin, name_cos});
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, SinCosWithConcatConsumer) {
    model = getModelTimestepEmbedding(false, false, true);
    model_ref = getModelTimestepEmbedding(false, false, true);
    expect_marked({name_scale_mul, name_unsqueeze, name_freq_mul, name_sin, name_cos, name_concat});
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, MultiplyWithoutConstant_NoOp) {
    model = getModelMulWithoutConstant();
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, SinAfterRelu_NoOp) {
    model = getModelSinAfterRelu();
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, SinWithoutCos_NoOp) {
    model = getModelAngle({-1, 1}, {1, 128}, false);
}

TEST_F(DisableBF16CompSinCosEmbeddingTest, NotOuterProduct_NoOp) {
    model = getModelAngle({1, 128}, {1, 128});
}

}  // namespace sin_cos_embedding_test

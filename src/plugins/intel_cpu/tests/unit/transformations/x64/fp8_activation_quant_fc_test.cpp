// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "transformations/cpu_opset/x64/pass/fp8_activation_quant_fc.hpp"

using namespace ov;
using namespace ov::intel_cpu;

namespace {

constexpr size_t IC = 64;
constexpr size_t OC = 32;

std::shared_ptr<op::v0::Constant> scalar(element::Type type, float value) {
    return op::v0::Constant::create(type, Shape{}, {value});
}

std::shared_ptr<Node> noBias() {
    return std::make_shared<op::v0::Constant>(element::dynamic, Shape{0});
}

// The weights are a Parameter: the pass only checks their type, and fp8 constants can't be compared by value
std::shared_ptr<Node> makeFc(const Output<Node>& src,
                             const Output<Node>& bias,
                             element::Type outType,
                             element::Type weiType = element::f8e4m3) {
    auto weights = std::make_shared<op::v0::Parameter>(weiType, Shape{OC, IC});
    auto scales = op::v0::Constant::create(element::f32, Shape{OC, 1}, std::vector<float>(OC, 0.5F));
    return std::make_shared<op::internal::FullyConnectedCompressed>(src, weights, bias, scales, outType);
}

// x -> Multiply(s) -> Clamp -> Convert(f8)
std::shared_ptr<Node> makeQuantize(const Output<Node>& x, float s) {
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(x.get_element_type(), s));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, -448.0, 448.0);
    return std::make_shared<op::v0::Convert>(clamp, element::f8e4m3);
}

// decomposed FakeConvert (scale s) [-> Multiply(c)]
std::shared_ptr<Node> makeFakeConvert(const Output<Node>& x, float s, float c = 1.0F) {
    const auto type = x.get_element_type();
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, s), type);
    std::shared_ptr<Node> out = std::make_shared<op::v1::Multiply>(back, scalar(type, 1.0F / s));
    if (c != 1.0F) {
        out = std::make_shared<op::v1::Multiply>(out, scalar(type, c));
    }
    return out;
}

std::shared_ptr<Model> makeModel(const OutputVector& outputs, const std::shared_ptr<op::v0::Parameter>& x) {
    // the src first, then the weights Parameters in topological order
    ParameterVector params{x};
    NodeVector roots;
    for (const auto& output : outputs) {
        roots.push_back(output.get_node_shared_ptr());
    }
    for (const auto& node : ov::topological_sort(roots)) {
        if (auto p = ov::as_type_ptr<op::v0::Parameter>(node); p && p != x) {
            params.push_back(p);
        }
    }
    return std::make_shared<Model>(outputs, params);
}

class Fp8ActivationQuantizationFCTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        // The values of the dequantization scale and of the bias are checked by Fp8ActivationQuantizationFCValues:
        // the comparator can't compare the empty bias constant by value.
        // no reference inference: fp8 inputs can't be generated
        comparator.disable(FunctionsComparator::CmpValues::ACCURACY);
    }
};

}  // namespace

TEST_F(Fp8ActivationQuantizationFCTest, Static) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeQuantize(x, 4.0F), noBias(), element::f32);
        auto dequantize = std::make_shared<op::v1::Multiply>(fc, scalar(element::f32, 0.25F));
        model_ref = makeModel(OutputVector{dequantize}, x);
    }
}

// The scale-down Multiply of ActivationsScaling (f16) folds into the dequantization, the bias is divided by it
TEST_F(Fp8ActivationQuantizationFCTest, StaticWithScaleDownAndBias) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        // d = 0.25 * 0.125
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 16.0F));
        auto fc = makeFc(makeQuantize(x, 4.0F), bias, element::f16);
        auto dequantize = std::make_shared<op::v1::Multiply>(fc, scalar(element::f16, 0.03125F));
        model_ref = makeModel(OutputVector{dequantize}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, Dynamic) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, DynamicWithScaleDown) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), noBias(), element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto scaled = std::make_shared<op::v1::Multiply>(x, scalar(element::f16, 0.125F));
        auto fc = makeFc(scaled, noBias(), element::f16);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// One quantized activation shared by several FCs (q / k / v projections): every FC is rewired
TEST_F(Fp8ActivationQuantizationFCTest, StaticSharedActivation) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fq = makeFakeConvert(x, 2.0F);
        auto fc0 = makeFc(fq, noBias(), element::f32);
        auto fc1 = makeFc(fq, noBias(), element::f32);
        model = makeModel(OutputVector{fc0, fc1}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto q = makeQuantize(x, 2.0F);
        auto fc0 = std::make_shared<op::v1::Multiply>(makeFc(q, noBias(), element::f32), scalar(element::f32, 0.5F));
        auto fc1 = std::make_shared<op::v1::Multiply>(makeFc(q, noBias(), element::f32), scalar(element::f32, 0.5F));
        model_ref = makeModel(OutputVector{fc0, fc1}, x);
    }
}

// Not fp8 weights: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNonFp8Weights) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32, element::u8);
    model = makeModel(OutputVector{fc}, x);
}

// Per-channel dequantization scale: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativePerChannelScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f32);
    auto perChannel = op::v0::Constant::create(element::f32, Shape{1, IC}, std::vector<float>(IC, 0.25F));
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(back, perChannel), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// No static quantization in front of the FC: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNoFakeConvert) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 0.25F)), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// The scalar of the moved dequantization and the rescaled bias
TEST(Fp8ActivationQuantizationFCValues, StaticScaleAndBias) {
    auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
    auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
    auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
    auto model = makeModel(OutputVector{fc}, x);

    ov::pass::Manager manager;
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    manager.run_passes(model);

    const auto dequantize = ov::as_type_ptr<op::v1::Multiply>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_NE(dequantize, nullptr);
    const auto newFc = ov::as_type_ptr<op::internal::FullyConnectedCompressed>(dequantize->get_input_node_shared_ptr(0));
    ASSERT_NE(newFc, nullptr);
    EXPECT_EQ(newFc->get_input_element_type(0), element::f8e4m3);
    EXPECT_EQ(newFc->get_output_element_type(0), element::f16);

    const auto scale = ov::as_type_ptr<op::v0::Constant>(dequantize->get_input_node_shared_ptr(1));
    ASSERT_NE(scale, nullptr);
    EXPECT_EQ(scale->get_element_type(), element::f16);
    EXPECT_FLOAT_EQ(scale->cast_vector<float>()[0], 0.03125F);  // 0.25 * 0.125

    const auto newBias = ov::as_type_ptr<op::v0::Constant>(newFc->get_input_node_shared_ptr(2));
    ASSERT_NE(newBias, nullptr);
    for (const auto v : newBias->cast_vector<float>()) {
        EXPECT_FLOAT_EQ(v, 16.0F);  // 0.5 / 0.03125
    }
}

// A dequantization scale that does not fit in the f16 output keeps the graph unchanged
TEST(Fp8ActivationQuantizationFCValues, StaticScaleOutOfF16Range) {
    auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
    // 1 / s = 2^-15 is below the smallest normal f16 (2^-14)
    auto fc = makeFc(makeFakeConvert(x, 32768.0F), noBias(), element::f16);
    auto model = makeModel(OutputVector{fc}, x);

    ov::pass::Manager manager;
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    manager.run_passes(model);

    EXPECT_NE(ov::as_type_ptr<op::internal::FullyConnectedCompressed>(
                  model->get_results()[0]->get_input_node_shared_ptr(0)),
              nullptr);
}

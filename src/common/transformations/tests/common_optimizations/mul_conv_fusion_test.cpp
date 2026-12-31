// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/mul_conv_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"

namespace {

enum class MulConvType { Convolution, GroupConvolution, ConvolutionBackpropData, GroupConvolutionBackpropData };

constexpr float kWeightsValue = 0.5f;
constexpr float kMulValue = 2.0f;

struct MulConvBroadcastCase {
    MulConvType type;
    ov::PartialShape input_shape;
    ov::Shape const_shape;  // constant of the Multiply in front of the convolution
    bool fused;
};

// 3x3 convolutions with 2 input channels which keep the spatial dimensions of the data. The group variants are
// depthwise.
std::shared_ptr<ov::Node> make_mul_conv_op(MulConvType type,
                                           const ov::Output<ov::Node>& data,
                                           float weights_value) {
    const ov::Strides strides{1, 1};
    const ov::CoordinateDiff pads{1, 1};

    ov::Shape weights_shape;
    if (type == MulConvType::Convolution || type == MulConvType::ConvolutionBackpropData) {
        weights_shape = ov::Shape{2, 2, 3, 3};
    } else {
        weights_shape = ov::Shape{2, 1, 1, 3, 3};
    }
    const auto weights = ov::op::v0::Constant::create(ov::element::f32, weights_shape, {weights_value});

    switch (type) {
    case MulConvType::Convolution:
        return std::make_shared<ov::op::v1::Convolution>(data, weights, strides, pads, pads, strides);
    case MulConvType::GroupConvolution:
        return std::make_shared<ov::op::v1::GroupConvolution>(data, weights, strides, pads, pads, strides);
    case MulConvType::ConvolutionBackpropData:
        return std::make_shared<ov::op::v1::ConvolutionBackpropData>(data, weights, strides, pads, pads, strides);
    default:
        return std::make_shared<ov::op::v1::GroupConvolutionBackpropData>(data, weights, strides, pads, pads, strides);
    }
}

std::shared_ptr<ov::Model> make_mul_conv_model(const MulConvBroadcastCase& c) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, c.input_shape);
    auto constant = ov::op::v0::Constant::create(ov::element::f32, c.const_shape, {kMulValue});
    auto mul = std::make_shared<ov::op::v1::Multiply>(input, constant);
    return std::make_shared<ov::Model>(ov::OutputVector{make_mul_conv_op(c.type, mul, kWeightsValue)},
                                       ov::ParameterVector{input});
}

// The constant is folded into the weights
std::shared_ptr<ov::Model> make_mul_conv_model_ref(const MulConvBroadcastCase& c) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, c.input_shape);
    return std::make_shared<ov::Model>(ov::OutputVector{make_mul_conv_op(c.type, input, kWeightsValue * kMulValue)},
                                       ov::ParameterVector{input});
}

std::string mul_conv_type_name(MulConvType type) {
    switch (type) {
    case MulConvType::Convolution:
        return "Convolution";
    case MulConvType::GroupConvolution:
        return "GroupConvolution";
    case MulConvType::ConvolutionBackpropData:
        return "ConvolutionBackpropData";
    default:
        return "GroupConvolutionBackpropData";
    }
}

std::string mul_conv_shape_name(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return "dynrank";
    }
    if (shape.size() == 0) {
        return "scalar";
    }
    std::ostringstream ss;
    for (size_t i = 0; i < shape.size(); ++i) {
        ss << (i ? "x" : "") << (shape[i].is_static() ? std::to_string(shape[i].get_length()) : "dyn");
    }
    return ss.str();
}

std::ostream& operator<<(std::ostream& os, const MulConvBroadcastCase& c) {
    return os << mul_conv_type_name(c.type) << "_input_" << mul_conv_shape_name(c.input_shape) << "_const_"
              << mul_conv_shape_name(c.const_shape) << (c.fused ? "_fused" : "_not_fused");
}

class MulConvFusionBroadcastTest : public testing::WithParamInterface<MulConvBroadcastCase>,
                                   public TransformationTestsF {
public:
    MulConvFusionBroadcastTest() {
        // the folded weights have to include the constant of the Multiply
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<MulConvBroadcastCase>& info) {
        std::ostringstream ss;
        ss << info.param;
        return ss.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& c = GetParam();
        model = make_mul_conv_model(c);
        if (c.fused) {
            model_ref = make_mul_conv_model_ref(c);
        }
        manager.register_pass<ov::pass::MultiplyConvolutionFusion>();
        manager.register_pass<ov::pass::MultiplyGroupConvolutionFusion>();
        manager.register_pass<ov::pass::MultiplyConvolutionBackpropDataFusion>();
        manager.register_pass<ov::pass::MultiplyGroupConvolutionBackpropDataFusion>();
    }
};

TEST_P(MulConvFusionBroadcastTest, CompareWithRef) {}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    MulConvFusionBroadcastTest,
    testing::Values(
        // the constant enlarges H of the input while W of the input is broadcast over the constant
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, 1, 16}, {1, 2, 3, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, 1, 16}, {1, 2, 3, 1}, false},
        // the same with a constant of a lower rank
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, 1, 16}, {2, 3, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, 1, 16}, {2, 3, 1}, false},
        // a dynamic H of the input can be 1 at runtime
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, -1, 16}, {1, 2, 3, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, -1, 16}, {1, 2, 3, 1}, false},
        // the constant broadcasts the channel of the input, which the convolution cannot consume directly
        MulConvBroadcastCase{MulConvType::Convolution, {1, 1, 8, 8}, {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 1, 8, 8}, {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, {1, 1, 8, 8}, {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData, {1, 1, 8, 8}, {1, 2, 1, 1}, false},
        // with a dynamic rank of the input it is unknown whether the Multiply keeps its shape
        MulConvBroadcastCase{MulConvType::Convolution, ov::PartialShape::dynamic(), {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolution, ov::PartialShape::dynamic(), {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, ov::PartialShape::dynamic(), {1, 2, 1, 1}, false},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData,
                             ov::PartialShape::dynamic(),
                             {1, 2, 1, 1},
                             false},
        // per-channel constants keep the shape of the input
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, {1, 2, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData, {1, 2, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, -1, -1}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, -1, -1}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, {1, 2, -1, -1}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData, {1, 2, -1, -1}, {1, 2, 1, 1}, true},
        // a dynamic channel of the input has to match the weights
        MulConvBroadcastCase{MulConvType::Convolution, {1, -1, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, -1, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, {1, -1, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData, {1, -1, 8, 8}, {1, 2, 1, 1}, true},
        MulConvBroadcastCase{MulConvType::Convolution, {-1, -1, -1, -1}, {1, 2, 1, 1}, true},
        // scalar constants
        MulConvBroadcastCase{MulConvType::Convolution, {1, 2, 8, 8}, {}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolution, {1, 2, 8, 8}, {}, true},
        MulConvBroadcastCase{MulConvType::ConvolutionBackpropData, {1, 2, 8, 8}, {}, true},
        MulConvBroadcastCase{MulConvType::GroupConvolutionBackpropData, {1, 2, 8, 8}, {}, true}),
    MulConvFusionBroadcastTest::getTestCaseName);

}  // namespace

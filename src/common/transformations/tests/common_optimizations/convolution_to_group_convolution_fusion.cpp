// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/convolution_to_group_convolution_fusion.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/pass/manager.hpp"

using namespace testing;
using namespace ov;

TEST_F(TransformationTestsF, ConvToGroupConvFusionSplit) {
    Shape input_shape{2, 10, 14, 14};
    size_t num_splits = 5;
    int axis = 1;
    Shape weights_shape{3, input_shape[1] / num_splits, 1, 1};
    const auto spatial_dim_size = weights_shape.size() - 2;
    Strides strides(spatial_dim_size, 1);
    CoordinateDiff pads_begin(spatial_dim_size, 0);
    CoordinateDiff pads_end(spatial_dim_size, 0);
    Strides dilations(spatial_dim_size, 1);

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        const auto axis_node = opset10::Constant::create(element::i32, Shape{}, {axis});
        const auto split = std::make_shared<opset10::Split>(data, axis_node, num_splits);
        OutputVector concat_inputs;
        concat_inputs.reserve(num_splits);
        for (size_t i = 0; i < num_splits; i++) {
            const auto weights = opset10::Constant::create(element::f32, weights_shape, {i + 1});
            concat_inputs.push_back(std::make_shared<opset10::Convolution>(split->output(i),
                                                                           weights,
                                                                           strides,
                                                                           pads_begin,
                                                                           pads_end,
                                                                           dilations));
        }
        const auto concat = std::make_shared<opset10::Concat>(concat_inputs, axis);
        model = std::make_shared<Model>(concat, ParameterVector{data});
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        OutputVector concat_inputs;
        concat_inputs.reserve(num_splits);
        Shape new_weights_shape = weights_shape;
        new_weights_shape.insert(new_weights_shape.begin(), 1);
        for (size_t i = 0; i < num_splits; i++) {
            const auto weights = opset10::Constant::create(element::f32, new_weights_shape, {i + 1});
            concat_inputs.push_back(weights);
        }
        const auto concat = std::make_shared<opset10::Concat>(concat_inputs, 0);
        const auto conv =
            std::make_shared<opset10::GroupConvolution>(data, concat, strides, pads_begin, pads_end, dilations);
        model_ref = std::make_shared<Model>(conv, ParameterVector{data});
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, ConvToGroupConvFusionVariadicSplit) {
    Shape input_shape{2, 10, 14, 14};
    size_t num_splits = 5;
    int axis = 1;
    Shape weights_shape{3, input_shape[1] / num_splits, 1, 1};
    const auto spatial_dim_size = weights_shape.size() - 2;
    Strides strides(spatial_dim_size, 1);
    CoordinateDiff pads_begin(spatial_dim_size, 0);
    CoordinateDiff pads_end(spatial_dim_size, 0);
    Strides dilations(spatial_dim_size, 1);

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        const auto axis_node = opset10::Constant::create(element::i32, Shape{}, {axis});
        const auto split_lengths =
            opset10::Constant::create(element::i32, Shape{num_splits}, std::vector<int>(num_splits, 2));
        const auto split = std::make_shared<opset10::VariadicSplit>(data, axis_node, split_lengths);
        OutputVector concat_inputs;
        concat_inputs.reserve(num_splits);
        for (size_t i = 0; i < num_splits; i++) {
            const auto weights = opset10::Constant::create(element::f32, weights_shape, {i + 1});
            concat_inputs.push_back(std::make_shared<opset10::Convolution>(split->output(i),
                                                                           weights,
                                                                           strides,
                                                                           pads_begin,
                                                                           pads_end,
                                                                           dilations));
        }
        const auto concat = std::make_shared<opset10::Concat>(concat_inputs, axis);
        model = std::make_shared<Model>(concat, ParameterVector{data});
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        OutputVector concat_inputs;
        concat_inputs.reserve(num_splits);
        Shape new_weights_shape = weights_shape;
        new_weights_shape.insert(new_weights_shape.begin(), 1);
        for (size_t i = 0; i < num_splits; i++) {
            const auto weights = opset10::Constant::create(element::f32, new_weights_shape, {i + 1});
            concat_inputs.push_back(weights);
        }
        const auto concat = std::make_shared<opset10::Concat>(concat_inputs, 0);
        const auto conv =
            std::make_shared<opset10::GroupConvolution>(data, concat, strides, pads_begin, pads_end, dilations);
        model_ref = std::make_shared<Model>(conv, ParameterVector{data});
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, NegativeConvToGroupConvFusionSplitInvalidAxis) {
    Shape input_shape{2, 10, 14, 14};
    int num_splits = 2;
    int axis = 2;
    Shape weights_shape{3, input_shape[1], 1, 1};
    const auto spatial_dim_size = weights_shape.size() - 2;
    Strides strides(spatial_dim_size, 1);
    CoordinateDiff pads_begin(spatial_dim_size, 0);
    CoordinateDiff pads_end(spatial_dim_size, 0);
    Strides dilations(spatial_dim_size, 1);

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        const auto axis_node = opset10::Constant::create(element::i32, Shape{}, {axis});
        const auto split = std::make_shared<opset10::Split>(data, axis_node, num_splits);
        OutputVector concat_inputs;
        concat_inputs.reserve(num_splits);
        for (int i = 0; i < num_splits; i++) {
            const auto weights = opset10::Constant::create(element::f32, weights_shape, {i + 1});
            concat_inputs.push_back(std::make_shared<opset10::Convolution>(split->output(i),
                                                                           weights,
                                                                           strides,
                                                                           pads_begin,
                                                                           pads_end,
                                                                           dilations));
        }
        const auto concat = std::make_shared<opset10::Concat>(concat_inputs, axis);
        model = std::make_shared<Model>(concat, ParameterVector{data});
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, NegativeConvToGroupConvFusionSplitNotMatchingConvAttributes) {
    Shape input_shape{2, 10, 14, 14};
    size_t num_splits = 2;
    int axis = 1;
    const auto spatial_dim_size = 2;

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        const auto axis_node = opset10::Constant::create(element::i32, Shape{}, {axis});
        const auto split = std::make_shared<opset10::Split>(data, axis_node, num_splits);

        const auto weights1 = opset10::Constant::create(element::f32, Shape{3, input_shape[1] / num_splits, 2, 2}, {1});
        Strides strides1(spatial_dim_size, 1);
        CoordinateDiff pads_begin1(spatial_dim_size, 1);
        CoordinateDiff pads_end1(spatial_dim_size, 1);
        Strides dilations1(spatial_dim_size, 1);
        const auto conv1 = std::make_shared<opset10::Convolution>(split->output(0),
                                                                  weights1,
                                                                  strides1,
                                                                  pads_begin1,
                                                                  pads_end1,
                                                                  dilations1);

        const auto weights2 = opset10::Constant::create(element::f32, Shape{3, input_shape[1] / num_splits, 4, 4}, {1});
        Strides strides2(spatial_dim_size, 1);
        CoordinateDiff pads_begin2(spatial_dim_size, 2);
        CoordinateDiff pads_end2(spatial_dim_size, 2);
        Strides dilations2(spatial_dim_size, 1);
        const auto conv2 = std::make_shared<opset10::Convolution>(split->output(1),
                                                                  weights2,
                                                                  strides2,
                                                                  pads_begin2,
                                                                  pads_end2,
                                                                  dilations2);
        const auto concat = std::make_shared<opset10::Concat>(OutputVector{conv1, conv2}, axis);
        model = std::make_shared<Model>(concat, ParameterVector{data});
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, NegativeConvToGroupConvFusionVariadicSplitUnevenSplitLengths) {
    Shape input_shape{2, 10, 14, 14};
    int axis = 1;
    const auto spatial_dim_size = 2;
    Strides strides(spatial_dim_size, 1);
    CoordinateDiff pads_begin(spatial_dim_size, 0);
    CoordinateDiff pads_end(spatial_dim_size, 0);
    Strides dilations(spatial_dim_size, 1);

    {
        const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
        const auto axis_node = opset10::Constant::create(element::i32, Shape{}, {axis});
        const auto split_lengths = opset10::Constant::create(element::i32,
                                                             Shape{2},
                                                             std::vector<int>{3, static_cast<int>(input_shape[1]) - 3});
        const auto split = std::make_shared<opset10::VariadicSplit>(data, axis_node, split_lengths);
        const auto weights1 = opset10::Constant::create(element::f32, Shape{3, 3, 1, 1}, {1});
        const auto conv1 = std::make_shared<opset10::Convolution>(split->output(0),
                                                                  weights1,
                                                                  strides,
                                                                  pads_begin,
                                                                  pads_end,
                                                                  dilations);
        const auto weights2 = opset10::Constant::create(element::f32, Shape{3, 7, 1, 1}, {2});
        const auto conv2 = std::make_shared<opset10::Convolution>(split->output(1),
                                                                  weights2,
                                                                  strides,
                                                                  pads_begin,
                                                                  pads_end,
                                                                  dilations);
        const auto concat = std::make_shared<opset10::Concat>(OutputVector{conv1, conv2}, axis);
        model = std::make_shared<Model>(concat, ParameterVector{data});
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

namespace {

// Builds Split(axis 1) -> Convolution(1x1) -> Concat(concat_axis), the subgraph of a grouped
// convolution. An empty split_lengths creates a Split, otherwise a VariadicSplit with these lengths.
// conv_inputs lists, for each Concat input, the Split output its Convolution consumes.
std::shared_ptr<Model> getModel(const Shape& input_shape,
                                size_t num_splits,
                                const std::vector<int>& split_lengths,
                                const std::vector<size_t>& conv_inputs,
                                int64_t concat_axis) {
    const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
    const auto axis = opset10::Constant::create(element::i32, Shape{}, {1});
    std::shared_ptr<Node> split;
    if (split_lengths.empty()) {
        split = std::make_shared<opset10::Split>(data, axis, num_splits);
    } else {
        const auto lengths = opset10::Constant::create(element::i32, Shape{split_lengths.size()}, split_lengths);
        split = std::make_shared<opset10::VariadicSplit>(data, axis, lengths);
    }
    const Shape weights_shape{3, input_shape[1] / num_splits, 1, 1};
    OutputVector concat_inputs;
    for (size_t i = 0; i < conv_inputs.size(); i++) {
        const auto weights = opset10::Constant::create(element::f32, weights_shape, {i + 1});
        concat_inputs.push_back(std::make_shared<opset10::Convolution>(split->output(conv_inputs[i]),
                                                                       weights,
                                                                       Strides{1, 1},
                                                                       CoordinateDiff{0, 0},
                                                                       CoordinateDiff{0, 0},
                                                                       Strides{1, 1}));
    }
    const auto concat = std::make_shared<opset10::Concat>(concat_inputs, concat_axis);
    return std::make_shared<Model>(concat, ParameterVector{data});
}

std::shared_ptr<Model> getModelRef(const Shape& input_shape, size_t num_splits) {
    const auto data = std::make_shared<opset10::Parameter>(element::f32, input_shape);
    const Shape weights_shape{1, 3, input_shape[1] / num_splits, 1, 1};
    OutputVector weights;
    for (size_t i = 0; i < num_splits; i++) {
        weights.push_back(opset10::Constant::create(element::f32, weights_shape, {i + 1}));
    }
    const auto conv = std::make_shared<opset10::GroupConvolution>(data,
                                                                  std::make_shared<opset10::Concat>(weights, 0),
                                                                  Strides{1, 1},
                                                                  CoordinateDiff{0, 0},
                                                                  CoordinateDiff{0, 0},
                                                                  Strides{1, 1});
    return std::make_shared<Model>(conv, ParameterVector{data});
}

class ConvToGroupConvFusionTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvolutionToGroupConvolutionFusion>();
    }
};

}  // namespace

// -3 is the channel axis of a 4D tensor.
TEST_F(ConvToGroupConvFusionTest, ConcatNegativeChannelAxis) {
    model = getModel(Shape{2, 10, 14, 14}, 5, {}, {0, 1, 2, 3, 4}, -3);
    model_ref = getModelRef(Shape{2, 10, 14, 14}, 5);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

// A length of -1 takes the remaining size, here 2 like the other lengths.
TEST_F(ConvToGroupConvFusionTest, VariadicSplitInferredLength) {
    model = getModel(Shape{2, 10, 14, 14}, 5, {2, 2, -1, 2, 2}, {0, 1, 2, 3, 4}, 1);
    model_ref = getModelRef(Shape{2, 10, 14, 14}, 5);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

namespace {

struct NegativeConvToGroupConvFusionParams {
    std::string name;
    Shape input_shape;
    size_t num_splits;
    std::vector<size_t> conv_inputs;
    int64_t concat_axis;
};

class NegativeConvToGroupConvFusionTest : public WithParamInterface<NegativeConvToGroupConvFusionParams>,
                                          public ConvToGroupConvFusionTest {
public:
    static std::string getTestCaseName(const TestParamInfo<NegativeConvToGroupConvFusionParams>& info) {
        return info.param.name;
    }
};

}  // namespace

TEST_P(NegativeConvToGroupConvFusionTest, NotFused) {
    const auto& p = GetParam();
    model = getModel(p.input_shape, p.num_splits, {}, p.conv_inputs, p.concat_axis);
}

INSTANTIATE_TEST_SUITE_P(
    ConvToGroupConvFusion,
    NegativeConvToGroupConvFusionTest,
    Values(
        // GroupConvolution stacks the groups along the channel axis, so fusing a Concat
        // on axis 0 would turn its [4,3,4,4] output into [1,12,4,4].
        NegativeConvToGroupConvFusionParams{"ConcatAxis0", Shape{1, 8, 4, 4}, 4, {0, 1, 2, 3}, 0},
        // Group i of a GroupConvolution reads the i-th channel slice, so Convolution i
        // has to consume Split output i.
        NegativeConvToGroupConvFusionParams{"SplitOutputsReordered", Shape{2, 10, 14, 14}, 2, {1, 0}, 1},
        // GroupConvolution consumes the whole Split input, so every Split output has to
        // go through a Convolution of the Concat.
        NegativeConvToGroupConvFusionParams{"NotAllSplitOutputsUsed", Shape{2, 9, 14, 14}, 3, {0, 1}, 1}),
    NegativeConvToGroupConvFusionTest::getTestCaseName);

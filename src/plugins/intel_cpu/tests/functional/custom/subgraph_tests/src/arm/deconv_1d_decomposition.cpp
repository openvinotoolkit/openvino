// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/arm_isa_support.h"

namespace ov::test {
namespace {

using ov::op::PadType;

constexpr size_t channels = 3;
constexpr int64_t noOutputShape = -1;
constexpr int64_t maxLength = int64_t{1} << 30;  // output lengths from here on are rejected
constexpr int64_t two32 = int64_t{1} << 32;      // wraps to 0 in i32

struct DeconvCase {
    std::string name;
    size_t kernel;
    size_t stride;
    ptrdiff_t padBegin;
    ptrdiff_t padEnd;
    size_t dilation;
    PadType autoPad;
    int64_t outputSize;  // value of a constant output_shape
    // if not empty, output_shape is a model input with these values, one per input shape
    std::vector<int64_t> runtimeOutputSizes = {};
    size_t outputChannels = channels;
    // the length of the output_shape input is unknown until inference
    bool dynamicOutputShapeLength = false;
    // if set, the model converts output_shape to this type first
    ov::element::Type outputShapeCast = ov::element::dynamic;
};

enum class Bias {
    NONE,
    ADD,   // [1, C, 1], stays a separate Add
    FUSED  // [1, C, 1, 1] on the unsqueezed output, fused into the Convolution when snippets are off
};

using Deconv1DParams = std::tuple<DeconvCase, ov::element::Type, InputShape, Bias>;

bool isStatic(const InputShape& shape) {
    return shape.first.rank() == 0;
}

// 1D ConvolutionBackpropData is lowered to a Convolution by Deconv1DDecomposition on ARM.
// Inputs, weights and biases are small integers, so the results are exact in both f32 and f16.
class Deconv1DDecompositionCPUTest : public ::testing::WithParamInterface<Deconv1DParams>,
                                     virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<Deconv1DParams>& obj) {
        const auto& [c, precision, inputShape, bias] = obj.param;
        static const char* biasNames[] = {"none", "add", "fused"};
        std::ostringstream result;
        result << c.name << "_" << precision;
        if (isStatic(inputShape)) {
            result << "_static";
        } else {
            result << (inputShape.first[1].is_dynamic() ? "_dynamic_channels" : "_dynamic");
            const auto& length = inputShape.first[2];
            if (length.is_dynamic() && length.get_interval().has_upper_bound()) {
                result << "_bounded";
            }
        }
        result << "_bias=" << biasNames[static_cast<int>(bias)];
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [c, precision, inputShape, bias] = GetParam();
        if (precision == ov::element::f16 && !ov::with_cpu_neon_fp16()) {
            GTEST_SKIP() << "f16 is not supported";
        }

        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(precision));
        if (bias == Bias::FUSED) {
            // on ARM snippets would take the Add before the bias fusion runs
            configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        }
        abs_threshold = 0;
        rel_threshold = 0;

        std::vector<InputShape> shapes{inputShape};
        if (!c.runtimeOutputSizes.empty()) {
            shapes.push_back(c.dynamicOutputShapeLength ? InputShape{{-1}, {{1}}} : InputShape{{}, {{1}}});
        }
        init_input_shapes(shapes);

        function = c.runtimeOutputSizes.empty() ? makeModel(c.outputSize) : makeModel(noOutputShape, true);
    }

    std::shared_ptr<ov::Model> makeModel(int64_t outputSize, bool outputShapeIsInput = false) const {
        const auto& [c, precision, inputShape, bias] = GetParam();
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0])};
        // the reference model's inputs are matched by name
        params[0]->set_friendly_name("data");

        std::vector<float> weightValues(channels * c.outputChannels * c.kernel);
        for (size_t i = 0; i < weightValues.size(); ++i) {
            weightValues[i] = static_cast<float>(static_cast<int>((i * 3 + i / 5) % 5) - 2);
        }
        auto weights = ov::op::v0::Constant::create(ov::element::f32,
                                                    ov::Shape{channels, c.outputChannels, c.kernel},
                                                    weightValues);

        const ov::Strides strides{c.stride};
        const ov::Strides dilations{c.dilation};
        const ov::CoordinateDiff padsBegin{c.padBegin};
        const ov::CoordinateDiff padsEnd{c.padEnd};

        ov::Output<ov::Node> output;
        if (outputSize != noOutputShape || outputShapeIsInput) {
            ov::Output<ov::Node> outputShape;
            if (!outputShapeIsInput) {
                outputShape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {outputSize});
            } else {
                const ov::PartialShape shape{c.dynamicOutputShapeLength ? ov::Dimension::dynamic() : ov::Dimension(1)};
                params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i64, shape));
                outputShape = params.back();
            }
            if (c.outputShapeCast.is_static()) {
                outputShape = std::make_shared<ov::op::v0::Convert>(outputShape, c.outputShapeCast);
            }
            output = std::make_shared<ov::op::v1::ConvolutionBackpropData>(params[0],
                                                                           weights,
                                                                           outputShape,
                                                                           strides,
                                                                           padsBegin,
                                                                           padsEnd,
                                                                           dilations,
                                                                           c.autoPad);
        } else {
            output = std::make_shared<ov::op::v1::ConvolutionBackpropData>(params[0],
                                                                           weights,
                                                                           strides,
                                                                           padsBegin,
                                                                           padsEnd,
                                                                           dilations,
                                                                           c.autoPad);
        }

        output.get_node()->set_friendly_name("deconv");

        if (bias != Bias::NONE) {
            ov::Shape biasShape{1, channels, 1};
            if (bias == Bias::FUSED) {
                output = std::make_shared<ov::op::v0::Unsqueeze>(
                    output,
                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3}));
                biasShape.push_back(1);
            }
            auto add = std::make_shared<ov::op::v1::Add>(
                output,
                ov::op::v0::Constant::create(ov::element::f32, biasShape, {1.f, -2.f, 3.f}));
            add->set_friendly_name("bias_add");
            output = add;
        }

        return std::make_shared<ov::Model>(ov::OutputVector{output}, params, "Deconv1DDecomposition");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        inputs.insert({params[0],
                       ov::test::utils::create_and_fill_tensor(params[0]->get_element_type(),
                                                               targetInputStaticShapes[0],
                                                               ov::test::utils::InputGenerateData(-2, 5, 1))});
        if (params.size() > 1) {
            ov::Tensor outputShape(ov::element::i64, targetInputStaticShapes[1]);
            const auto shapeIndex =
                std::find(targetStaticShapes.begin(), targetStaticShapes.end(), targetInputStaticShapes) -
                targetStaticShapes.begin();
            const auto outputSize = std::get<0>(GetParam()).runtimeOutputSizes.at(shapeIndex);
            outputShape.data<int64_t>()[0] = outputSize;
            inputs.insert({params[1], outputShape});
            // the reference implementation needs to know output_shape to evaluate the model
            // only valid lengths are compared with the reference, core works out the ones from a cast
            const bool isCast = std::get<0>(GetParam()).outputShapeCast.is_static();
            if (isCast || (outputSize >= 0 && outputSize < maxLength)) {
                functionRefs = makeModel(outputSize);
            }
        }
    }

    std::vector<ov::Tensor> calculate_refs() override {
        auto model = (functionRefs ? functionRefs : function)->clone();
        model->reshape(std::map<size_t, ov::PartialShape>{{0, inputs.at(function->get_parameters()[0]).get_shape()}});
        const auto outputShape = model->get_output_shape(0);
        if (ov::shape_size(outputShape) == 0) {
            // there are no values to compare, and the reference kernel writes out of bounds for output_shape 0
            return {ov::Tensor(ov::element::f32, outputShape)};
        }
        return SubgraphBaseTest::calculate_refs();
    }

    void checkRuntimeGraph() {
        const auto& [c, precision, inputShape, bias] = GetParam();
        CheckNumberOfNodesWithType(compiledModel, "Convolution", 1);
        CheckNumberOfNodesWithType(compiledModel, "Deconvolution", 0);

        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1);
        const auto& rtInfo = convolutions[0]->get_rt_info();
        const auto implType = rtInfo.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        // With SVE, ACL leaves convolutions this small to oneDNN's SVE kernels, which don't run dynamic f16.
        // A runtime output_shape makes the Convolution input dynamic too.
        const bool dynamicConvolution = !isStatic(inputShape) || !c.runtimeOutputSizes.empty();
        if (!(precision == ov::element::f16 && dynamicConvolution && ov::intel_cpu::hasOneDnnSveSupport())) {
            EXPECT_EQ(implType.find("ref"), std::string::npos) << implType;
        }
        if (bias == Bias::FUSED && isStatic(inputShape)) {
            const auto originalNames = rtInfo.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
            EXPECT_NE(originalNames.find("bias_add"), std::string::npos) << originalNames;
        }
    }
};

TEST_P(Deconv1DDecompositionCPUTest, CompareWithRefs) {
    run();
    if (HasFailure() || IsSkipped()) {
        return;
    }
    checkRuntimeGraph();
}

// output_shape of a 1D deconvolution has to have exactly one element
class Deconv1DDecompositionOutputShapeLengthCPUTest : public Deconv1DDecompositionCPUTest {};

TEST_P(Deconv1DDecompositionOutputShapeLengthCPUTest, RejectsWrongLength) {
    compile_model();
    generate_inputs(targetStaticShapes[0]);
    ASSERT_NO_THROW(infer());
    for (const size_t length : {0, 2}) {
        ov::Tensor outputShape(ov::element::i64, ov::Shape{length});
        std::fill_n(outputShape.data<int64_t>(), length, std::get<0>(GetParam()).runtimeOutputSizes.front());
        inputs[function->get_parameters()[1]] = outputShape;
        EXPECT_THROW(infer(), ov::Exception) << "output_shape of length " << length;
    }
}

// an output_shape that is negative or too large, as the deconvolution gets it, fails with a message that names both
class Deconv1DDecompositionOutputShapeRangeCPUTest : public Deconv1DDecompositionCPUTest {};

TEST_P(Deconv1DDecompositionOutputShapeRangeCPUTest, FailsTheRangeCheck) {
    if (std::get<0>(GetParam()).runtimeOutputSizes.empty()) {
        OV_EXPECT_THROW_HAS_SUBSTRING(compile_model(),
                                      ov::Exception,
                                      "output_shape of deconv is outside [0, " + std::to_string(maxLength) + ")");
        return;
    }
    compile_model();
    for (const auto& shapes : targetStaticShapes) {
        generate_inputs(shapes);
        OV_EXPECT_THROW(infer(),
                        ov::Exception,
                        ::testing::AllOf(::testing::HasSubstr("'deconv/output_shape_range_check'"),
                                         ::testing::HasSubstr("not in range")));
    }
}

// The largest valid lengths. The batch is empty, so that the output takes no memory. output_shape is a dimension of the
// second input: core knows then that the output length isn't 0, and the pass doesn't add nodes of that length.
class Deconv1DDecompositionMaxOutputShapeCPUTest
    : public ::testing::WithParamInterface<std::tuple<ov::element::Type, ov::Dimension>>,
      virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(
        const ::testing::TestParamInfo<std::tuple<ov::element::Type, ov::Dimension>>& obj) {
        const auto& [precision, length] = obj.param;
        return precision.to_string() + (length.is_static() ? "_static" : "_dynamic");
    }

protected:
    void SetUp() override {
        const auto& [precision, length] = GetParam();
        if (precision == ov::element::f16 && !ov::with_cpu_neon_fp16()) {
            GTEST_SKIP() << "f16 is not supported";
        }
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(precision));

        const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, length});
        const auto sized =
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{ov::Dimension(1, -1), 0});
        const auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        const auto outputShape =
            std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(sized), zero, zero);
        const auto weights = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 3}, {1.f, 2.f, 3.f});
        const auto deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(data,
                                                                                  weights,
                                                                                  outputShape,
                                                                                  ov::Strides{2},
                                                                                  ov::CoordinateDiff{0},
                                                                                  ov::CoordinateDiff{0},
                                                                                  ov::Strides{1});
        deconv->set_friendly_name("deconv");
        function = std::make_shared<ov::Model>(ov::OutputVector{deconv}, ov::ParameterVector{data, sized});
    }

    void inferWithOutputShape(int64_t outputSize) {
        inferRequest.set_input_tensor(0, ov::Tensor(ov::element::f32, {0, 1, 4}));
        inferRequest.set_input_tensor(1, ov::Tensor(ov::element::f32, {static_cast<size_t>(outputSize), 0}));
        inferRequest.infer();
    }
};

TEST_P(Deconv1DDecompositionMaxOutputShapeCPUTest, ChecksTheLimitExactly) {
    compile_model();
    CheckNumberOfNodesWithType(compiledModel, "Deconvolution", 0);
    inferRequest = compiledModel.create_infer_request();
    const std::vector<int64_t> validSizes = {
        maxLength - 33,
#ifndef OPENVINO_ARCH_ARM  // 32-bit ARM calculates the check in f32, where the last 32 lengths round up to maxLength
        maxLength - 32,
        maxLength - 1,
#endif
    };
    for (const auto outputSize : validSizes) {
        ASSERT_NO_THROW(inferWithOutputShape(outputSize)) << outputSize;
        EXPECT_EQ(inferRequest.get_output_tensor().get_shape(), ov::Shape({0, 1, static_cast<size_t>(outputSize)}));
    }
    for (const int64_t outputSize : {maxLength, maxLength + 1, int64_t{INT32_MAX}}) {
        OV_EXPECT_THROW(inferWithOutputShape(outputSize),
                        ov::Exception,
                        ::testing::HasSubstr("'deconv/output_shape_range_check'"));
    }
}

// pads that make the output length negative, or that don't fit in i32
class Deconv1DDecompositionInvalidPadsCPUTest : public Deconv1DDecompositionCPUTest {};

TEST_P(Deconv1DDecompositionInvalidPadsCPUTest, Fails) {
    const auto& [c, precision, inputShape, bias] = GetParam();
    if (isStatic(inputShape)) {
        EXPECT_THROW(compile_model(), ov::Exception);
        return;
    }
    compile_model();
    for (const auto& shapes : targetStaticShapes) {
        generate_inputs(shapes);
        EXPECT_THROW(infer(), ov::Exception) << shapes[0];
    }
    // with small pads the same compiled model still works for a long enough input
    if (c.padBegin < 8) {
        generate_inputs({{1, channels, 8}});
        validate();
    }
}

const InputShape staticLength = {{}, {{1, channels, 4}}};
const InputShape dynamicLength = {{1, channels, -1}, {{1, channels, 4}, {1, channels, 6}}};
const InputShape dynamicChannels = {{1, -1, 4}, {{1, channels, 4}}};
const InputShape boundedLength = {{2, channels, ov::Dimension(3, 8)}, {{2, channels, 4}, {2, channels, 6}}};
const InputShape unboundedLength = {{2, channels, -1}, {{2, channels, 4}, {2, channels, 6}}};

// name, kernel, stride, pads_begin, pads_end, dilation, auto_pad, output_shape
const std::vector<DeconvCase> cases = {
    {"output_shape_larger_by_1", 3, 2, 0, 0, 1, PadType::EXPLICIT, 10},
    {"output_shape_larger_by_3", 3, 2, 0, 0, 1, PadType::EXPLICIT, 12},
    {"output_shape_smaller_by_1", 3, 2, 0, 0, 1, PadType::EXPLICIT, 8},
    {"output_shape_smaller_by_2", 3, 2, 0, 0, 1, PadType::EXPLICIT, 7},
    {"dilation_2", 3, 2, 0, 0, 2, PadType::EXPLICIT, noOutputShape},
    {"dilation_2_output_shape", 3, 2, 0, 0, 2, PadType::EXPLICIT, 9},
    {"same_upper_output_shape", 3, 2, 0, 0, 1, PadType::SAME_UPPER, 8},
    {"same_lower_output_shape", 3, 2, 0, 0, 1, PadType::SAME_LOWER, 8},
    {"valid_output_shape", 3, 2, 0, 0, 1, PadType::VALID, 7},
    {"pad_begin_larger_than_kernel", 2, 2, 2, 0, 1, PadType::EXPLICIT, noOutputShape},
    {"pad_end_larger_than_kernel", 2, 2, 0, 2, 1, PadType::EXPLICIT, noOutputShape},
    {"pad_begin_larger_than_dilated_kernel", 2, 2, 3, 0, 2, PadType::EXPLICIT, noOutputShape},
    // the whole output lies past the data, so it is all zeros
    {"pad_begin_past_the_output", 3, 2, 12, 0, 1, PadType::EXPLICIT, 5},
    {"negative_pad_begin_past_the_input", 3, 2, -10, 12, 1, PadType::EXPLICIT, noOutputShape},
    {"same_upper", 3, 2, 0, 0, 1, PadType::SAME_UPPER, noOutputShape},
    {"same_lower", 3, 2, 0, 0, 1, PadType::SAME_LOWER, noOutputShape},
};

const std::vector<DeconvCase> nonConstOutputShapeCases = {
    {"non_const_output_shape_7", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {7, 7}},
    {"non_const_output_shape_8", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {8, 8}},
    {"non_const_output_shape_10", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {10, 10}},
    {"non_const_output_shape_12", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {12, 12}},
};

// 9 and 13 are the natural output lengths for input lengths 4 and 6, 10 and 11 are not
const std::vector<DeconvCase> nonConstOutputShapeDynamicCases = {
    {"non_const_output_shape_9_13", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {9, 13}, 5},
    {"non_const_output_shape_10_11", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {10, 11}, 5},
};

const std::vector<DeconvCase> emptyOutputCases = {
    {"output_shape_zero", 3, 2, 0, 0, 1, PadType::EXPLICIT, 0},
    {"same_upper_output_shape_zero", 3, 2, 0, 0, 1, PadType::SAME_UPPER, 0},
    {"same_lower_output_shape_zero", 3, 2, 0, 0, 1, PadType::SAME_LOWER, 0},
    // empty for input length 4, not for input length 6
    {"empty_output_from_pads", 3, 2, 4, 5, 1, PadType::EXPLICIT, noOutputShape},
    {"empty_output_from_pads_stride_1", 3, 1, 3, 3, 1, PadType::EXPLICIT, noOutputShape},
};

// all of these are 9 after the cast
const std::vector<DeconvCase> castOutputShapeCases = {
    {"cast_to_i32",
     3,
     2,
     0,
     0,
     1,
     PadType::EXPLICIT,
     noOutputShape,
     {two32 + 9, 9 - two32},
     channels,
     false,
     element::i32},
    {"cast_to_u8", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {-247, 265}, channels, false, element::u8},
    {"constant_cast_to_i32", 3, 2, 0, 0, 1, PadType::EXPLICIT, two32 + 9, {}, channels, false, element::i32},
};

const DeconvCase dynamicOutputShapeLengthCase =
    {"dynamic_output_shape_length", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {10, 11}, channels, true};

const std::vector<DeconvCase> outOfRangeOutputShapeCases = {
    {"negative_output_shape", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {-3, -3}},
    {"output_shape_minus_1", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {-1, -1}},
    {"output_shape_int32_min", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {INT32_MIN, INT32_MIN}},
    {"output_shape_max_length", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {maxLength, maxLength}},
    {"output_shape_int32_max", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {INT32_MAX, INT32_MAX}},
    {"output_shape_2_31", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {two32 / 2, two32 / 2}},
    {"constant_output_shape_2_32_plus_9", 3, 2, 0, 0, 1, PadType::EXPLICIT, two32 + 9},
    {"constant_output_shape_max_length", 3, 2, 0, 0, 1, PadType::EXPLICIT, maxLength},
};

const InputShape tooShortLength = {{1, channels, -1}, {{1, channels, 4}, {1, channels, 5}}};
const std::vector<DeconvCase> invalidPadsCases = {
    // input lengths 4 and 5 give output lengths -3 and -1 with these pads
    {"negative_length", 3, 2, 6, 6, 1, PadType::EXPLICIT, noOutputShape},
#ifndef OPENVINO_ARCH_ARM  // pads can't hold 2^32 on 32-bit ARM
    {"pad_begin_2_32", 3, 2, two32, 0, 1, PadType::EXPLICIT, noOutputShape},
#endif
};

const auto precisions = ::testing::Values(ov::element::f32, ov::element::f16);
const auto biases = ::testing::Values(Bias::NONE, Bias::ADD, Bias::FUSED);

INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(::testing::ValuesIn(cases), precisions, ::testing::Values(staticLength, dynamicLength), biases),
    Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition_Valid,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(::testing::Values(DeconvCase{"valid", 3, 2, 0, 0, 1, PadType::VALID, noOutputShape}),
                       precisions,
                       ::testing::Values(dynamicLength),
                       biases),
    Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition_DynamicChannels,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(
        ::testing::Values(DeconvCase{"no_output_shape", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape}),
        precisions,
        ::testing::Values(dynamicChannels),
        ::testing::Values(Bias::NONE)),
    Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_NonConstOutputShape,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::ValuesIn(nonConstOutputShapeCases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_NonConstOutputShapeDynamic,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::ValuesIn(nonConstOutputShapeDynamicCases),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(boundedLength, unboundedLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_CastOutputShape,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::ValuesIn(castOutputShapeCases),
                                            precisions,
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

// no fused bias here: the output is sliced, so there is nothing to fuse it into
INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_EmptyOutput,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::ValuesIn(emptyOutputCases),
                                            precisions,
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE, Bias::ADD)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

// the same compiled model has to return an empty output and then a regular one
INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition_EmptyOutputNonConst,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(
        ::testing::Values(
            DeconvCase{"non_const_output_shape_zero", 3, 2, 0, 0, 1, PadType::EXPLICIT, noOutputShape, {0, 9}}),
        precisions,
        ::testing::Values(staticLength, dynamicLength),
        ::testing::Values(Bias::NONE)),
    Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_DynamicOutputShapeLength,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::Values(dynamicOutputShapeLengthCase),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition,
                         Deconv1DDecompositionOutputShapeLengthCPUTest,
                         ::testing::Combine(::testing::Values(dynamicOutputShapeLengthCase),
                                            precisions,
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_Pads,
                         Deconv1DDecompositionInvalidPadsCPUTest,
                         ::testing::Combine(::testing::ValuesIn(invalidPadsCases),
                                            precisions,
                                            ::testing::Values(staticLength, tooShortLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_OutOfRange,
                         Deconv1DDecompositionOutputShapeRangeCPUTest,
                         ::testing::Combine(::testing::ValuesIn(outOfRangeOutputShapeCases),
                                            precisions,
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition,
                         Deconv1DDecompositionMaxOutputShapeCPUTest,
                         ::testing::Combine(precisions, ::testing::Values(ov::Dimension(4), ov::Dimension(-1))),
                         Deconv1DDecompositionMaxOutputShapeCPUTest::getTestCaseName);

// a large runtime output_shape is still valid, also with f16
INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_LargeOutputShape,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::Values(DeconvCase{"non_const_output_shape_70000",
                                                                         3,
                                                                         2,
                                                                         0,
                                                                         0,
                                                                         1,
                                                                         PadType::EXPLICIT,
                                                                         noOutputShape,
                                                                         {70000, 70000}}),
                                            precisions,
                                            ::testing::Values(staticLength, dynamicLength),
                                            ::testing::Values(Bias::NONE)),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test

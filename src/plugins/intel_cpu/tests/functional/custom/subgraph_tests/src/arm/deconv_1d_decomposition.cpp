// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "internal_properties.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {
namespace {

using ov::op::PadType;

constexpr size_t channels = 3;

struct DeconvCase {
    std::string name;
    size_t kernel;
    size_t stride;
    ptrdiff_t padBegin;
    ptrdiff_t padEnd;
    size_t dilation;
    PadType autoPad;
    int64_t outputSize;  // 0: no output_shape input
    bool constOutputShape = true;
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
        if (!c.constOutputShape) {
            shapes.push_back({{}, {{1}}});
        }
        init_input_shapes(shapes);

        function = makeModel(c.constOutputShape);
        if (!c.constOutputShape) {
            // the reference implementation needs to know output_shape to evaluate the model
            functionRefs = makeModel(true);
        }
    }

    std::shared_ptr<ov::Model> makeModel(bool constOutputShape) const {
        const auto& [c, precision, inputShape, bias] = GetParam();
        ov::ParameterVector params{std::make_shared<ov::opset13::Parameter>(ov::element::f32, inputDynamicShapes[0])};
        // the reference model's inputs are matched by name
        params[0]->set_friendly_name("data");

        std::vector<float> weightValues(channels * channels * c.kernel);
        for (size_t i = 0; i < weightValues.size(); ++i) {
            weightValues[i] = static_cast<float>(static_cast<int>((i * 3 + i / 5) % 5) - 2);
        }
        auto weights =
            ov::opset13::Constant::create(ov::element::f32, ov::Shape{channels, channels, c.kernel}, weightValues);

        const ov::Strides strides{c.stride};
        const ov::Strides dilations{c.dilation};
        const ov::CoordinateDiff padsBegin{c.padBegin};
        const ov::CoordinateDiff padsEnd{c.padEnd};

        ov::Output<ov::Node> output;
        if (c.outputSize != 0) {
            ov::Output<ov::Node> outputShape;
            if (constOutputShape) {
                outputShape = ov::opset13::Constant::create(ov::element::i64, ov::Shape{1}, {c.outputSize});
            } else {
                params.push_back(std::make_shared<ov::opset13::Parameter>(ov::element::i64, ov::Shape{1}));
                outputShape = params.back();
            }
            output = std::make_shared<ov::opset13::ConvolutionBackpropData>(params[0],
                                                                            weights,
                                                                            outputShape,
                                                                            strides,
                                                                            padsBegin,
                                                                            padsEnd,
                                                                            dilations,
                                                                            c.autoPad);
        } else {
            output = std::make_shared<ov::opset13::ConvolutionBackpropData>(params[0],
                                                                            weights,
                                                                            strides,
                                                                            padsBegin,
                                                                            padsEnd,
                                                                            dilations,
                                                                            c.autoPad);
        }

        if (bias != Bias::NONE) {
            ov::Shape biasShape{1, channels, 1};
            if (bias == Bias::FUSED) {
                output = std::make_shared<ov::opset13::Unsqueeze>(
                    output,
                    ov::opset13::Constant::create(ov::element::i64, ov::Shape{1}, {3}));
                biasShape.push_back(1);
            }
            auto add = std::make_shared<ov::opset13::Add>(
                output,
                ov::opset13::Constant::create(ov::element::f32, biasShape, {1.f, -2.f, 3.f}));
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
            outputShape.data<int64_t>()[0] = std::get<0>(GetParam()).outputSize;
            inputs.insert({params[1], outputShape});
        }
    }

    void checkRuntimeGraph() {
        const auto& [c, precision, inputShape, bias] = GetParam();
        // a non-constant output_shape with a dynamic input is the only case left to the Deconvolution node
        const bool decomposed = c.constOutputShape || isStatic(inputShape);
        CheckNumberOfNodesWithType(compiledModel, "Convolution", decomposed ? 1 : 0);
        CheckNumberOfNodesWithType(compiledModel, "Deconvolution", decomposed ? 0 : 1);
        if (!decomposed) {
            return;
        }

        const auto convolutions = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1);
        const auto& rtInfo = convolutions[0]->get_rt_info();
        const auto implType = rtInfo.at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        EXPECT_EQ(implType.find("ref"), std::string::npos) << implType;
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

const InputShape staticLength = {{}, {{1, channels, 4}}};
const InputShape dynamicLength = {{1, channels, -1}, {{1, channels, 4}, {1, channels, 6}}};
const InputShape dynamicChannels = {{1, -1, 4}, {{1, channels, 4}}};

// name, kernel, stride, pads_begin, pads_end, dilation, auto_pad, output_shape
const std::vector<DeconvCase> cases = {
    {"output_shape_larger_by_1", 3, 2, 0, 0, 1, PadType::EXPLICIT, 10},
    {"output_shape_larger_by_3", 3, 2, 0, 0, 1, PadType::EXPLICIT, 12},
    {"output_shape_smaller_by_1", 3, 2, 0, 0, 1, PadType::EXPLICIT, 8},
    {"output_shape_smaller_by_2", 3, 2, 0, 0, 1, PadType::EXPLICIT, 7},
    {"dilation_2", 3, 2, 0, 0, 2, PadType::EXPLICIT, 0},
    {"dilation_2_output_shape", 3, 2, 0, 0, 2, PadType::EXPLICIT, 9},
    {"same_upper_output_shape", 3, 2, 0, 0, 1, PadType::SAME_UPPER, 8},
    {"same_lower_output_shape", 3, 2, 0, 0, 1, PadType::SAME_LOWER, 8},
    {"valid_output_shape", 3, 2, 0, 0, 1, PadType::VALID, 7},
    {"pad_begin_larger_than_kernel", 2, 2, 2, 0, 1, PadType::EXPLICIT, 0},
    {"pad_end_larger_than_kernel", 2, 2, 0, 2, 1, PadType::EXPLICIT, 0},
    {"pad_begin_larger_than_dilated_kernel", 2, 2, 3, 0, 2, PadType::EXPLICIT, 0},
    {"same_upper", 3, 2, 0, 0, 1, PadType::SAME_UPPER, 0},
    {"same_lower", 3, 2, 0, 0, 1, PadType::SAME_LOWER, 0},
};

const std::vector<DeconvCase> nonConstOutputShapeCases = {
    {"non_const_output_shape_7", 3, 2, 0, 0, 1, PadType::EXPLICIT, 7, false},
    {"non_const_output_shape_8", 3, 2, 0, 0, 1, PadType::EXPLICIT, 8, false},
    {"non_const_output_shape_10", 3, 2, 0, 0, 1, PadType::EXPLICIT, 10, false},
    {"non_const_output_shape_12", 3, 2, 0, 0, 1, PadType::EXPLICIT, 12, false},
};

const auto precisions = ::testing::Values(ov::element::f32, ov::element::f16);
const auto biases = ::testing::Values(Bias::NONE, Bias::ADD, Bias::FUSED);

INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(::testing::ValuesIn(cases), precisions, ::testing::Values(staticLength, dynamicLength), biases),
    Deconv1DDecompositionCPUTest::getTestCaseName);

// static VALID was already right, only the dynamic path was broken
INSTANTIATE_TEST_SUITE_P(smoke_Deconv1DDecomposition_Valid,
                         Deconv1DDecompositionCPUTest,
                         ::testing::Combine(::testing::Values(DeconvCase{"valid", 3, 2, 0, 0, 1, PadType::VALID, 0}),
                                            precisions,
                                            ::testing::Values(dynamicLength),
                                            biases),
                         Deconv1DDecompositionCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_Deconv1DDecomposition_DynamicChannels,
    Deconv1DDecompositionCPUTest,
    ::testing::Combine(::testing::Values(DeconvCase{"no_output_shape", 3, 2, 0, 0, 1, PadType::EXPLICIT, 0}),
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

}  // namespace
}  // namespace test
}  // namespace ov

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "openvino/op/lrn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
using LRNParams = std::tuple<
    ElementType,           // data precision
    InputShape,            // data shape
    double,                // alpha
    double,                // beta
    double,                // bias
    size_t,                // size
    std::vector<int64_t>>; // axes to reduction

class LRNLayerCPUTest : public testing::WithParamInterface<LRNParams>, public ov::test::SubgraphBaseTest, public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<LRNParams>& obj) {
        const auto& [inputPrecision, inputShapes, alpha, beta, bias, size, axes] = obj.param;
        std::ostringstream result;
        result << inputPrecision << "_" << "IS=" << ov::test::utils::partialShape2str({ inputShapes.first }) << "_" << "TS=(";
        for (const auto& shape : inputShapes.second) {
            result << ov::test::utils::vec2str(shape) << "_";
        }

        result << ")_alpha=" << alpha << "_beta=" << beta << "_bias=" << bias << "_size=" << size << "_axes=" << ov::test::utils::vec2str(axes);
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [inputPrecision, inputShapes, alpha, beta, bias, size, axes] = this->GetParam();
        init_input_shapes({ inputShapes });
        selectedType = makeSelectedTypeStr("ref_any", inputPrecision);

        ov::ParameterVector params;
        for (auto&& shape : inputDynamicShapes) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(inputPrecision, shape));
        }
        auto axesNode = ov::op::v0::Constant::create(ov::element::i32, { axes.size() }, axes);
        auto lrn = std::make_shared<ov::op::v0::LRN>(params[0], axesNode, alpha, beta, bias, size);
        function = create_ov_model(inputPrecision, params, lrn, "LRN");
        if (inputPrecision == ov::element::f32) {
            abs_threshold = 5e-3;
        }
    }
};

TEST_P(LRNLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "LRN");
}

TEST(LRNLayerCPURegression, PreservesDistinctFractionalBiases) {
    const ov::Shape shape{1, 3, 1, 1};
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    constexpr std::array<double, 3> biases{0.25, 0.75, 1.0};
    constexpr double alpha = 0.01;
    constexpr double beta = 0.5;
    constexpr size_t window = 3;
    ov::OutputVector outputs;
    for (const auto value : biases) {
        outputs.push_back(std::make_shared<ov::op::v0::LRN>(input, axes, alpha, beta, value, window));
    }
    const auto model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    const auto compiled = ov::Core().compile_model(model,
                                                  ov::test::utils::DEVICE_CPU,
                                                  ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    constexpr std::array<float, 3> values{1.0F, 1.0F, 1.0F};
    auto input_tensor = request.get_input_tensor();
    std::copy(values.begin(), values.end(), input_tensor.data<float>());
    request.infer();

    for (size_t output_index = 0; output_index < biases.size(); ++output_index) {
        const auto result = request.get_output_tensor(output_index);
        const auto* data = result.data<const float>();
        for (size_t channel = 0; channel < values.size(); ++channel) {
            const auto window_sum = channel == 1 ? 3.0 : 2.0;
            const auto expected = values[channel] / std::pow(biases[output_index] + alpha * window_sum / window, beta);
            EXPECT_NEAR(data[channel], expected, 1e-5) << "bias=" << biases[output_index] << ", channel=" << channel;
        }
    }
}

const std::vector<ElementType> inputPrecisions = {
    ov::element::f32,
};

const std::vector<std::vector<std::int64_t>> axes = {
    { 1 },
    { 2, 3 },
    { 3, 2 },
    { 1, 2, 3 }
};

const std::vector<double> alpha = { 9.9e-05 };
const std::vector<double> beta = { 2. };
const std::vector<double> bias = { 1. };
const std::vector<size_t> size = { 5ul };

const std::vector<InputShape> inputShapes = {
    InputShape{{}, {{10, 10, 3, 8}}},
    InputShape{
        // dynamic
        {-1, -1, -1, -1},
        // static
        {{15, 5, 7, 8}, {10, 10, 3, 8}, {1, 3, 5, 5}, {10, 10, 3, 8}}
    },
    InputShape{
        // dynamic
        {{1, 15}, {3, 10}, {3, 7}, {5, 8}},
        // static
        {{15, 5, 7, 8}, {10, 10, 3, 8}, {1, 3, 5, 5}, {10, 10, 3, 8}}
    },
    InputShape{
        // dynamic
        {{1, 15}, 3, 5, 5},
        // static
        {{2, 3, 5, 5}, {1, 3, 5, 5}, {3, 3, 5, 5}}
    },
};

const auto testCases = ::testing::Combine(
    ::testing::ValuesIn(inputPrecisions),
    ::testing::ValuesIn(inputShapes),
    ::testing::ValuesIn(alpha),
    ::testing::ValuesIn(beta),
    ::testing::ValuesIn(bias),
    ::testing::ValuesIn(size),
    ::testing::ValuesIn(axes)
);

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs, LRNLayerCPUTest, testCases, LRNLayerCPUTest::getTestCaseName);

}  // namespace test
}  // namespace ov

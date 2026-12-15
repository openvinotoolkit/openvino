// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "internal_properties.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

// INT8 MatMul whose per-output-channel scales are passed to oneDNN as weight scales. Their mask has to name the last
// weights dimension (N); scales that also vary along the batch or M stay a separate Multiply. Snippets are disabled on
// static shapes, where they would take the Multiply.

class MatMulInt8ScalesTestBase : virtual public SubgraphBaseTest {
protected:
    void configure() {
        targetDevice = utils::DEVICE_CPU;
        // Integer sums that cancel to 0 come out of the f32 reference as about 1e-6
        abs_threshold = 1e-4;
        configuration.insert(ov::hint::inference_precision(element::f32));
        if (inputDynamicShapes[0].is_static()) {
            configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        }
    }

    // Values in [0, 1] and [-1, 1] keep each pair of u8 x i8 products within int16, which CPUs without VNNI saturate
    static ov::Tensor makeInput(const ov::Shape& shape, bool isSigned) {
        return utils::create_and_fill_tensor(element::f32,
                                             shape,
                                             utils::InputGenerateData(isSigned ? -1 : 0, isSigned ? 2 : 1, 100));
    }

    // Fails if the MatMul falls back to f32, where the weight scales mask is not used and the test passes vacuously
    void checkInt8MatMul() {
        size_t matMulCount = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            const auto& rtInfo = node->get_rt_info();
            const auto layerType = rtInfo.at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (layerType != "MatMul" && layerType != "FullyConnected") {
                continue;
            }
            ++matMulCount;
            const auto runtimePrecision = rtInfo.at(ov::exec_model_info::RUNTIME_PRECISION).as<element::Type>();
            EXPECT_TRUE(runtimePrecision == element::u8 || runtimePrecision == element::i8)
                << layerType << " runs in " << runtimePrecision;
        }
        EXPECT_EQ(matMulCount, 1U);
    }
};

// FakeQuantize (u8) x FakeQuantize (i8) -> MatMul -> Multiply by a per-output-channel constant, which is fused into
// the MatMul as dequantization scales
using MatMulInt8WeiScalesParams = std::tuple<std::vector<InputShape>, bool>;

class MatMulInt8WeiScalesCPUTest : public testing::WithParamInterface<MatMulInt8WeiScalesParams>,
                                   public MatMulInt8ScalesTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulInt8WeiScalesParams>& obj) {
        const auto& [inputShapes, transposeB] = obj.param;
        std::ostringstream result;
        result << "IS=" << inputShapes[0] << "_" << inputShapes[1] << "_transposeB=" << transposeB;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [inputShapes, transposeB] = GetParam();
        init_input_shapes(inputShapes);
        configure();

        ParameterVector params{std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[0]),
                               std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[1])};
        const auto fqA = utils::make_fake_quantize(params[0], element::f32, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        const auto fqB =
            utils::make_fake_quantize(params[1], element::f32, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
        const auto matMul = std::make_shared<op::v0::MatMul>(fqA, fqB, false, transposeB);

        const auto& shapeB = inputDynamicShapes[1];
        const auto rank = shapeB.size();
        Shape scaleShape(rank, 1);
        scaleShape.back() = static_cast<size_t>(shapeB[transposeB ? rank - 2 : rank - 1].get_length());
        const auto multiply =
            std::make_shared<op::v1::Multiply>(matMul, utils::make_constant(element::f32, scaleShape));
        function = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(multiply)},
                                           params,
                                           "MatMulInt8WeiScales");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        inputs.insert({params[0], makeInput(targetInputStaticShapes[0], false)});
        inputs.insert({params[1], makeInput(targetInputStaticShapes[1], true)});
    }
};

TEST_P(MatMulInt8WeiScalesCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64)
    // ARM quantizes a MatMul only with constant weights: MatMulInt8BatchedWeightsScalesCPUTest covers it there
    checkInt8MatMul();
#endif
}

// FakeQuantize (u8) x batched int8 weights ([B, K, N], [B1, B2, K, N] or [B, N, K] with transpose_b) dequantized by a
// Multiply, optionally followed by a Multiply by output scales, or by Relu and a Multiply by a per-output-channel
// constant. Scalar and per-output-channel scales become weight scales of the oneDNN primitive; scales that vary along
// the batch or M ([2, 1, 1], [2, 1, 24], [1, 5, 1]) stay a separate Multiply. [B, K, N] weights against rank-4
// activations take a rank-4 mask, which ARM reaches only this way.
using MatMulInt8BatchedWeightsScalesParams = std::tuple<InputShape,
                                                        Shape,  // weights
                                                        bool,   // transpose_b
                                                        Shape,  // weight scales
                                                        Shape,  // scales of a Multiply after the MatMul, empty for none
                                                        bool>;  // Relu and a Multiply by a per-output-channel constant

class MatMulInt8BatchedWeightsScalesCPUTest : public testing::WithParamInterface<MatMulInt8BatchedWeightsScalesParams>,
                                              public MatMulInt8ScalesTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulInt8BatchedWeightsScalesParams>& obj) {
        const auto& [inputShape, weightsShape, transposeB, weightScaleShape, outputScaleShape, reluAndMultiply] =
            obj.param;
        std::ostringstream result;
        result << "IS=" << inputShape << "_weights=" << weightsShape << "_transposeB=" << transposeB
               << "_weightScales=" << weightScaleShape << "_outputScales=" << outputScaleShape
               << "_reluAndMultiply=" << reluAndMultiply;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [inputShape, weightsShape, transposeB, weightScaleShape, outputScaleShape, reluAndMultiply] =
            GetParam();
        init_input_shapes({inputShape});
        configure();

        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[0]);
        const auto fq = utils::make_fake_quantize(param, element::f32, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        const auto weights = std::make_shared<op::v1::Multiply>(
            std::make_shared<op::v0::Convert>(utils::make_constant(element::i8, weightsShape), element::f32),
            utils::make_constant(element::f32, weightScaleShape));
        std::shared_ptr<Node> output = std::make_shared<op::v0::MatMul>(fq, weights, false, transposeB);
        if (!outputScaleShape.empty()) {
            output = std::make_shared<op::v1::Multiply>(output, utils::make_constant(element::f32, outputScaleShape));
        }
        if (reluAndMultiply) {
            const auto rank = weightsShape.size();
            Shape outputScaleShape(rank, 1);
            outputScaleShape.back() = weightsShape[transposeB ? rank - 2 : rank - 1];
            output = std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::Relu>(output),
                                                        utils::make_constant(element::f32, outputScaleShape));
        }
        function = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(output)},
                                           ParameterVector{param},
                                           "MatMulInt8BatchedWeightsScales");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        inputs.insert({function->get_parameters()[0], makeInput(targetInputStaticShapes[0], false)});
    }
};

TEST_P(MatMulInt8BatchedWeightsScalesCPUTest, CompareWithRefs) {
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    // ARM quantizes a MatMul only with constant weights of rank 2 or 3 (the MatMulTransformation callback)
    if (std::get<1>(GetParam()).size() > 3) {
        GTEST_SKIP() << "MatMul with rank 4 weights runs in f32 on ARM";
    }
#endif
    run();
#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
    checkInt8MatMul();
#endif
}

namespace {

const std::vector<std::vector<InputShape>> matMulInputShapes = {
    {{{}, {{5, 16}}}, {{}, {{16, 24}}}},
    {{{}, {{2, 5, 16}}}, {{}, {{2, 16, 24}}}},
    {{{}, {{2, 5, 16}}}, {{}, {{1, 16, 24}}}},
    {{{}, {{1, 3, 5, 16}}}, {{}, {{1, 3, 16, 24}}}},
    {{{-1, -1, 16}, {{1, 5, 16}, {2, 3, 16}, {3, 5, 16}}}, {{-1, 16, 24}, {{1, 16, 24}, {2, 16, 24}, {3, 16, 24}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8WeiScales,
                         MatMulInt8WeiScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(matMulInputShapes), ::testing::Values(false)),
                         MatMulInt8WeiScalesCPUTest::getTestCaseName);

const std::vector<std::vector<InputShape>> matMulTransposedInputShapes = {
    {{{}, {{2, 5, 16}}}, {{}, {{2, 24, 16}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8WeiScalesTransposedB,
                         MatMulInt8WeiScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(matMulTransposedInputShapes), ::testing::Values(true)),
                         MatMulInt8WeiScalesCPUTest::getTestCaseName);

const std::vector<InputShape> batchedWeightsInputShapes = {
    {{}, {{2, 5, 16}}},
    {{2, -1, 16}, {{2, 5, 16}, {2, 7, 16}, {2, 5, 16}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScales,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(batchedWeightsInputShapes),
                                            ::testing::Values(Shape{2, 16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{1, 1, 24}, Shape{2, 1, 24}, Shape{2, 1, 1}),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScalesReluAndMultiply,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(batchedWeightsInputShapes),
                                            ::testing::Values(Shape{2, 16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{1, 1, 1}, Shape{2, 1, 24}),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(true)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScalesPerRow,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{2, 5, 16}}}),
                                            ::testing::Values(Shape{2, 16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(Shape{1, 5, 1}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

// [1, 1, 24] scales after a rank-2 MatMul broadcast its output to rank 3
INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8WeightsScalesHigherRank,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::Values(InputShape{{}, {{5, 16}}}),
                                            ::testing::Values(Shape{16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(Shape{1, 1, 24}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScalesTransposedB,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(batchedWeightsInputShapes),
                                            ::testing::Values(Shape{2, 24, 16}),
                                            ::testing::Values(true),
                                            ::testing::Values(Shape{1, 24, 1}),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

const std::vector<InputShape> batchedWeightsRank4InputShapes = {
    {{}, {{2, 3, 5, 16}}},
    {{2, 3, -1, 16}, {{2, 3, 5, 16}, {2, 3, 7, 16}, {2, 3, 5, 16}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScalesRank4,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(batchedWeightsRank4InputShapes),
                                            ::testing::Values(Shape{2, 3, 16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{1, 1, 1, 24}),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

const std::vector<InputShape> broadcastWeightsInputShapes = {
    {{}, {{3, 2, 5, 16}}},
    {{3, 2, -1, 16}, {{3, 2, 5, 16}, {3, 2, 7, 16}, {3, 2, 5, 16}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MatMulInt8BatchedWeightsScalesBroadcast,
                         MatMulInt8BatchedWeightsScalesCPUTest,
                         ::testing::Combine(::testing::ValuesIn(broadcastWeightsInputShapes),
                                            ::testing::Values(Shape{2, 16, 24}),
                                            ::testing::Values(false),
                                            ::testing::Values(Shape{1, 1, 24}),
                                            ::testing::Values(Shape{}),
                                            ::testing::Values(false)),
                         MatMulInt8BatchedWeightsScalesCPUTest::getTestCaseName);

}  // namespace

}  // namespace test
}  // namespace ov

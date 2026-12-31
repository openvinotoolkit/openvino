// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "pooling.hpp"
#include "utils/cpu_test_utils.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/runtime/core.hpp"

#if defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_ARM)
#    include "openvino/op/convert.hpp"
#    include "openvino/op/fake_quantize.hpp"
#    include "openvino/op/matmul.hpp"
#    include "openvino/op/multiply.hpp"
#    include "openvino/op/transpose.hpp"
#endif

using namespace CPUTestUtils;

namespace ov {
namespace test {
#if defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_ARM)
namespace {

std::shared_ptr<ov::Model> addInt8FQAndMatMul(const ov::ParameterVector& params,
                                              const std::shared_ptr<ov::Node>& pooling,
                                              const ov::element::Type& inPrc,
                                              const std::vector<std::vector<ov::Shape>>& targetStaticShapes) {
    auto fq_after = ov::test::utils::make_fake_quantize(pooling, inPrc, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
    const auto channels = targetStaticShapes.front().front().at(1);

    const auto transposeOrder = ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 3, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(fq_after, transposeOrder);
    transpose->get_rt_info() = CPUTestsBase::makeCPUInfo({nchw}, {nchw}, {});

    std::vector<int8_t> matmulData(channels, 1);
    auto matmulConst = ov::test::utils::make_constant(ov::element::i8, {channels, 1}, matmulData);
    auto convert = std::make_shared<ov::op::v0::Convert>(matmulConst, inPrc);
    auto multiply = std::make_shared<ov::op::v1::Multiply>(convert, ov::op::v0::Constant::create(inPrc, {1, 1}, {0.005f}));
    auto matmul = std::make_shared<ov::op::v0::MatMul>(transpose, multiply, false, false);
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(matmul->output(0))};
    return std::make_shared<ov::Model>(results, params, "PoolingCPU");
}

}  // namespace
#endif

std::string PoolingLayerCPUTest::getTestCaseName(const testing::TestParamInfo<poolLayerCpuTestParamsSet>& obj) {
    const auto& [basicParamsSet, inputShapes, inPrc, isInt8, cpuParams, fusingParams, additionalConfig] = obj.param;
    const auto& [poolType, kernel, stride, padBegin, padEnd, roundingType, padType, excludePad] = basicParamsSet;
    std::ostringstream results;
    results << "IS=(";
    results << ov::test::utils::partialShape2str({inputShapes.first}) << ")_";
    results << "TS=";
    for (const auto& shape : inputShapes.second) {
        results << ov::test::utils::vec2str(shape) << "_";
    }
    results << "Prc=" << inPrc << "_";
    switch (poolType) {
    case utils::PoolingTypes::MAX:
        results << "MaxPool_";
        break;
    case utils::PoolingTypes::AVG:
        results << "AvgPool_";
        results << "ExcludePad=" << excludePad << "_";
        break;
    }
    results << "K" << ov::test::utils::vec2str(kernel) << "_";
    results << "S" << ov::test::utils::vec2str(stride) << "_";
    results << "PB" << ov::test::utils::vec2str(padBegin) << "_";
    results << "PE" << ov::test::utils::vec2str(padEnd) << "_";
    results << "Rounding=" << roundingType << "_";
    results << "AutoPad=" << padType << "_";
    results << "INT8=" << isInt8 << "_";
    if (!additionalConfig.empty()) {
        results << "_PluginConf";
            for (auto& item : additionalConfig) {
                results << "_" << item.first << "=" << item.second.as<std::string>();
            }
        }

    results << CPUTestsBase::getTestCaseName(cpuParams);
    results << CpuTestWithFusing::getTestCaseName(fusingParams);
    return results.str();
}

void PoolingLayerCPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [basicParamsSet, inputShapes, inPrc, isInt8, cpuParams, fusingParams, additionalConfig] =
        this->GetParam();
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    const auto& [poolType, kernel, stride, padBegin, padEnd, roundingType, padType, excludePad] = basicParamsSet;
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    std::tie(postOpMgrPtr, fusedOps) = fusingParams;

    if (selectedType.empty()) {
        selectedType = getPrimitiveType();
    }
    if (isInt8)
#if defined(OPENVINO_ARCH_ARM)
        // int8 pooling on arm32 is executed with fp32
        selectedType = selectedType + "_f32";
#else
        selectedType = selectedType + "_I8";
#endif
    else
        selectedType = makeSelectedTypeStr(selectedType, deduce_expected_precision(inPrc, configuration));

    init_input_shapes({inputShapes});

    ov::ParameterVector params;
    for (auto&& shape : inputDynamicShapes) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(inPrc, shape));
    }

    std::shared_ptr<ov::Node> poolInput = params[0];
    if (isInt8) {
        abs_threshold = 2e-2;
        poolInput = ov::test::utils::make_fake_quantize(poolInput, inPrc, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
    }

    std::shared_ptr<ov::Node> pooling;
    if (ov::test::utils::PoolingTypes::MAX == poolType) {
        pooling = std::make_shared<ov::op::v1::MaxPool>(poolInput, stride, padBegin, padEnd, kernel, roundingType, padType);
    } else {
        pooling = std::make_shared<ov::op::v1::AvgPool>(poolInput, stride, padBegin, padEnd, kernel, excludePad, roundingType, padType);
    }
    pooling->get_rt_info() = getCPUInfo();

// On ARM architectures, attach FQ->MatMul after int8 AvgPool.
#if defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_ARM)
    if (isInt8) {
        function = addInt8FQAndMatMul(params, pooling, inPrc, targetStaticShapes);
        return;
    }
#endif

    function = create_ov_model(inPrc, params, pooling, "PoolingCPU");
}

std::string AvgPoolingV14LayerCPUTest::getTestCaseName(const testing::TestParamInfo<poolLayerCpuTestParamsSet>& obj) {
    const auto& [basicParamsSet, inputShapes, inPrc, isInt8, cpuParams, fusingParams, additionalConfig] = obj.param;
    const auto& [poolType, kernel, stride, padBegin, padEnd, roundingType, padType, excludePad] = basicParamsSet;
    std::ostringstream results;
    results << "IS=(";
    results << ov::test::utils::partialShape2str({inputShapes.first}) << ")_";
    results << "TS=";
    for (const auto& shape : inputShapes.second) {
        results << ov::test::utils::vec2str(shape) << "_";
    }
    results << "Prc=" << inPrc << "_";
    results << "ExcludePad=" << excludePad << "_";
    results << "K" << ov::test::utils::vec2str(kernel) << "_";
    results << "S" << ov::test::utils::vec2str(stride) << "_";
    results << "PB" << ov::test::utils::vec2str(padBegin) << "_";
    results << "PE" << ov::test::utils::vec2str(padEnd) << "_";
    results << "Rounding=" << roundingType << "_";
    results << "AutoPad=" << padType << "_";
    results << "INT8=" << isInt8 << "_";
    if (!additionalConfig.empty()) {
        results << "_PluginConf";
            for (auto& item : additionalConfig) {
                results << "_" << item.first << "=" << item.second.as<std::string>();
            }
        }

    results << CPUTestsBase::getTestCaseName(cpuParams);
    results << CpuTestWithFusing::getTestCaseName(fusingParams);
    return results.str();
}

void AvgPoolingV14LayerCPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [basicParamsSet, inputShapes, inPrc, isInt8, cpuParams, fusingParams, additionalConfig] =
        this->GetParam();
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    const auto& [poolType, kernel, stride, padBegin, padEnd, roundingType, padType, excludePad] = basicParamsSet;
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    std::tie(postOpMgrPtr, fusedOps) = fusingParams;

    if (selectedType.empty()) {
        selectedType = getPrimitiveType();
    }
    if (isInt8)
        selectedType = selectedType + "_I8";
    else
        selectedType = makeSelectedTypeStr(selectedType, deduce_expected_precision(inPrc, configuration));

    init_input_shapes({inputShapes});

    ov::ParameterVector params;
    for (auto&& shape : inputDynamicShapes) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(inPrc, shape));
    }

    std::shared_ptr<ov::Node> poolInput = params[0];
    if (isInt8) {
        abs_threshold = 2e-2;
        poolInput = ov::test::utils::make_fake_quantize(poolInput, inPrc, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
    }

    auto pooling = std::make_shared<ov::op::v14::AvgPool>(poolInput, stride, padBegin, padEnd, kernel, excludePad, roundingType, padType);
    pooling->get_rt_info() = getCPUInfo();

// On ARM architectures, attach FQ->MatMul after int8 Pooling
#if defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_ARM)
    if (isInt8) {
        function = addInt8FQAndMatMul(params, pooling, inPrc, targetStaticShapes);
        return;
    }
#endif

    function = create_ov_model(inPrc, params, pooling, "PoolingCPU");
}

std::string MaxPoolingV8LayerCPUTest::getTestCaseName(
    const testing::TestParamInfo<maxPoolV8LayerCpuTestParamsSet>& obj) {
    const auto& [basicParamsSet, inputShapes, inPrc, cpuParams, additionalConfig] = obj.param;
    const auto& [kernel, stride, dilation, padBegin, padEnd, indexElementType, axis, roundingType, padType] =
        basicParamsSet;
    std::ostringstream results;
    results << "IS=(";
    results << ov::test::utils::partialShape2str({inputShapes.first}) << ")_";
    results << "TS=";
    for (const auto& shape : inputShapes.second) {
        results << ov::test::utils::vec2str(shape) << "_";
    }
    results << "Prc=" << inPrc << "_";
    results << "MaxPool_";
    results << "K" << ov::test::utils::vec2str(kernel) << "_";
    results << "S" << ov::test::utils::vec2str(stride) << "_";
    results << "D" << ov::test::utils::vec2str(dilation) << "_";
    results << "PB" << ov::test::utils::vec2str(padBegin) << "_";
    results << "PE" << ov::test::utils::vec2str(padEnd) << "_";
    results << "Rounding=" << roundingType << "_";
    results << "AutoPad=" << padType << "_";
    if (!additionalConfig.empty()) {
        results << "_PluginConf";
        for (auto& item : additionalConfig) {
            results << "_" << item.first << "=" << item.second.as<std::string>();
        }
    }

    results << CPUTestsBase::getTestCaseName(cpuParams);
    return results.str();
}

void MaxPoolingV8LayerCPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [basicParamsSet, inputShapes, inPrc, cpuParams, additionalConfig] = this->GetParam();
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    const auto& [kernel, stride, dilation, padBegin, padEnd, indexElementType, axis, roundingType, padType] =
        basicParamsSet;
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    if (selectedType.empty()) {
        selectedType = getPrimitiveType();
    }
    selectedType = makeSelectedTypeStr(selectedType, deduce_expected_precision(inPrc, configuration));

    init_input_shapes({inputShapes});

    ov::ParameterVector params;
    for (auto&& shape : inputDynamicShapes) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(inPrc, shape));
    }
    auto pooling = std::make_shared<ov::op::v8::MaxPool>(params[0],
                                                         stride,
                                                         dilation,
                                                         padBegin,
                                                         padEnd,
                                                         kernel,
                                                         roundingType,
                                                         padType,
                                                         indexElementType,
                                                         axis);
    pooling->get_rt_info() = getCPUInfo();
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(pooling->output(0))};
    function = std::make_shared<ov::Model>(results, params, "MaxPooling");
}

std::string MaxPoolingV14LayerCPUTest::getTestCaseName(
const testing::TestParamInfo<maxPoolV8LayerCpuTestParamsSet>& obj) {
    const auto& [basicParamsSet, inputShapes, inPrc, cpuParams, additionalConfig] = obj.param;
    const auto& [kernel, stride, dilation, padBegin, padEnd, indexElementType, axis, roundingType, padType] =
        basicParamsSet;
    std::ostringstream results;
    results << "IS=(";
    results << ov::test::utils::partialShape2str({inputShapes.first}) << ")_";
    results << "TS=";
    for (const auto& shape : inputShapes.second) {
        results << ov::test::utils::vec2str(shape) << "_";
    }
    results << "Prc=" << inPrc << "_";
    results << "MaxPool_";
    results << "K" << ov::test::utils::vec2str(kernel) << "_";
    results << "S" << ov::test::utils::vec2str(stride) << "_";
    results << "D" << ov::test::utils::vec2str(dilation) << "_";
    results << "PB" << ov::test::utils::vec2str(padBegin) << "_";
    results << "PE" << ov::test::utils::vec2str(padEnd) << "_";
    results << "Rounding=" << roundingType << "_";
    results << "AutoPad=" << padType << "_";
    if (!additionalConfig.empty()) {
        results << "_PluginConf";
        for (auto& item : additionalConfig) {
            results << "_" << item.first << "=" << item.second.as<std::string>();
        }
    }

    results << CPUTestsBase::getTestCaseName(cpuParams);
    return results.str();
}

void MaxPoolingV14LayerCPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [basicParamsSet, inputShapes, inPrc, cpuParams, additionalConfig] = this->GetParam();
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    const auto& [kernel, stride, dilation, padBegin, padEnd, indexElementType, axis, roundingType, padType] =
        basicParamsSet;
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    if (selectedType.empty()) {
        selectedType = getPrimitiveType();
    }
    selectedType = makeSelectedTypeStr(selectedType, deduce_expected_precision(inPrc, configuration));

    init_input_shapes({inputShapes});

    ov::ParameterVector params;
    for (auto&& shape : inputDynamicShapes) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(inPrc, shape));
    }
    auto pooling = std::make_shared<ov::op::v14::MaxPool>(params[0],
                                                         stride,
                                                         dilation,
                                                         padBegin,
                                                         padEnd,
                                                         kernel,
                                                         roundingType,
                                                         padType,
                                                         indexElementType,
                                                         axis);
    pooling->get_rt_info() = getCPUInfo();
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(pooling->output(0))};
    function = std::make_shared<ov::Model>(results, params, "MaxPooling");
}

TEST_P(PoolingLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Pooling");
}

TEST_P(AvgPoolingV14LayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Pooling");
}

TEST_P(MaxPoolingV8LayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Pooling");
}

TEST_P(MaxPoolingV14LayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Pooling");
}

TEST(smoke_CPUMaxPool, CeilTorchPaddingOnlyWindows) {
    Core core;
    const auto check = [&](const Strides& dilations,
                           const Shape& pads_begin,
                           const Shape& pads_end,
                           const Shape& expected_shape,
                           const std::vector<float>& expected) {
        auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 1, 3, 4});
        auto fq = utils::make_fake_quantize(input, element::f32, 256, {}, {0.f}, {2.55f}, {0.f}, {2.55f});
        auto pool = std::make_shared<op::v14::MaxPool>(fq,
                                                       Strides{2, 2},
                                                       dilations,
                                                       pads_begin,
                                                       pads_end,
                                                       Shape{2, 2},
                                                       op::RoundingType::CEIL_TORCH);
        auto model = std::make_shared<Model>(OutputVector{pool->output(0)}, ParameterVector{input});
        auto compiled = core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(element::f32));
        auto request = compiled.create_infer_request();
        auto data = request.get_input_tensor();
        std::fill_n(data.data<float>(), data.get_size(), 1.f);
        request.infer();

        const auto result = request.get_output_tensor();
        ASSERT_EQ(result.get_shape(), expected_shape);
        ASSERT_EQ(result.get_size(), expected.size());
        const auto* values = result.data<const float>();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(values[i], expected[i], 1e-6f) << "output " << i;
        }
    };

    // An empty first row or last column must keep the f32 minimum through quantization.
    constexpr float low = std::numeric_limits<float>::lowest();
    check({1, 1}, {2, 0}, {0, 0}, {1, 1, 3, 2}, {low, low, 1, 1, 1, 1});
    check({}, {2, 0}, {0, 0}, {1, 1, 3, 2}, {low, low, 1, 1, 1, 1});
    check({1, 1}, {0, 0}, {0, 3}, {1, 1, 2, 3}, {1, 1, low, 1, 1, low});
}

namespace Pooling {

// The combination of parameters: NCHW + CEIL gives an accuracy problem in ACL AvgPool
ov::op::RoundingType expectedAvgRoundingType(const ov::op::RoundingType ceil_type) {
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    return ov::op::RoundingType::FLOOR;
#else
    return ceil_type;
#endif
}

const std::vector<poolSpecificParams>& paramsMax3D() {
    static const std::vector<poolSpecificParams> paramsMax3D = {
            poolSpecificParams{ utils::PoolingTypes::MAX, {2}, {2}, {0}, {0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {4}, {2}, {0}, {0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {2}, {1}, {0}, {0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {7}, {2}, {2}, {2},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
    };
    return paramsMax3D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV83D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV83D = {
            maxPoolV8SpecificParams{ {2}, {2}, {1}, {0}, {0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {7}, {2}, {1}, {2}, {2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT},
    };
    return paramsMaxV83D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV143D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV143D = {
            maxPoolV8SpecificParams{ {2}, {2}, {1}, {0}, {0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_UPPER },
            maxPoolV8SpecificParams{ {2}, {2}, {1}, {0}, {0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {7}, {2}, {1}, {2}, {2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT},
    };
    return paramsMaxV143D;
}

const std::vector<poolSpecificParams>& paramsAvg3D() {
    static const std::vector<poolSpecificParams> paramsAvg3D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {3}, {1}, {1}, {0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {3}, {1}, {1}, {0},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4}, {4}, {2}, {2},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
    };
    return paramsAvg3D;
}

const std::vector<poolSpecificParams>& paramsAvgV143D() {
    static const std::vector<poolSpecificParams> paramsAvgV143D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {3}, {2}, {0}, {0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4}, {4}, {2}, {2},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {3}, {2}, {0}, {0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_UPPER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4}, {4}, {2}, {2},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_LOWER, true },
    };
    return paramsAvgV143D;
}

const std::vector<ElementType>& inpOutPrecision() {
    static const std::vector<ElementType> inpOutPrecision = {ElementType::f32/*, ElementType::bf16*/};
    return inpOutPrecision;
}

const std::vector<poolSpecificParams>& paramsMax4D() {
    static const std::vector<poolSpecificParams> paramsMax4D = {
            poolSpecificParams{ utils::PoolingTypes::MAX, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::SAME_LOWER, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {4, 2}, {2, 2}, {0, 0}, {0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {4, 2}, {2, 1}, {0, 0}, {0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {11, 7}, {2, 2}, {2, 2}, {2, 2},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
    };
    return paramsMax4D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV84D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV84D = {
            maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {11, 7}, {2, 2}, {1, 1}, {2, 2}, {2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT},
    };
    return paramsMaxV84D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV144D = {
            maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_UPPER },
            maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {11, 7}, {2, 2}, {1, 1}, {2, 2}, {2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT},
    };
    return paramsMaxV144D;
}

const std::vector<InputShape>& inputShapes3D() {
    static const std::vector<InputShape> inputShapes3D = {
            { {}, {{3, 4, 64}} },
            { {}, {{2, 8, 12}} },
            { {}, {{1, 16, 12}} },
            { {}, {{1, 21, 4}} },
            { {}, {{1, 32, 8}} },
            {
                // dynamic
                {-1, -1, -1},
                // target
                {
                    {1, 32, 8},
                    {1, 21, 4},
                    {2, 8, 12}
                }
            },
            {
                // dynamic
                {{1, 5}, {4, 32}, {1, 64}},
                // target
                {
                    {3, 4, 64},
                    {1, 16, 12},
                    {1, 32, 8}
                }
            }
    };
    return inputShapes3D;
}

const std::vector<InputShape>& inputShapes4D() {
    static const std::vector<InputShape> inputShapes4D = {
            { {}, {{3, 4, 64, 64}} },
            { {}, {{2, 8, 8, 12}} },
            { {}, {{1, 16, 16, 12}} },
            { {}, {{1, 21, 8, 4}} },
            { {}, {{1, 32, 8, 8}} },
            {
                // dynamic
                {-1, -1, -1, -1},
                // target
                {
                    {1, 32, 8, 8},
                    {1, 21, 8, 4},
                    {2, 8, 8, 12},
                    {1, 96, 125, 125}
                }
            },
            {
                // dynamic
                {{1, 5}, {4, 32}, {1, 64}, {1, 64}},
                // target
                {
                    {3, 4, 64, 64},
                    {1, 16, 16, 12},
                    {1, 32, 8, 8}
                }
            },
            {
                // dynamic
                {{1, 10}, 16, 8, 8},
                // target
                {
                    {1, 16, 8, 8},
                    {2, 16, 8, 8},
                }
            }
    };
    return inputShapes4D;
}

const std::vector<InputShape>& inputShapes5D() {
    static const std::vector<InputShape> inputShapes5D = {
            { {}, {{1, 4, 16, 16, 16}} },
            { {}, {{2, 8, 8, 8, 8}} },
            { {}, {{2, 16, 12, 16, 20}} },
            { {}, {{1, 19, 16, 20, 8}} },
            { {}, {{1, 32, 16, 8, 12}} },
            {
                // dynamic
                {-1, -1, -1, -1, -1},
                // target
                {
                    {2, 8, 8, 8, 8},
                    {1, 19, 16, 20, 8},
                    {1, 4, 16, 16, 16}
                }
            },
            {
                // dynamic
                {{1, 5}, {4, 32}, {1, 64}, {1, 64}, {1, 25}},
                // target
                {
                    {1, 4, 16, 16, 16},
                    {1, 32, 16, 8, 12},
                    {3, 16, 4, 8, 3}
                }
            }
    };
    return inputShapes5D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV85D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV85D = {
            maxPoolV8SpecificParams{ {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {7, 11, 6}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, {2, 2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT },
    };
    return paramsMaxV85D;
}

const std::vector<maxPoolV8SpecificParams>& paramsMaxV145D() {
    static const std::vector<maxPoolV8SpecificParams> paramsMaxV145DCeilTorch = {
            maxPoolV8SpecificParams{ {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_UPPER },
            maxPoolV8SpecificParams{ {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_LOWER },
            maxPoolV8SpecificParams{ {7, 11, 6}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, {2, 2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT },
    };
    return paramsMaxV145DCeilTorch;
}

const std::vector<poolSpecificParams>& paramsAvg4D() {
    static const std::vector<poolSpecificParams> paramsAvg4D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {1, 0}, {0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_LOWER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {1, 0}, {0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_UPPER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {1, 0}, {0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_LOWER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {1, 0}, {0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4, 4}, {4, 4}, {2, 2}, {2, 2},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
    };
    return paramsAvg4D;
}

const std::vector<poolSpecificParams>& paramsAvgV144D() {
    static const std::vector<poolSpecificParams> paramsAvgV144D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {1, 0}, {0, 0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_LOWER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4, 4}, {4, 4}, {2, 2}, {2, 2},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::EXPLICIT, true },
    };
    return paramsAvgV144D;
}

const std::vector<poolSpecificParams>& paramsAvg5D() {
    static const std::vector<poolSpecificParams> paramsAvg5D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {1, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_LOWER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {1, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_UPPER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {1, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_LOWER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {1, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {3, 3, 3}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2},
                                expectedAvgRoundingType(), ov::op::PadType::EXPLICIT, true },
    };
    return paramsAvg5D;
}

const std::vector<poolSpecificParams>& paramsAvgV145D() {
    static const std::vector<poolSpecificParams> paramsAvgV145D = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_UPPER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {3, 3, 3}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::SAME_LOWER, true },
            poolSpecificParams{ utils::PoolingTypes::AVG, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2},
                                expectedAvgRoundingType(ov::op::RoundingType::CEIL_TORCH), ov::op::PadType::EXPLICIT, true },
    };
    return paramsAvgV145D;
}

const std::vector<poolSpecificParams>& paramsMax5D() {
    static const std::vector<poolSpecificParams> paramsMax5D = {
            poolSpecificParams{ utils::PoolingTypes::MAX, {2, 2, 2}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::SAME_LOWER, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {2, 2, 2}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
                                ov::op::RoundingType::CEIL, ov::op::PadType::SAME_UPPER, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
            poolSpecificParams{ utils::PoolingTypes::MAX, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
                                ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT, false },
    };
    return paramsMax5D;
}

const std::vector<poolSpecificParams>& paramsAvg4D_Large() {
    static const std::vector<poolSpecificParams> paramsAvg4D_Large = {
            poolSpecificParams{ utils::PoolingTypes::AVG, {65, 65}, {65, 65}, {0, 0}, {0, 0},
                                ov::op::RoundingType::FLOOR, ov::op::PadType::VALID, true },
    };
    return paramsAvg4D_Large;
}

const std::vector<InputShape>& inputShapes4D_Large() {
    static const std::vector<InputShape> inputShapes4D_Large = {
            {
                // dynamic
                {-1, -1, -1, -1},
                // target
                {
                    {1, 16, 65, 65},
                    {1, 8, 130, 130},
                    {1, 16, 65, 65}
                }
            },
    };
    return inputShapes4D_Large;
}

const std::vector<InputShape>& inputShapes4D_int8() {
    static const std::vector<InputShape> inputShapes4D_int8 = {
        { {}, {{3, 4, 64, 64}} },
        { {}, {{2, 8, 8, 12}} },
        { {}, {{1, 16, 16, 12}} },
        { {}, {{1, 21, 8, 4}} },
        { {}, {{1, 32, 8, 8}} },
        {
            // dynamic
            {-1, 32, -1, -1},
            // target
            {
                {1, 32, 8, 8},
                {1, 32, 8, 4},
                {2, 32, 8, 12},
                {1, 32, 8, 8}
            }
        },
        {
            // dynamic
            {{1, 5}, 16, {1, 64}, {1, 64}},
            // target
            {
                {3, 16, 32, 32},
                {1, 16, 16, 12},
                {1, 16, 8, 8},
                {3, 16, 32, 32},
            }
        }
    };
    return inputShapes4D_int8;
}

const CPUSpecificParams& expectedCpuConfigAnyLayout() {
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    static const CPUSpecificParams acl = CPUSpecificParams{{}, {}, {"acl"}, "acl"};
    return acl;
#else
    static const CPUSpecificParams ref = CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"};
    return ref;
#endif
}

const std::vector<CPUSpecificParams>& vecCpuConfigsFusing_4D() {
    const auto avx2_nhwc = CPUSpecificParams{{nhwc}, {nhwc}, {"jit_avx2"}, "jit_avx2"};
    const auto avx512_nhwc = CPUSpecificParams{{nhwc}, {nhwc}, {"jit_avx512"}, "jit_avx512"};
    const auto acl_nhwc = CPUSpecificParams{{nhwc}, {nhwc}, {"acl"}, "acl"};

    static const std::vector<CPUSpecificParams> vecCpuConfigsFusing_4D = {avx2_nhwc, avx512_nhwc, acl_nhwc, expectedCpuConfigAnyLayout()};
    return vecCpuConfigsFusing_4D;
}

}  // namespace Pooling
}  // namespace test
}  // namespace ov

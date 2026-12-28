// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/pooling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "gtest/gtest.h"
#include "internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Pooling {
namespace {

using QuantizedAvgPoolFakeQuantizeParams = std::tuple<InputShape, ov::element::Type, bool>;

class QuantizedAvgPoolFakeQuantizeCPUTest : public testing::WithParamInterface<QuantizedAvgPoolFakeQuantizeParams>,
                                            virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<QuantizedAvgPoolFakeQuantizeParams>& obj) {
        const auto& [shape, precision, fuseOnAvx2] = obj.param;
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({shape.first});
        for (const auto& target : shape.second) {
            result << "_TS=" << ov::test::utils::vec2str(target);
        }
        result << "_Prc=" << precision << "_fuseOnAvx2=" << fuseOnAvx2;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        const auto& [shape, precision, fuseOnAvx2] = GetParam();
        init_input_shapes({shape});
        const auto spatialDims = inputDynamicShapes.front().size() - 2;
        auto param = std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes.front());
        auto pool = std::make_shared<ov::op::v1::AvgPool>(param,
                                                          ov::Strides(spatialDims, 2),
                                                          ov::Shape(spatialDims, 0),
                                                          ov::Shape(spatialDims, 0),
                                                          ov::Shape(spatialDims, 2),
                                                          true);
        auto convert = std::make_shared<ov::op::v0::Convert>(pool, ov::element::f32);
        const bool isSigned = precision == ov::element::i8;
        // Different input/output ranges make double application of the fused FQ observable.
        auto fq = ov::test::utils::make_fake_quantize(convert,
                                                      ov::element::f32,
                                                      256,
                                                      {},
                                                      {isSigned ? -64.0f : 0.0f},
                                                      {isSigned ? 63.0f : 127.0f},
                                                      {isSigned ? -128.0f : 0.0f},
                                                      {isSigned ? 127.0f : 255.0f});
        auto output = std::make_shared<ov::op::v0::Convert>(fq, precision);
        function = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{param});
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        inputs.clear();
        const auto precision = std::get<1>(GetParam());
        ov::Tensor tensor(precision, shapes.front());
        // Multiples of 8 avoid AvgPool rounding differences, and window sums fit the reference input type.
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            const auto value = 8 * static_cast<int>((i * 7) % 4);
            if (precision == ov::element::i8) {
                tensor.data<int8_t>()[i] = static_cast<int8_t>(value - 8);
            } else {
                tensor.data<uint8_t>()[i] = static_cast<uint8_t>(value);
            }
        }
        inputs.insert({function->get_parameters().front(), tensor});
    }
};

TEST_P(QuantizedAvgPoolFakeQuantizeCPUTest, CompareWithRefs) {
    run();
    const auto pools = GetNodesWithTypes(compiledModel.get_runtime_model(), {"Pooling"});
    ASSERT_EQ(pools.size(), 1U);
    const auto impl = pools.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
    // Use the selected implementation, not raw CPUID, so an AVX2 cap on an AVX-512 host is covered too.
    const bool avx512 = impl.find("avx512") != std::string::npos;
    const bool fused = ov::intel_cpu::hasAvx2Support() && (avx512 || std::get<2>(GetParam()));
    CheckNumberOfNodesWithType(compiledModel, "FakeQuantize", fused ? 0 : 1);
    // Signed inputs use the element type name; u8 inputs use the legacy I8 placeholder.
    const auto precisionSuffix = std::get<1>(GetParam()) == ov::element::u8 ? "_I8" : "_i8";
    EXPECT_TRUE(impl.ends_with(precisionSuffix)) << impl;
    // Below AVX2, both static and dynamic shapes must use the reference implementation.
    if (!ov::intel_cpu::hasAvx2Support()) {
        EXPECT_EQ(impl.find("ref"), 0U) << impl;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_QuantizedAvgPoolFakeQuantize,
                         QuantizedAvgPoolFakeQuantizeCPUTest,
                         ::testing::Combine(::testing::Values(InputShape{{1, 1, 2}, {{1, 1, 2}}},
                                                              InputShape{{1, 1, 2, 2}, {{1, 1, 2, 2}}},
                                                              InputShape{{1, 1, 2, 2, 2}, {{1, 1, 2, 2, 2}}},
                                                              InputShape{{1, -1, -1, -1},
                                                                         {{1, 1, 2, 2}, {1, 8, 4, 4}, {1, 1, 2, 2}}}),
                                            ::testing::Values(ov::element::i8, ov::element::u8),
                                            ::testing::Values(false)),
                         QuantizedAvgPoolFakeQuantizeCPUTest::getTestCaseName);

// Exactly one destination vector (static or dynamic lower bound) must still use JIT and keep FQ fused on AVX2.
INSTANTIATE_TEST_SUITE_P(smoke_QuantizedAvgPoolFakeQuantize_VectorBoundary,
                         QuantizedAvgPoolFakeQuantizeCPUTest,
                         ::testing::Combine(::testing::Values(InputShape{{1, 8, 4, 4}, {{1, 8, 4, 4}}},
                                                              InputShape{{-1, 32, -1, -1},
                                                                         {{1, 32, 2, 2}, {2, 32, 4, 4}}}),
                                            ::testing::Values(ov::element::i8, ov::element::u8),
                                            ::testing::Values(true)),
                         QuantizedAvgPoolFakeQuantizeCPUTest::getTestCaseName);

const auto ref = CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"};
const auto avx512 = CPUSpecificParams{{}, {}, {"jit_avx512"}, "jit_avx512"};
const auto avx2 = CPUSpecificParams{{}, {}, {"jit_avx2"}, "jit_avx2"};

const std::vector<CPUSpecificParams> vecCpuConfigs = {avx2, avx512};

const std::vector<maxPoolV8SpecificParams> paramsMaxV84D_ref = {
        maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {2, 2}, {0, 0}, {0, 0},
                                                        ov::element::Type_t::i32, 0,
                                                        ov::op::RoundingType::CEIL, ov::op::PadType::SAME_UPPER },
        maxPoolV8SpecificParams{ {4, 2}, {2, 2}, {1, 2}, {0, 0}, {0, 0},
                                                        ov::element::Type_t::i32, 0,
                                                        ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT },
        maxPoolV8SpecificParams{ {4, 2}, {2, 1}, {2, 2}, {0, 0}, {0, 0},
                                                        ov::element::Type_t::i32, 0,
                                                        ov::op::RoundingType::CEIL, ov::op::PadType::EXPLICIT },
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_4D_ref, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV84D_ref),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(ref),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

const auto avx512_nwc = CPUSpecificParams{{nwc}, {nwc}, {"jit_avx512"}, "jit_avx512"};
const auto avx512_nhwc = CPUSpecificParams{{nhwc}, {nhwc}, {"jit_avx512"}, "jit_avx512"};
const auto avx512_ndhwc = CPUSpecificParams{{ndhwc}, {ndhwc}, {"jit_avx512"}, "jit_avx512"};

const auto avx2_nwc = CPUSpecificParams{{nwc}, {nwc}, {"jit_avx2"}, "jit_avx2"};
const auto avx2_nhwc = CPUSpecificParams{{nhwc}, {nhwc}, {"jit_avx2"}, "jit_avx2"};
const auto avx2_ndhwc = CPUSpecificParams{{ndhwc}, {ndhwc}, {"jit_avx2"}, "jit_avx2"};

const std::vector<CPUSpecificParams> vecCpuConfigsFusing_3D = {avx2_nwc, avx512_nwc};
const std::vector<CPUSpecificParams> vecCpuConfigsFusing_5D = {avx2_ndhwc, avx512_ndhwc};

std::vector<fusingSpecificParams> fusingParamsSet {
    emptyFusingSpec,
    fusingFakeQuantizePerTensor,
    fusingFakeQuantizePerChannel,
};

std::vector<fusingSpecificParams> fusingParamsSetNonEmpty{
    fusingFakeQuantizePerTensor,
    fusingFakeQuantizePerChannel,
};

const std::vector<InputShape> inputShapes5D_int8 = {
        { {}, {{1, 4, 16, 16, 16}} },
        { {}, {{2, 8, 8, 8, 8}} },
        { {}, {{2, 16, 12, 16, 20}} },
        { {}, {{1, 19, 16, 20, 8}} },
        { {}, {{1, 32, 16, 8, 12}} },
        {
            // dynamic
            {-1, 32, -1, -1, -1},
            // target
            {
                {2, 32, 8, 8, 8},
                {1, 32, 16, 20, 8},
                {1, 32, 16, 16, 16},
                {2, 32, 8, 8, 8}
            }
        },
        {
            // dynamic
            {{1, 5}, 16, {1, 64}, {1, 64}, {1, 25}},
            // target
            {
                {1, 16, 16, 16, 16},
                {1, 16, 16, 8, 12},
                {2, 16, 8, 8, 8},
                {1, 16, 16, 16, 16},
            }
        }
};

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_5D_I8, PoolingLayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg5D()),
                              ::testing::ValuesIn(inputShapes5D_int8),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                              ::testing::ValuesIn(fusingParamsSet),
                              ::testing::Values(CPUTestUtils::empty_plugin_config)),
                          PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_4D_I8_FP16, PoolingLayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg4D()),
                              ::testing::ValuesIn(inputShapes4D_int8()),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigsFusing_4D())),
                              ::testing::ValuesIn(fusingParamsSetNonEmpty),
                              ::testing::Values(cpu_f16_plugin_config)),
                          PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_5D_I8_FP16, PoolingLayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg5D()),
                              ::testing::ValuesIn(inputShapes5D_int8),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigsFusing_5D)),
                              ::testing::ValuesIn(fusingParamsSet),
                              ::testing::Values(cpu_f16_plugin_config)),
                          PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_5D_I8, AvgPoolingV14LayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg5D()),
                              ::testing::ValuesIn(inputShapes5D_int8),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                              ::testing::ValuesIn(fusingParamsSet),
                              ::testing::Values(CPUTestUtils::empty_plugin_config)),
                          AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_4D_I8_FP16, AvgPoolingV14LayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg4D()),
                              ::testing::ValuesIn(inputShapes4D_int8()),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigsFusing_4D())),
                              ::testing::ValuesIn(fusingParamsSetNonEmpty),
                              ::testing::Values(cpu_f16_plugin_config)),
                          AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_5D_I8_FP16, AvgPoolingV14LayerCPUTest,
                         ::testing::Combine(
                              ::testing::ValuesIn(paramsAvg5D()),
                              ::testing::ValuesIn(inputShapes5D_int8),
                              ::testing::Values(ElementType::f32),
                              ::testing::Values(true),
                              ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigsFusing_5D)),
                              ::testing::ValuesIn(fusingParamsSet),
                              ::testing::Values(cpu_f16_plugin_config)),
                          AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPool_CPU_3D_FP16, PoolingLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMax3D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::Values(false),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(emptyFusingSpec),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_3D_FP16, PoolingLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsAvg3D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::Values(false),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(emptyFusingSpec),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_3D_FP16, AvgPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsAvg3D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::Values(false),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(emptyFusingSpec),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_3D_FP16_Ceil_Torch, AvgPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsAvgV143D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::Values(false),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(emptyFusingSpec),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPool_CPU_4D_FP16, PoolingLayerCPUTest,
                            ::testing::Combine(
                            ::testing::ValuesIn(paramsMax4D()),
                            ::testing::ValuesIn(inputShapes4D()),
                            ::testing::ValuesIn(inpOutPrecision()),
                            ::testing::Values(false),
                            ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                            ::testing::Values(emptyFusingSpec),
                            ::testing::Values(cpu_f16_plugin_config)),
                        PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_4D_FP16, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV84D()),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_FP16, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV84D()),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_FP16_Ceil_Torch, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D()),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_4D_FP16, AvgPoolingV14LayerCPUTest,
                        ::testing::Combine(
                            ::testing::ValuesIn(paramsAvg4D()),
                            ::testing::ValuesIn(inputShapes4D()),
                            ::testing::ValuesIn(inpOutPrecision()),
                            ::testing::Values(false),
                            ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                            ::testing::Values(emptyFusingSpec),
                            ::testing::Values(cpu_f16_plugin_config)),
                        AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPoolV14_CPU_Large_FP16, AvgPoolingV14LayerCPUTest,
                        ::testing::Combine(
                            ::testing::ValuesIn(paramsAvg4D_Large()),
                            ::testing::ValuesIn(inputShapes4D_Large()),
                            ::testing::ValuesIn(inpOutPrecision()),
                            ::testing::Values(false),
                            ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                            ::testing::Values(emptyFusingSpec),
                            ::testing::Values(cpu_f16_plugin_config)),
                        AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_4D_FP16, PoolingLayerCPUTest,
                        ::testing::Combine(
                            ::testing::ValuesIn(paramsAvg4D()),
                            ::testing::ValuesIn(inputShapes4D()),
                            ::testing::ValuesIn(inpOutPrecision()),
                            ::testing::Values(false),
                            ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                            ::testing::Values(emptyFusingSpec),
                            ::testing::Values(cpu_f16_plugin_config)),
                        PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_AvgPool_CPU_Large_FP16, PoolingLayerCPUTest,
                        ::testing::Combine(
                            ::testing::ValuesIn(paramsAvg4D_Large()),
                            ::testing::ValuesIn(inputShapes4D_Large()),
                            ::testing::ValuesIn(inpOutPrecision()),
                            ::testing::Values(false),
                            ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                            ::testing::Values(emptyFusingSpec),
                            ::testing::Values(cpu_f16_plugin_config)),
                        PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPool_CPU_5D_FP16, PoolingLayerCPUTest,
                         ::testing::Combine(
                             ::testing::ValuesIn(paramsMax5D()),
                             ::testing::ValuesIn(inputShapes5D()),
                             ::testing::ValuesIn(inpOutPrecision()),
                             ::testing::Values(false),
                             ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                             ::testing::Values(emptyFusingSpec),
                             ::testing::Values(cpu_f16_plugin_config)),
                         PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_5D_FP16, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV85D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_5D_FP16, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV85D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_5D_FP16_Ceil_Torch, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV145D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn(inpOutPrecision()),
                                 ::testing::ValuesIn(filterCPUInfoForDeviceWithFP16(vecCpuConfigs)),
                                 ::testing::Values(cpu_f16_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPool_CPU_3D, PoolingLayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMax3D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(false),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_3D)),
                                 ::testing::Values(emptyFusingSpec),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_3D, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV83D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_3D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_3D, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV83D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_3D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_3D_Ceil_Torch, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV143D()),
                                 ::testing::ValuesIn(inputShapes3D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_3D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPool_CPU_5D, PoolingLayerCPUTest,
                         ::testing::Combine(
                             ::testing::ValuesIn(paramsMax5D()),
                             ::testing::ValuesIn(inputShapes5D()),
                             ::testing::ValuesIn((inpOutPrecision())),
                             ::testing::Values(false),
                             ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                             ::testing::Values(emptyFusingSpec),
                             ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         PoolingLayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_5D, MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV85D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_5D, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV85D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14CeilTorch_CPU_5D, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV145D()),
                                 ::testing::ValuesIn(inputShapes5D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfoForDevice(vecCpuConfigsFusing_5D)),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

// Dilated include-padding AvgPool-16 with CEIL_TORCH (#39847): kernel 2, dilation 4, stride 2, pads 3/2 on a
// 1x1xN input of ones. Windows start at -3, -1, 1 with taps (-3, 1), (-1, 3), (1, 5).
// N = 3: the middle window holds only explicit padding, so its average is 0 (not 0/0 = NaN), and tap 5 of the
// last window is ceil overhang, so that window is divided by 1. N = 4: every window holds one input value and
// one padding position. Expected values are explicit so the check does not depend on a reference implementation.
std::shared_ptr<ov::Model> dilated_avg_pool_model(const ov::PartialShape& shape,
                                                  ov::element::Type type = ov::element::f32) {
    auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
    auto pool = std::make_shared<ov::op::v16::AvgPool>(input,
                                                       ov::Strides{2},
                                                       ov::Strides{4},
                                                       ov::Shape{3},
                                                       ov::Shape{2},
                                                       ov::Shape{2},
                                                       false,
                                                       ov::op::RoundingType::CEIL_TORCH,
                                                       ov::op::PadType::EXPLICIT);
    return std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{input});
}

template <typename T = float>
std::vector<T> infer_on_ones(ov::InferRequest& request, std::size_t size) {
    ov::Tensor input(ov::element::from<T>(), ov::Shape{1, 1, size});
    std::fill_n(input.data<T>(), input.get_size(), T{1});
    request.set_input_tensor(input);
    request.infer();
    const auto output = request.get_output_tensor();
    const auto* values = output.data<const T>();
    return {values, values + output.get_size()};
}

TEST(AvgPoolingV16CeilTorchCPUTest, smoke_DilatedEmptyWindowStatic) {
    ov::Core core;
    auto compiled =
        core.compile_model(dilated_avg_pool_model({1, 1, 3}), "CPU", {ov::hint::inference_precision(ov::element::f32)});
    auto request = compiled.create_infer_request();
    EXPECT_EQ(infer_on_ones(request, 3), (std::vector<float>{0.5F, 0.0F, 1.0F}));
}

TEST(AvgPoolingV16CeilTorchCPUTest, smoke_DilatedEmptyWindowDynamic) {
    ov::Core core;
    auto compiled = core.compile_model(dilated_avg_pool_model({1, 1, -1}),
                                       "CPU",
                                       {ov::hint::inference_precision(ov::element::f32)});
    auto request = compiled.create_infer_request();
    EXPECT_EQ(infer_on_ones(request, 3), (std::vector<float>{0.5F, 0.0F, 1.0F}));
    EXPECT_EQ(infer_on_ones(request, 4), (std::vector<float>{0.5F, 0.5F, 0.5F}));
    EXPECT_EQ(infer_on_ones(request, 3), (std::vector<float>{0.5F, 0.0F, 1.0F}));
}

// f64 pools are corrected too: the pass runs before CPU lowers f64 to f32. Without it the last window is divided
// by 2 (0.5 instead of 1).
TEST(AvgPoolingV16CeilTorchCPUTest, smoke_DilatedEmptyWindowStaticF64) {
    ov::Core core;
    auto compiled = core.compile_model(dilated_avg_pool_model({1, 1, 3}, ov::element::f64),
                                       "CPU",
                                       {ov::hint::inference_precision(ov::element::f32)});
    auto request = compiled.create_infer_request();
    EXPECT_EQ(infer_on_ones<double>(request, 3), (std::vector<double>{0.5, 0.0, 1.0}));
}

TEST(AvgPoolingV16CeilTorchCPUTest, smoke_DilatedEmptyWindowDynamicF64) {
    ov::Core core;
    auto compiled = core.compile_model(dilated_avg_pool_model({1, 1, -1}, ov::element::f64),
                                       "CPU",
                                       {ov::hint::inference_precision(ov::element::f32)});
    auto request = compiled.create_infer_request();
    EXPECT_EQ(infer_on_ones<double>(request, 3), (std::vector<double>{0.5, 0.0, 1.0}));
    EXPECT_EQ(infer_on_ones<double>(request, 4), (std::vector<double>{0.5, 0.5, 0.5}));
}
}  // namespace
}  // namespace Pooling
}  // namespace test
}  // namespace ov

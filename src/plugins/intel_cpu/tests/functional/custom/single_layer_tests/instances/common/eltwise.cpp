// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/eltwise.hpp"
#include "openvino/op/exp.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/fusing_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Eltwise {
const auto params_4D =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_4D())),
                                          ::testing::ValuesIn(eltwiseOpTypesBinInp()),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_MemOrder, EltwiseLayerCPUTest, params_4D, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_Snippets =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_4D())),
                                          ::testing::ValuesIn(eltwiseOpTypesBinInpSnippets()),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(additional_config()[0])),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(true));
INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_MemOrder_Snippets, EltwiseLayerCPUTest, params_4D_Snippets, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_emptyCPUSpec =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_4D())),
                                          ::testing::ValuesIn(eltwiseOpTypesDiffInp()),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::Values(emptyCPUSpec),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_emptyCPUSpec, EltwiseLayerCPUTest, params_4D_emptyCPUSpec, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_5D())),
                                          ::testing::ValuesIn(eltwiseOpTypesBinInp()),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D_MemOrder, EltwiseLayerCPUTest, params_5D, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D_emptyCPUSpec =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_5D())),
                                          ::testing::ValuesIn(eltwiseOpTypesDiffInp()),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::Values(emptyCPUSpec),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D, EltwiseLayerCPUTest, params_5D_emptyCPUSpec, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_1D_constant_mode = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_4D_1D())),
                       ::testing::Values(ov::test::utils::EltwiseTypes::ADD, ov::test::utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::ValuesIn(netType()),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D_1D_Constant_mode())),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_1D_Constant, EltwiseLayerCPUTest, params_4D_1D_constant_mode, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_1D_parameter_mode = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_4D_1D())),
                       ::testing::Values(ov::test::utils::EltwiseTypes::ADD, ov::test::utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::ValuesIn(netType()),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D_1D_Parameter_mode())),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_1D_Parameter, EltwiseLayerCPUTest, params_4D_1D_parameter_mode, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D_1D_constant = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_5D_1D())),
                       ::testing::Values(ov::test::utils::EltwiseTypes::ADD, ov::test::utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::ValuesIn(netType()),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_1D_constant())),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D_1D_Constant, EltwiseLayerCPUTest, params_5D_1D_constant, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D_1D_parameter = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_5D_1D())),
                       ::testing::Values(ov::test::utils::EltwiseTypes::ADD, ov::test::utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::ValuesIn(netType()),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D_1D_parameter())),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D_1D_Parameter, EltwiseLayerCPUTest, params_5D_1D_parameter, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_dyn_const =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(inShapes_4D_dyn_const()),
                                          ::testing::ValuesIn(eltwiseOpTypesBinInp()),
                                          ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_MemOrder_dyn_const, EltwiseLayerCPUTest, params_4D_dyn_const, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_dyn_param =
    ::testing::Combine(::testing::Combine(::testing::Values(inShapes_4D_dyn_param()),
                                          ::testing::ValuesIn(eltwiseOpTypesBinDyn()),
                                          ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_MemOrder_dyn_param, EltwiseLayerCPUTest, params_4D_dyn_param, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D_dyn_const =
    ::testing::Combine(::testing::Combine(::testing::Values(inShapes_5D_dyn_const()),
                                          ::testing::ValuesIn(eltwiseOpTypesBinInp()),
                                          ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D_MemOrder_dyn_const, EltwiseLayerCPUTest, params_5D_dyn_const, EltwiseLayerCPUTest::getTestCaseName);

const auto params_5D_dyn_param =
    ::testing::Combine(::testing::Combine(::testing::Values(inShapes_5D_dyn_param()),
                                          ::testing::ValuesIn(eltwiseOpTypesBinDyn()),
                                          ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                                          ::testing::ValuesIn(opTypes()),
                                          ::testing::ValuesIn(netType()),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::element::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::ValuesIn(additional_config())),
                       ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D())),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_5D_MemOrder_dyn_param, EltwiseLayerCPUTest, params_5D_dyn_param, EltwiseLayerCPUTest::getTestCaseName);

const auto params_fma_4D = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_fusing_4D())),
                       ::testing::Values(utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_4D())),
    ::testing::ValuesIn({fusingMultiplyAddPerChannel}),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_fma_4D, EltwiseLayerCPUTest, params_fma_4D, EltwiseLayerCPUTest::getTestCaseName);

const auto params_fma_5D = ::testing::Combine(
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inShapes_fusing_5D())),
                       ::testing::Values(utils::EltwiseTypes::MULTIPLY),
                       ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                       ::testing::ValuesIn(opTypes()),
                       ::testing::Values(ElementType::f32),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::element::dynamic),
                       ::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(additional_config())),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams_5D())),
    ::testing::ValuesIn({fusingMultiplyAddPerChannel}),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_fma_5D, EltwiseLayerCPUTest, params_fma_5D, EltwiseLayerCPUTest::getTestCaseName);

static const std::vector<std::vector<InputShape>> bitwise_in_shapes_4D = {
    // operations with scalar for nchw
    {
        {
            {1, -1, -1, -1},
            {
                {1, 3, 2, 2},
                {1, 3, 1, 1}
            }
        },
        {{1, 3, 2, 2}, {{1, 3, 2, 2}}}
    },
    // operations with vector for nchw
    {
        {
            {1, -1, -1, -1},
            {
                {1, 64, 2, 2},
                {1, 64, 1, 1}
            }
        },
        {{1, 64, 2, 2}, {{1, 64, 2, 2}}}
    },
};

static const std::vector<std::vector<InputShape>> bitwise_in_shapes_2D_broadcast = {
    {{{1, -1}, {{1, 64}, {1, 1}}}, {{1, 64}, {{1, 64}}}},
    {{{-1, -1}, {{32, 256}, {1, 1}}}, {{32, 256}, {{32, 256}}}},
};

static std::string bitwiseExpectedPrimitive() {
#if defined(OPENVINO_ARCH_ARM64)
    return "jit";
#else
    return {};
#endif
}

static std::string bitwiseI32ExpectedPrimitive() {
#if defined(OPENVINO_ARCH_ARM64)
    return "jit.+$/";
#else
    return "*_I32";
#endif
}

static const std::vector<CPUSpecificParams>& bitwiseCpuParams() {
    static const std::vector<CPUSpecificParams> params = {
        CPUSpecificParams({nhwc, nhwc}, {nhwc}, {}, bitwiseExpectedPrimitive()),
        CPUSpecificParams({nchw, nchw}, {nchw}, {}, bitwiseExpectedPrimitive())};
    return params;
}
static const std::vector<CPUSpecificParams>& bitwiseCpuParamsI32() {
    static const std::vector<CPUSpecificParams> params = {
        CPUSpecificParams({nhwc, nhwc}, {nhwc}, {}, bitwiseI32ExpectedPrimitive()),
        CPUSpecificParams({nchw, nchw}, {nchw}, {}, bitwiseI32ExpectedPrimitive())};
    return params;
}
static const std::vector<CPUSpecificParams>& bitwiseNotCpuParams() {
    static const std::vector<CPUSpecificParams> params = {
        CPUSpecificParams({nhwc}, {nhwc}, {}, bitwiseExpectedPrimitive()),
        CPUSpecificParams({nchw}, {nchw}, {}, bitwiseExpectedPrimitive())};
    return params;
}
static const std::vector<CPUSpecificParams>& bitwiseNotCpuParamsI32() {
    static const std::vector<CPUSpecificParams> params = {
        CPUSpecificParams({nhwc}, {nhwc}, {}, bitwiseI32ExpectedPrimitive()),
        CPUSpecificParams({nchw}, {nchw}, {}, bitwiseI32ExpectedPrimitive())};
    return params;
}

static const std::vector<CPUSpecificParams>& bitwiseBroadcastCpuParams() {
    static const std::vector<CPUSpecificParams> params = {CPUSpecificParams({}, {}, {}, bitwiseExpectedPrimitive())};
    return params;
}

const auto params_4D_bitwise = ::testing::Combine(
    ::testing::Combine(
        ::testing::ValuesIn(bitwise_in_shapes_4D),
        ::testing::ValuesIn({ov::test::utils::EltwiseTypes::BITWISE_AND,
                             ov::test::utils::EltwiseTypes::BITWISE_OR,
                             ov::test::utils::EltwiseTypes::BITWISE_XOR}),
        ::testing::ValuesIn(secondaryInputTypes()),
        ::testing::ValuesIn({ov::test::utils::OpType::VECTOR}),
        ::testing::ValuesIn({ov::element::Type_t::i8, ov::element::Type_t::u8, ov::element::Type_t::i32}),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::Values(ov::AnyMap())),
    ::testing::ValuesIn(bitwiseCpuParams()),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_Bitwise, EltwiseLayerCPUTest, params_4D_bitwise, EltwiseLayerCPUTest::getTestCaseName);

const auto params_2D_bitwise_broadcast =
    ::testing::Combine(::testing::Combine(::testing::ValuesIn(bitwise_in_shapes_2D_broadcast),
                                          ::testing::ValuesIn({ov::test::utils::EltwiseTypes::BITWISE_AND,
                                                               ov::test::utils::EltwiseTypes::BITWISE_OR,
                                                               ov::test::utils::EltwiseTypes::BITWISE_XOR}),
                                          ::testing::ValuesIn(secondaryInputTypes()),
                                          ::testing::ValuesIn({ov::test::utils::OpType::VECTOR}),
                                          ::testing::ValuesIn({ov::element::Type_t::i8, ov::element::Type_t::u8}),
                                          ::testing::Values(ov::element::Type_t::dynamic),
                                          ::testing::Values(ov::element::Type_t::dynamic),
                                          ::testing::Values(ov::test::utils::DEVICE_CPU),
                                          ::testing::Values(ov::AnyMap())),
                       ::testing::ValuesIn(bitwiseBroadcastCpuParams()),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_2D_Bitwise_i8u8_Broadcast,
                         EltwiseLayerCPUTest,
                         params_2D_bitwise_broadcast,
                         EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_bitwise_i32 = ::testing::Combine(
    ::testing::Combine(
        ::testing::ValuesIn(bitwise_in_shapes_4D),
        ::testing::ValuesIn({ov::test::utils::EltwiseTypes::BITWISE_AND,
                             ov::test::utils::EltwiseTypes::BITWISE_OR,
                             ov::test::utils::EltwiseTypes::BITWISE_XOR}),
        ::testing::ValuesIn(secondaryInputTypes()),
        ::testing::ValuesIn({ov::test::utils::OpType::VECTOR}),
        ::testing::ValuesIn({ov::element::Type_t::i16, ov::element::Type_t::u16, ov::element::Type_t::u32}),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::Values(ov::AnyMap())),
    ::testing::ValuesIn(bitwiseCpuParamsI32()),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_Bitwise_i32, EltwiseLayerCPUTest, params_4D_bitwise_i32, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_bitwise_NOT = ::testing::Combine(
    ::testing::Combine(
        ::testing::ValuesIn(bitwise_in_shapes_4D),
        ::testing::ValuesIn({ov::test::utils::EltwiseTypes::BITWISE_NOT}),
        ::testing::ValuesIn({ov::test::utils::InputLayerType::CONSTANT}),
        ::testing::ValuesIn({ov::test::utils::OpType::VECTOR}),
        ::testing::ValuesIn({ov::element::Type_t::i8, ov::element::Type_t::u8, ov::element::Type_t::i32}),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::Values(ov::AnyMap())),
    ::testing::ValuesIn(bitwiseNotCpuParams()),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_Bitwise_NOT, EltwiseLayerCPUTest, params_4D_bitwise_NOT, EltwiseLayerCPUTest::getTestCaseName);

const auto params_4D_bitwise_NOT_i32 = ::testing::Combine(
    ::testing::Combine(
        ::testing::ValuesIn(bitwise_in_shapes_4D),
        ::testing::ValuesIn({ov::test::utils::EltwiseTypes::BITWISE_NOT}),
        ::testing::ValuesIn({ov::test::utils::InputLayerType::CONSTANT}),
        ::testing::ValuesIn({ov::test::utils::OpType::VECTOR}),
        ::testing::ValuesIn({ov::element::Type_t::i16}),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::element::Type_t::dynamic),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::Values(ov::AnyMap())),
    ::testing::ValuesIn(bitwiseNotCpuParamsI32()),
    ::testing::Values(emptyFusingSpec),
    ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_CompareWithRefs_4D_Bitwise_NOT_i32, EltwiseLayerCPUTest, params_4D_bitwise_NOT_i32, EltwiseLayerCPUTest::getTestCaseName);

TEST(EltwiseExpBoundaryCPUTest, smoke_ExpNearFltMaxRange) {
    // Values in [127.5 * ln(2), ln(FLT_MAX)) have n = round(x / ln(2)) == 128,
    // where 2^128 overflows fp32 even though exp(x) <= FLT_MAX is finite.
    // Also verify special values (-inf, +inf, NaN) are preserved.
    const std::vector<float> input_data = {
        -std::numeric_limits<float>::infinity(),
        -100.0f, -88.0f, -1.0f, 0.0f, 1.0f, 88.0f,
        88.376266f, 88.3763f, 88.4f, 88.5f, 88.6f, 88.7f, 88.7228f, 88.72283f,
        88.72285f, 89.0f, 100.0f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{input_data.size()});
    auto exp_node = std::make_shared<ov::op::v0::Exp>(param);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{exp_node}, ov::ParameterVector{param});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_CPU,
                                       {ov::hint::inference_precision(ov::element::f32)});
    auto infer_request = compiled.create_infer_request();

    ov::Tensor input_tensor(ov::element::f32, ov::Shape{input_data.size()});
    std::copy(input_data.begin(), input_data.end(), input_tensor.data<float>());
    infer_request.set_input_tensor(input_tensor);
    infer_request.infer();

    const auto output_tensor = infer_request.get_output_tensor();
    const float* out = output_tensor.data<const float>();

    for (size_t i = 0; i < input_data.size(); ++i) {
        const float x = input_data[i];
        const float ref = std::exp(x);
        if (std::isnan(ref)) {
            EXPECT_TRUE(std::isnan(out[i]))
                << "Expected NaN for x=" << x << ", got " << out[i];
        } else if (std::isinf(ref)) {
            EXPECT_TRUE(std::isinf(out[i]) && out[i] > 0.0f)
                << "Expected +inf for x=" << x << ", got " << out[i];
        } else if (ref == 0.0f || x < -87.33655f) {
            EXPECT_NEAR(out[i], ref, 1e-37f) << "Mismatch at x=" << x;
        } else {
            ASSERT_TRUE(std::isfinite(out[i]))
                << "Unexpected non-finite output for x=" << x << ": got " << out[i] << ", expected " << ref;
            const float rel_err = std::abs(out[i] - ref) / ref;
            EXPECT_LT(rel_err, 1e-5f)
                << "Relative error too large for x=" << x << ": got " << out[i] << ", expected " << ref;
        }
    }
}

}  // namespace Eltwise
}  // namespace test
}  // namespace ov

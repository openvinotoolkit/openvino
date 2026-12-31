// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <limits>

#include "custom/single_layer_tests/classes/activation.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/precision_support.h"
#include "common_test_utils/test_enums.hpp"

using namespace CPUTestUtils;
using namespace ov::test::utils;

namespace ov {
namespace test {
namespace Activation {
namespace {

const std::vector<ov::element::Type>& netPrc() {
    static const std::vector<ov::element::Type> netPrc {
        ov::element::f32,
        ov::element::bf16,
    };

    return netPrc;
}

const std::map<ActivationTypes, std::vector<std::vector<float>>>& activationTypesBlocked() {
    static const std::map<ActivationTypes, std::vector<std::vector<float>>> activationTypesBlocked {
        {Mish,        {{}}},
        {SoftSign,    {{}}}
    };

    return activationTypesBlocked;
}

const std::vector<CPUSpecificParams>& cpuParams3Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams3Dblocked {
        CPUSpecificParams({nCw16c}, {nCw16c}, {}, {}),
    };

    return cpuParams3Dblocked;
}

const auto blockedCases3D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesBlocked())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation3D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, blockedCases3D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (2D) ============= */
const std::vector<CPUSpecificParams>& cpuParams4Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams4Dblocked {
        CPUSpecificParams({nChw16c}, {nChw16c}, {}, {}),
    };

    return cpuParams4Dblocked;
}

const auto basicCases4D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic4D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams4Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation4D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, basicCases4D, ActivationLayerCPUTest::getTestCaseName);

// Keep both block sizes instead of ISA-filtering them: reference execution must work without a matching JIT ISA.
INSTANTIATE_TEST_SUITE_P(smoke_Activation_BlockedFallback_CPU, ActivationLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(std::vector<std::vector<ov::Shape>>{{{2, 17, 5, 4}}})),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Mish, std::vector<float>{}),
                          std::make_pair(SoftSign, std::vector<float>{}),
                          std::make_pair(Log, std::vector<float>{})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(CPUSpecificParams({nChw8c}, {nChw8c}, {}, {}),
                          CPUSpecificParams({nChw16c}, {nChw16c}, {}, {})),
        ::testing::Values(false)),
    ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (3D) ============= */
const std::vector<CPUSpecificParams>& cpuParams5Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams5Dblocked {
        CPUSpecificParams({nCdhw16c}, {nCdhw16c}, {}, {}),
    };

    return cpuParams5Dblocked;
}

const auto basicCases5D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic5D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams5Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation5D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, basicCases5D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Clamp with NaN and inf ============= */
// NaN must be propagated, +-inf is clamped to the bounds
class ClampNanLayerCPUTest : public ActivationLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        data[0] = std::numeric_limits<float>::quiet_NaN();
        data[1] = -std::numeric_limits<float>::quiet_NaN();
        data[2] = std::numeric_limits<float>::infinity();
        data[3] = -std::numeric_limits<float>::infinity();
    }
};

TEST_P(ClampNanLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_ClampNan_CPU, ClampNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Clamp, std::vector<float>{-2.0f, 2.0f})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false)),
    ClampNanLayerCPUTest::getTestCaseName);

/* ============= Exp with NaN and inf ============= */
// exp(NaN) must stay NaN, exp(+inf) is +inf and exp(-inf) is 0
class ExpNanLayerCPUTest : public ActivationLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        data[0] = std::numeric_limits<float>::quiet_NaN();
        data[1] = -std::numeric_limits<float>::quiet_NaN();
        data[2] = std::numeric_limits<float>::infinity();
        data[3] = -std::numeric_limits<float>::infinity();
    }

    // The generic comparison skips elements that are NaN or infinite in both results,
    // so the special values are checked exactly.
    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ActivationLayerCPUTest::compare(expected, actual);
        const auto* out = actual[0].data<const float>();
        EXPECT_TRUE(std::isnan(out[0])) << "exp(NaN) is " << out[0];
        EXPECT_TRUE(std::isnan(out[1])) << "exp(-NaN) is " << out[1];
        EXPECT_EQ(out[2], std::numeric_limits<float>::infinity());
        EXPECT_EQ(out[3], 0.0f);
    }
};

TEST_P(ExpNanLayerCPUTest, CompareWithRefs) {
    run();
    if (std::get<7>(GetParam())) {
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", ov::intel_cpu::hasAvx2Support() ? 1 : 0);
    }
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_ExpNan_CPU, ExpNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Exp, std::vector<float>{})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false, true)),
    ExpNanLayerCPUTest::getTestCaseName);

/* ============= Sigmoid with NaN and inf ============= */
class SigmoidNanLayerCPUTest : public ActivationLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        data[0] = std::numeric_limits<float>::quiet_NaN();
        data[1] = -std::numeric_limits<float>::quiet_NaN();
        data[2] = std::numeric_limits<float>::infinity();
        data[3] = -std::numeric_limits<float>::infinity();
        data[4] = 0.0f;
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ActivationLayerCPUTest::compare(expected, actual);
        const auto* out = actual[0].data<const float>();
        EXPECT_TRUE(std::isnan(out[0])) << "sigmoid(NaN) is " << out[0];
        EXPECT_TRUE(std::isnan(out[1])) << "sigmoid(-NaN) is " << out[1];
        EXPECT_EQ(out[2], 1.0f);
        EXPECT_EQ(out[3], 0.0f);
        EXPECT_EQ(out[4], 0.5f);
    }
};

TEST_P(SigmoidNanLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_SigmoidNan_CPU, SigmoidNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Sigmoid, std::vector<float>{})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false)),
    SigmoidNanLayerCPUTest::getTestCaseName);

}  // namespace
}  // namespace Activation
}  // namespace test
}  // namespace ov

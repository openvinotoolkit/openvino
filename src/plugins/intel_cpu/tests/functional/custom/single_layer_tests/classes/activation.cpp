// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <limits>

#include "activation.hpp"
#include "gtest/gtest.h"
#include "internal_properties.hpp"
#include "openvino/core/type/float4_e2m1.hpp"
#include "openvino/core/type/float8_e4m3.hpp"
#include "openvino/core/type/float8_e5m2.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils/cpu_test_utils.hpp"
#include "common_test_utils/node_builders/activation.hpp"
#include "shared_test_classes/single_op/activation.hpp"
#if defined(OPENVINO_ARCH_RISCV64)
#   include "nodes/kernels/riscv64/cpu_isa_traits.hpp"
#endif

using namespace CPUTestUtils;
using namespace ov::test::utils;

namespace ov {
namespace test {
std::string ActivationLayerCPUTest::getTestCaseName(const testing::TestParamInfo<ActivationLayerCPUTestParamSet> &obj) {
    const auto& [inputShapes, activationShapes, activationTypeAndConstValue, netPrecision, inPrecision, outPrecision,
                 cpuParams, enforceSnippets] = obj.param;
    std::ostringstream result;
    result << activationNames[activationTypeAndConstValue.first] << "_";
    if (inputShapes.front().first.size() != 0) {
        result << "IS=(";
        for (const auto &shape : inputShapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result.seekp(-1, result.cur);
        result << ")_";
    }
    result << "TS=";
    for (const auto& shape : inputShapes) {
        for (const auto& item : shape.second) {
            result << ov::test::utils::vec2str(item) << "_";
        }
    }
    result << "AS=" << ov::test::utils::vec2str(activationShapes) << "_";
    result << "ConstantsValue=" << ov::test::utils::vec2str(activationTypeAndConstValue.second) << "_";
    result << "netPRC=" << netPrecision.to_string() << "_";
    result << "inPRC=" << inPrecision.to_string() << "_";
    result << "outPRC=" << outPrecision.to_string() << "_";
    result << CPUTestUtils::CPUTestsBase::getTestCaseName(cpuParams);
    result << "_enforceSnippets=" << enforceSnippets;

    return result.str();
}

void ActivationLayerCPUTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    int32_t startFrom = 0;
    uint32_t range = 0;
    int32_t resolution = 0;

    if (activationType == utils::ActivationTypes::Exp) {
        if (netPrecision == ov::element::bf16) {
            startFrom = 0;
            range = 2;
        } else {
            startFrom = -10;
            range = 25;
        }
        resolution = 32768;
    } else if (activationType == utils::ActivationTypes::Acosh) {
        startFrom = 2;
        range = 2;
        resolution = 128;
    } else if (activationType == utils::ActivationTypes::Acos ||
               activationType == utils::ActivationTypes::Asin ||
               activationType == utils::ActivationTypes::Atanh ||
               activationType == utils::ActivationTypes::ErfInv) {
        // range [-1, 1] is required; edge values ±1 and |x|>1 are injected explicitly below
        startFrom = -1;
        range = 2;
        resolution = 128;
    } else if (activationType == utils::ActivationTypes::LogicalNot) {
        startFrom = 0;
        range = 2;
        resolution = 1;
    } else if (activationType == utils::ActivationTypes::RoundHalfAwayFromZero ||
               activationType == utils::ActivationTypes::RoundHalfToEven) {
        startFrom = -10;
        range = 20;
        resolution = 4;
    } else {
        startFrom = 0;
        range = 15;
        resolution = 32768;
    }
    inputs.clear();
    const auto& funcInputs = function->inputs();
    for (size_t i = 0; i < funcInputs.size(); ++i) {
        const auto& funcInput = funcInputs[i];
        ov::Tensor tensor;
        if (funcInput.get_element_type().is_real()) {
            ov::test::utils::InputGenerateData in_data;
            in_data.start_from = startFrom;
            in_data.range = range;
            in_data.resolution = resolution;
            tensor = ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i], in_data);
            // cover Sign NAN test case
            if ((activationType == utils::ActivationTypes::Sign) && funcInput.get_element_type() == ov::element::f32) {
                static_cast<float*>(tensor.data())[0] = std::numeric_limits<float>::quiet_NaN();
            } else if ((activationType == utils::ActivationTypes::Floor ||
                        activationType == utils::ActivationTypes::Ceiling) &&
                       funcInput.get_element_type() == ov::element::f32) {
                auto inject = [&](size_t idx, float val) {
                    if (idx < tensor.get_size()) {
                        static_cast<float*>(tensor.data())[idx] = val;
                    }
                };
                inject(0, -1.25f);
                inject(1, -0.25f);
                inject(2, 0.25f);
                inject(3, -2147483904.0f);
                inject(4, 2147483904.0f);
                inject(5, std::numeric_limits<float>::infinity());
                inject(6, -std::numeric_limits<float>::infinity());
                inject(7, std::numeric_limits<float>::quiet_NaN());
            } else if (activationType == utils::ActivationTypes::ErfInv && funcInput.get_element_type().is_real()) {
                const auto sz = tensor.get_size();
                auto inject = [&](size_t idx, float val) {
                    if (idx >= sz) return;
                    switch (funcInput.get_element_type()) {
                    case ov::element::f32:  static_cast<float*>(tensor.data())[idx]          = val; break;
                    case ov::element::f64:  static_cast<double*>(tensor.data())[idx]         = val; break;
                    case ov::element::f16:  static_cast<ov::float16*>(tensor.data())[idx]    = val; break;
                    case ov::element::bf16: static_cast<ov::bfloat16*>(tensor.data())[idx]   = val; break;
                    default: break;
                    }
                };
                inject(0,  1.0f);
                inject(1, -1.0f);
                inject(2,  2.0f);
                inject(3, -1.5f);
            } else if ((activationType == utils::ActivationTypes::IsFinite ||
                        activationType == utils::ActivationTypes::IsInf ||
                        activationType == utils::ActivationTypes::IsNaN) &&
                       funcInput.get_element_type() == ov::element::f32 && tensor.get_size() >= 5) {
                static_cast<float*>(tensor.data())[0] = std::numeric_limits<float>::quiet_NaN(); // nan
                static_cast<float*>(tensor.data())[1] = std::numeric_limits<float>::signaling_NaN(); // nan
                static_cast<float*>(tensor.data())[2] = std::sqrt(-1); // -nan
                static_cast<float*>(tensor.data())[3] = std::numeric_limits<float>::infinity(); // infinite
                static_cast<float*>(tensor.data())[4] = -std::numeric_limits<float>::infinity(); // -infinite
            }
        } else {
            tensor = ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i]);
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
}

void ActivationLayerCPUTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [inputShapes, activationShapes, activationTypeAndConstValue, _netPrecision, inPrecision, outPrecision,
                 cpuParams, enforceSnippets] = this->GetParam();
    netPrecision = _netPrecision;
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    activationType = activationTypeAndConstValue.first;
    auto constantsValue = activationTypeAndConstValue.second;

    inType  = inPrecision;
    outType = outPrecision;
    const auto primitiveType = getPrimitiveType(activationType, inType, inputShapes);
    selectedType = primitiveType.empty() ? "" : primitiveType + "_" + netPrecision.to_string();

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
#    if defined(OPENVINO_ARCH_ARM)
    if (activationType == utils::ActivationTypes::GeluErf) // @todo tmp fallback to ref, gelu erf is disabled for 32bit ARM
        selectedType = std::string("ref_") + netPrecision.to_string();
#    endif
    if ((primitiveType != "jit") &&
        (activationType == utils::ActivationTypes::SoftSign || // @todo not supported by ACL, can be decomposed with transformation
#if defined(OPENVINO_ARCH_ARM)
        activationType == utils::ActivationTypes::GeluTanh ||  // @todo not supported by ACL, can be decomposed with transformation
#endif
        inputShapes.front().first.rank().get_length() > 5))    // @todo tmp fallback to ref, remove after 6D+ ranks are properly supported
        selectedType = std::string("ref_") + netPrecision.to_string();
#else
    if (activationType == utils::ActivationTypes::Log)  // @todo tmp fallback to ref, remove after Log is supported in emitters
        selectedType = std::string("ref_") + netPrecision.to_string();
#endif

    init_input_shapes(inputShapes);

    if (enforceSnippets) {
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK));
    } else {
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
    }

    auto params = std::make_shared<ov::op::v0::Parameter>(netPrecision, inputDynamicShapes.front());
    auto activation = utils::make_activation(params, netPrecision, activationType, activationShapes, constantsValue);
    activation->get_rt_info() = getCPUInfo();
    function = std::make_shared<ov::Model>(ov::OutputVector{activation}, ov::ParameterVector{params}, "Activation");
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (netPrecision == ov::element::f32 && outPrecision == ov::element::f32) {
        abs_threshold = 8e-4;
    }
#endif
    if (netPrecision == ov::element::bf16 && outPrecision == ov::element::f32) {
        abs_threshold = 6e-2;
    }
    if ((activationType == utils::ActivationTypes::Cos || activationType == utils::ActivationTypes::Sin) &&
        (netPrecision == ov::element::f16 || netPrecision == ov::element::bf16 ||
         netPrecision == ov::element::f8e4m3 || netPrecision == ov::element::f8e5m2 ||
         netPrecision == ov::element::f4e2m1) &&
        inPrecision == netPrecision && outPrecision == ov::element::f32) {
        // FP32 inference must still round the Math output before the final conversion to f32.
        checkMathRounding = true;
        configuration[ov::hint::inference_precision.name()] = ov::element::f32;
        // Use a small f32 tolerance (~1e-6, far below 0.5 ULP of f16/bf16/f8/f4) rather than 0
        // so minor libm differences in cosf/sinf do not cause spurious failures while still catching unrounded f32.
        abs_threshold = 1e-6;
        rel_threshold = 1e-6;
    }
}

std::vector<ov::Tensor> ActivationLayerCPUTest::calculate_refs() {
    if (checkMathRounding && (netPrecision == ov::element::f8e4m3 || netPrecision == ov::element::f8e5m2 ||
                              netPrecision == ov::element::f4e2m1)) {
        // Template interpreter does not implement Cos/Sin evaluate for fp8/fp4; compute the rounded reference directly.
        const auto& in = inputs.begin()->second;
        const auto count = in.get_size();
        ov::Tensor out(ov::element::f32, in.get_shape());
        auto* out_data = out.data<float>();
        for (size_t i = 0; i < count; ++i) {
            float x = 0.0f;
            if (netPrecision == ov::element::f8e4m3) {
                x = static_cast<float>(in.data<const ov::float8_e4m3>()[i]);
            } else if (netPrecision == ov::element::f8e5m2) {
                x = static_cast<float>(in.data<const ov::float8_e5m2>()[i]);
            } else {
                const uint8_t byte = static_cast<const uint8_t*>(in.data())[i / 2];
                const uint8_t bits = (i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
                x = static_cast<float>(ov::float4_e2m1::from_bits(bits));
            }
            const float y = activationType == utils::ActivationTypes::Cos ? std::cos(x) : std::sin(x);
            if (netPrecision == ov::element::f8e4m3) {
                out_data[i] = static_cast<float>(ov::float8_e4m3(y));
            } else if (netPrecision == ov::element::f8e5m2) {
                out_data[i] = static_cast<float>(ov::float8_e5m2(y));
            } else {
                out_data[i] = static_cast<float>(ov::float4_e2m1(y));
            }
        }
        return {out};
    }
    auto outputs = SubgraphBaseTest::calculate_refs();
    if (checkMathRounding) {
        // The shared reference promotes f16/bf16 to f32; restore the model's output rounding explicitly.
        for (auto& output : outputs) {
            auto* data = output.data<float>();
            for (size_t i = 0; i < output.get_size(); ++i) {
                data[i] = netPrecision == ov::element::f16 ? static_cast<float>(ov::float16(data[i]))
                                                           : static_cast<float>(ov::bfloat16(data[i]));
            }
        }
    }
    return outputs;
}

std::string ActivationLayerCPUTest::getPrimitiveType(const utils::ActivationTypes& activation_type,
                                                     const ov::element::Type_t& element_type,
                                                     const std::vector<std::pair<ov::PartialShape, std::vector<ov::Shape>>>& input_shapes) const {
#if defined(OV_CPU_WITH_ACL)
#if defined(OPENVINO_ARCH_ARM64)
    if ((element_type == ov::element::f32) &&
        ((activation_type == utils::ActivationTypes::Clamp) ||
        (activation_type == utils::ActivationTypes::Elu) ||
        (activation_type == utils::ActivationTypes::Erf) ||
        (activation_type == utils::ActivationTypes::Exp) ||
        (activation_type == utils::ActivationTypes::Floor) ||
        (activation_type == utils::ActivationTypes::Ceiling) ||
        (activation_type == utils::ActivationTypes::Negative) ||
        (activation_type == utils::ActivationTypes::HSwish) ||
        (activation_type == utils::ActivationTypes::IsInf) ||
        (activation_type == utils::ActivationTypes::HSigmoid) ||
        (activation_type == utils::ActivationTypes::HardSigmoid) ||
        (activation_type == utils::ActivationTypes::IsFinite) ||
        (activation_type == utils::ActivationTypes::IsNaN) ||
        (activation_type == utils::ActivationTypes::Mish) ||
        (activation_type == utils::ActivationTypes::GeluErf) ||
        (activation_type == utils::ActivationTypes::GeluTanh) ||
        (activation_type == utils::ActivationTypes::Relu) ||
        (activation_type == utils::ActivationTypes::Sigmoid) ||
        (activation_type == utils::ActivationTypes::SoftSign) ||
        (activation_type == utils::ActivationTypes::Sqrt) ||
        (activation_type == utils::ActivationTypes::Swish) ||
        (activation_type == utils::ActivationTypes::LogicalNot) ||
        (activation_type == utils::ActivationTypes::Tanh) ||
        (activation_type == utils::ActivationTypes::RoundHalfAwayFromZero) ||
        (activation_type == utils::ActivationTypes::RoundHalfToEven) ||
        (activation_type == utils::ActivationTypes::LeakyRelu) ||
        (activation_type == utils::ActivationTypes::PReLu) ||
        (activation_type == utils::ActivationTypes::ErfInv) ||
        (activation_type == utils::ActivationTypes::SoftPlus))) {
        return "jit";
    }

    if (activation_type == utils::ActivationTypes::Mish) {
        // operation is decomposed and executed by different kernels
        return "";
    }
#endif
    if ((activation_type == utils::ActivationTypes::Erf) ||
       (activation_type == utils::ActivationTypes::ErfInv) ||
       (activation_type == utils::ActivationTypes::Floor) ||
       (activation_type == utils::ActivationTypes::Ceiling) ||
       (activation_type == utils::ActivationTypes::Negative) ||
       (activation_type == utils::ActivationTypes::IsNaN) ||
       (activation_type == utils::ActivationTypes::IsInf) ||
       (activation_type == utils::ActivationTypes::IsFinite) ||
       (activation_type == utils::ActivationTypes::RoundHalfAwayFromZero) ||
       (activation_type == utils::ActivationTypes::RoundHalfToEven)) {
        return "ref";
    }
    return "acl";
#endif
#if defined(OPENVINO_ARCH_RISCV64)
    if (ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::gv)) {
        if ((activation_type == utils::ActivationTypes::Abs) ||
            (activation_type == utils::ActivationTypes::Ceiling) ||
            (activation_type == utils::ActivationTypes::Clamp) ||
            (activation_type == utils::ActivationTypes::Elu) ||
            (activation_type == utils::ActivationTypes::Erf) ||
            (activation_type == utils::ActivationTypes::Exp) ||
            (activation_type == utils::ActivationTypes::Floor) ||
            (activation_type == utils::ActivationTypes::GeluErf) ||
            (activation_type == utils::ActivationTypes::GeluTanh) ||
            (activation_type == utils::ActivationTypes::HSigmoid) ||
            (activation_type == utils::ActivationTypes::HSwish) ||
            (activation_type == utils::ActivationTypes::Mish) ||
            (activation_type == utils::ActivationTypes::IsFinite) ||
            (activation_type == utils::ActivationTypes::IsInf) ||
            (activation_type == utils::ActivationTypes::IsNaN) ||
            (activation_type == utils::ActivationTypes::Negative) ||
            (activation_type == utils::ActivationTypes::LeakyRelu) ||
            (activation_type == utils::ActivationTypes::Relu) ||
            (activation_type == utils::ActivationTypes::RoundHalfAwayFromZero) ||
            (activation_type == utils::ActivationTypes::RoundHalfToEven) ||
            (activation_type == utils::ActivationTypes::PReLu) ||
            (activation_type == utils::ActivationTypes::Sigmoid) ||
            (activation_type == utils::ActivationTypes::SoftSign) ||
            (activation_type == utils::ActivationTypes::Sqrt) ||
            (activation_type == utils::ActivationTypes::Swish) ||
            (activation_type == utils::ActivationTypes::Tanh) ||
            (activation_type == utils::ActivationTypes::ErfInv))
            return "jit";
    }
#endif
    return CPUTestsBase::getPrimitiveType();
}

TEST_P(ActivationLayerCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_RISCV64)
    const auto enforceSnippets = std::get<7>(this->GetParam());
    if (enforceSnippets) {
        size_t expectedSubgraphs = 1;
    #if defined(OPENVINO_ARCH_X86_64)
        expectedSubgraphs = ov::with_cpu_x86_avx2() ? 1 : 0;
    #endif
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", expectedSubgraphs);
    }
#endif
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

void ExpBoundaryLayerCPUTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    // Values in [127.5 * ln(2), ln(FLT_MAX)) have n = round(x / ln(2)) == 128,
    // where 2^128 overflows fp32 even though exp(x) <= FLT_MAX is finite.
    // Values in [ln(FLT_MIN), -125.5 * ln(2)) have n == -126, where 2^(n-1) = 2^-127
    // would underflow to 0 even though exp(x) >= FLT_MIN is normal.
    // Also verify special values (-inf, +inf, NaN) are preserved.
    static const std::vector<float> boundary_values = {
        -std::numeric_limits<float>::infinity(),
        -100.0f, -88.0f, -87.3365f, -87.3f, -87.0f, -86.99f, -86.98f,
        -1.0f, 0.0f, 1.0f, 88.0f,
        88.376266f, 88.3763f, 88.4f, 88.5f, 88.6f, 88.7f, 88.7228f, 88.72283f,
        88.72285f, 89.0f, 100.0f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
    auto& tensor = inputs.begin()->second;
    ASSERT_EQ(tensor.get_size(), boundary_values.size());
    std::copy(boundary_values.begin(), boundary_values.end(), tensor.data<float>());
}

// Generic comparison skips elements that are NaN or inf in both results, so check all values explicitly.
void ExpBoundaryLayerCPUTest::compare(const std::vector<ov::Tensor>& expected,
                                      const std::vector<ov::Tensor>& actual) {
    const auto* in = inputs.begin()->second.data<const float>();
    const auto* exp_data = expected[0].data<const float>();
    const auto* act_data = actual[0].data<const float>();
    ASSERT_EQ(expected[0].get_size(), actual[0].get_size());
    for (size_t i = 0; i < actual[0].get_size(); ++i) {
        const float x = in[i];
        const float ref = exp_data[i];
        if (std::isnan(ref)) {
            EXPECT_TRUE(std::isnan(act_data[i])) << "Expected NaN for x=" << x << ", got " << act_data[i];
        } else if (std::isinf(ref)) {
            EXPECT_TRUE(std::isinf(act_data[i]) && act_data[i] > 0.0f)
                << "Expected +inf for x=" << x << ", got " << act_data[i];
        } else if (std::isinf(x) && x < 0.0f) {
            EXPECT_EQ(act_data[i], 0.0f) << "Expected exact 0 for x=" << x << ", got " << act_data[i];
        } else if (ref == 0.0f || x < -87.33655f) {
            EXPECT_NEAR(act_data[i], ref, 1e-37f) << "Mismatch at x=" << x;
        } else {
            ASSERT_TRUE(std::isfinite(act_data[i]))
                << "Unexpected non-finite output for x=" << x << ": got " << act_data[i] << ", expected " << ref;
            const float rel_err = std::abs(act_data[i] - ref) / ref;
            EXPECT_LT(rel_err, 1e-5f)
                << "Relative error too large for x=" << x << ": got " << act_data[i] << ", expected " << ref;
        }
    }
}

TEST_P(ExpBoundaryLayerCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_RISCV64)
    if (std::get<7>(GetParam())) {
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
    }
#endif
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

namespace Activation {
// list only types supported by eltwise
const std::vector<size_t> activationShapes() {
    return {};
}

const std::map<utils::ActivationTypes, std::vector<std::vector<float>>>& activationTypes() {
    static const std::map<utils::ActivationTypes, std::vector<std::vector<float>>> activationTypes {
        {Sqrt,        {{}}},
        {Sigmoid,     {{}}},
        {Tanh,        {{}}},
        {Relu,        {{}}},
        {Erf,         {{}}},
        {Exp,         {{}}},
        {Clamp,       {{-2.0f, 2.0f}}},
        {Elu,         {{0.1f}}},
        {Floor,       {{}}},
        {Ceiling,     {{}}},
        {Negative,    {{}}},
        {Swish,       {{0.1f}}},
// On arm32 Mish is decomposed
#if !defined(OPENVINO_ARCH_ARM)
        {Mish,        {{}}},
#endif
// On other platforms HSigmoid is decomposed
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_RISCV64)
        {HSigmoid,    {{}}},
#endif
        {HSwish,      {{}}},
        {PReLu,       {{-0.01f}}},
        {LeakyRelu,   {{-0.01f}}},
        {GeluErf,     {{}}},
        {GeluTanh,    {{}}},
        {SoftSign,    {{}}},
        {SoftPlus,    {{}}},
        {IsFinite,    {{}}},
        {IsInf,       {{false, false}, {false, true}, {true, false}, {true, true}}},
        {IsNaN,       {{}}},
        {RoundHalfToEven,       {{}}},
        {RoundHalfAwayFromZero, {{}}},
        {ErfInv,                {{}}},
    };

    return activationTypes;
}

const std::map<utils::ActivationTypes, std::vector<std::vector<float>>>& activationTypesSnippets() {
    static const std::map<utils::ActivationTypes, std::vector<std::vector<float>>> activationTypes {
        {Abs,                   {{}}},
        {Exp,                   {{}}},
        {Ceiling,               {{}}},
        {Clamp,                 {{-2.0f, 2.0f}}},
        {Elu,                   {{0.1f}}},
        {Erf,                   {{}}},
        {Floor,                 {{}}},
        {GeluErf,               {{}}},
        {GeluTanh,              {{}}},
        {Negative,              {{}}},
        {Relu,                  {{}}},
        {HSwish,                {{}}},
        {PReLu,                 {{-0.01f}}},
        {Sqrt,                  {{}}},
        {RoundHalfToEven,       {{}}},
        {RoundHalfAwayFromZero, {{}}},
        {IsFinite,              {{}}},
        {IsInf,                 {{false, false}, {false, true}, {true, false}, {true, true}}},
        {IsNaN,                 {{}}},
#if defined(OPENVINO_ARCH_ARM64) || defined(OPENVINO_ARCH_RISCV64)
        {Mish,                  {{}}},
#endif
        {Sigmoid,               {{}}},
        {Swish,                 {{0.1f}}},
        {Tanh,                  {{}}},
    };

    return activationTypes;
}

const std::vector<ov::element::Type>& netPrc() {
    static const std::vector<ov::element::Type> netPrc{ov::element::f32};

    return netPrc;
}

/* ============= Activation (1D) ============= */
const std::vector<CPUSpecificParams>& cpuParams3D() {
    static const std::vector<CPUSpecificParams> cpuParams3D {
        CPUSpecificParams({nwc}, {nwc}, {}, {}),
        CPUSpecificParams({ncw}, {ncw}, {}, {}),
    };

    return cpuParams3D;
}

const std::vector<std::vector<ov::Shape>>& basic3D() {
    static const std::vector<std::vector<ov::Shape>> basic3D {
        {{2, 4, 4}},
        {{2, 17, 5}},
    };

    return basic3D;
}

/* ============= Activation (2D) ============= */
const std::vector<CPUSpecificParams>& cpuParams4D() {
    static const std::vector<CPUSpecificParams> cpuParams4D {
        CPUSpecificParams({nhwc}, {nhwc}, {}, {}),
        CPUSpecificParams({nchw}, {nchw}, {}, {})
    };

    return cpuParams4D;
}

const std::vector<std::vector<ov::Shape>>& basic4D() {
    static const std::vector<std::vector<ov::Shape>> basic4D {
        {{2, 4, 4, 1}},
        {{2, 17, 5, 4}},
    };

    return basic4D;
}

/* ============= Activation (3D) ============= */
const std::vector<CPUSpecificParams>& cpuParams5D() {
    static const std::vector<CPUSpecificParams> cpuParams5D {
        CPUSpecificParams({ndhwc}, {ndhwc}, {}, {}),
        CPUSpecificParams({ncdhw}, {ncdhw}, {}, {}),
    };

    return cpuParams5D;
}

const std::vector<std::vector<ov::Shape>>& basic5D() {
    static const std::vector<std::vector<ov::Shape>> basic5D {
        {{2, 4, 3, 4, 1}},
        {{2, 17, 7, 5, 4}},
    };

    return basic5D;
}

const std::map<utils::ActivationTypes, std::vector<std::vector<float>>>& activationTypesDynamicMath() {
    static const std::map<utils::ActivationTypes, std::vector<std::vector<float>>> activationTypesDynamicMath {
        {Log,         {{}}},
        {Sign,        {{}}},
        {Acos,        {{}}},
        {Acosh,       {{}}},
        {Asin,        {{}}},
        {Asinh,       {{}}},
        {Atan,        {{}}},
        {Atanh,       {{}}},
        {Cos,         {{}}},
        {Cosh,        {{}}},
        {Tan,         {{}}},
        {HardSigmoid, {{0.2f, 0.5f}}},
        {Selu,        {{1.6732f, 1.0507f}}},
        {Ceiling,     {{}}},
        {SoftSign,    {{}}},
    };

    return activationTypesDynamicMath;
}

const std::vector<ov::element::Type>& netPrecisions() {
    static const std::vector<ov::element::Type> netPrecisions {
        ov::element::f32
    };

    return netPrecisions;
}

const std::vector<CPUSpecificParams>& cpuParamsDynamicMath() {
    static const std::vector<CPUSpecificParams> cpuParamsDynamicMath{CPUSpecificParams({}, {}, {}, {})};

    return cpuParamsDynamicMath;
}

const std::vector<std::vector<InputShape>>& dynamicMathBasic() {
    static const std::vector<std::vector<InputShape>> dynamicMathBasic {
        {{{-1, -1}, {{1, 50}, {5, 128}, {3, 64}}}},
        {{{-1, -1, -1, -1, -1, -1, -1, -1}, {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 3, 2, 3, 2, 3, 2, 3}, {3, 3, 3, 3, 3, 3, 3, 3}}}},
        {{{{1, 5}, 128}, {{1, 128}, {3, 128}, {5, 128}}}},
    };

    return dynamicMathBasic;
}

}  // namespace Activation
}  // namespace test
}  // namespace ov

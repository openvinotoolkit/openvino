// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/*
 * Static fp8 activation quantization (FakeConvert, as in NNCF fp8 W8A8 models) shared by two FCs with fp8 weights:
 *
 *   x -> FakeConvert(s) -> MatMul(fp8 W0) [-> Add(bias)]
 *                       -> MatMul(fp8 W1)
 *
 * On AMX-FP8 the FakeConvert moves into the native f8 x f8 FCs (quantized by the FC with s), or is dropped for the
 * per-token dynamic quantization when DYNAMIC_QUANTIZATION_GROUP_SIZE is set. Covers M == 1 (decode) and M > 1
 * (prefill) on the same compiled model, and f16 with ActivationsScaling (ACTIVATIONS_SCALE_FACTOR, as set by
 * optimum-intel for f16 models): its scale-down Multiply goes to the FC dequantization scale, no Multiply is executed
 * on the FC src in the static mode. Without AMX-FP8 only the ActivationsScaling cases run, for accuracy.
 */
using Fp8StaticQuantFCParams = std::tuple<InputShape,
                                          ov::Shape,          // weights [K, N]
                                          ov::element::Type,  // fp8 type (FakeConvert and weights)
                                          ov::AnyMap>;        // config

class Fp8StaticQuantFC : public testing::WithParamInterface<Fp8StaticQuantFCParams>,
                         virtual public SubgraphBaseTest,
                         public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<Fp8StaticQuantFCParams>& obj) {
        const auto& [shape, weightsShape, fp8Type, config] = obj.param;
        std::ostringstream result;
        result << "IS=" << shape << "_W=" << weightsShape << "_" << fp8Type << "_config=(";
        for (const auto& entry : config) {
            result << entry.first << "=" << entry.second.as<std::string>() << "_";
        }
        result << ")";
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [shape, weightsShape, fp8Type, config] = GetParam();
        configuration.insert(config.begin(), config.end());
        init_input_shapes({shape});
        m_fp8Type = fp8Type;
        const auto dq = config.find(ov::hint::dynamic_quantization_group_size.name());
        m_static = dq == config.end();
        m_activationsScaling = config.count(ov::hint::activations_scale_factor.name()) != 0;

        // activations quantized to fp8 (relative rounding error up to 2^-4 for e4m3, 2^-3 for e5m2)
        const bool isE4M3 = fp8Type == ov::element::f8e4m3;
        abs_threshold = 0.2;
        rel_threshold = isE4M3 ? 0.03 : 0.06;
        const auto dqGroupSize = config.find(ov::hint::dynamic_quantization_group_size.name());
        if (dqGroupSize != config.end() && dqGroupSize->second.as<uint64_t>() != 0) {
            // the dynamic per-token quantization replaces the FakeConvert scale of the reference: the activations
            // are rounded with a different scale, so the deviation from the reference is not only the FC rounding
            abs_threshold = isE4M3 ? 0.4 : 0.6;
        }

        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        // part of the inputs (|x| <= 4) saturate: 4 * s > FP8_MAX
        const float scale = fp8Type == ov::element::f8e4m3 ? 120.0F : 16000.0F;
        const auto fakeConvert = quantizeActivation(x, scale, fp8Type);

        ov::OutputVector outputs;
        for (size_t i = 0; i < 2; i++) {
            const auto weights =
                ov::test::utils::initMatMulDecompressionSubgraph(weightsShape,
                                                                 -1,
                                                                 ov::element::f32,
                                                                 fp8Type,
                                                                 ov::element::f32,
                                                                 ov::element::f32,
                                                                 false,
                                                                 ov::test::utils::DecompressionType::full,
                                                                 ov::test::utils::DecompressionType::empty,
                                                                 false,
                                                                 std::nullopt,
                                                                 i + 1);
            std::shared_ptr<ov::Node> fc = std::make_shared<ov::op::v0::MatMul>(fakeConvert, weights);
            if (i == 0) {
                const auto bias = ov::test::utils::make_constant(ov::element::f32, ov::Shape{weightsShape[1]});
                fc = std::make_shared<ov::op::v1::Add>(fc, bias);
            }
            outputs.push_back(fc);
        }
        function = std::make_shared<ov::Model>(outputs, ov::ParameterVector{x}, "Fp8StaticQuantFC");
    }

    // the static fp8 quantization of the activation, shared by the FCs
    virtual std::shared_ptr<ov::Node> quantizeActivation(const ov::Output<ov::Node>& x,
                                                         float scale,
                                                         ov::element::Type fp8Type) {
        return std::make_shared<ov::op::v13::FakeConvert>(
            x,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {scale}),
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0F}),
            fp8Type);
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input(0);
        ov::test::utils::InputGenerateData data(-4, 8, 64, 1);
        auto t = ov::test::utils::create_and_fill_tensor(input.get_element_type(), targetInputStaticShapes[0], data);
        inputs.insert({input.get_node_shared_ptr(), t});
    }

    void check_results() {
        const auto runtimeModel = compiledModel.get_runtime_model();
        size_t fcCount = 0;
        for (const auto& node : runtimeModel->get_ops()) {
            const auto type = node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (type == "FullyConnected") {
                fcCount++;
                // native: the fp8 weights stay compressed
                EXPECT_EQ(node->get_input_element_type(1), m_fp8Type) << node->get_friendly_name();
                const auto implType = node->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
                EXPECT_NE(implType.find("brgemm"), std::string::npos) << implType;
            }
            // the FakeConvert is neither executed (no Convert to fp8) nor turned into a fp8 FC src; only the
            // weights (constant path) stay fp8
            const auto isFp8 = [](const ov::element::Type& precision) {
                return precision == ov::element::f8e4m3 || precision == ov::element::f8e5m2;
            };
            if (type == "FullyConnected") {
                EXPECT_FALSE(isFp8(node->get_input_element_type(0))) << node->get_friendly_name() << " has a fp8 src";
                if (m_static && !m_srcClamp) {
                    // static: the FC quantizes x itself, nothing elementwise is executed on its src
                    const auto src = node->get_input_node_shared_ptr(0);
                    const auto srcType = src->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
                    EXPECT_TRUE(srcType != "Eltwise" && srcType != "Subgraph")
                        << node->get_friendly_name() << " src is computed by " << srcType << " "
                        << src->get_friendly_name();
                }
            }
            if (type == "Convert" || type == "Eltwise" || type == "Subgraph") {
                for (const auto& output : node->outputs()) {
                    EXPECT_FALSE(isFp8(output.get_element_type()))
                        << type << " " << node->get_friendly_name() << " has a fp8 output";
                }
            }
        }
        EXPECT_EQ(fcCount, 2U);
    }

    [[nodiscard]] bool activationsScaling() const {
        return m_activationsScaling;
    }

    // a Clamp stays on the FC src (see Fp8StaticQuantNarrowClampFC)
    bool m_srcClamp = false;

private:
    ov::element::Type m_fp8Type;
    bool m_static = true;
    bool m_activationsScaling = false;
};

TEST_P(Fp8StaticQuantFC, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!ov::intel_cpu::hasFp8NativeMatmulSupport()) {
        // No native fp8 FC, the FakeConvert is executed: accuracy only. With ActivationsScaling, FakeConvert must be
        // kept for FakeConvertDecomposition in PostSnippets on any platform (its inner LPT would leave a fp8 Eltwise).
        if (!activationsScaling() || !ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
            GTEST_SKIP() << "AMX-FP8 is not supported";
        }
        run();
        return;
    }
    run();
    check_results();
}

/*
 * The decomposed FakeConvert with a Clamp narrower than the fp8 range (it clips outliers), built by hand:
 *
 *   x -> Multiply(s) -> Clamp(-FP8_MAX / 2, FP8_MAX / 2) -> Convert(f8) -> Convert(f32) -> Multiply(1 / s) -> FCs
 *
 * The Clamp stays on x as Clamp(x, lo / s, hi / s), the rest of the chain is removed: the FCs quantize the clipped x
 * (static scale or per token), no fp8 tensor is executed.
 */
class Fp8StaticQuantNarrowClampFC : public Fp8StaticQuantFC {
protected:
    void SetUp() override {
        m_srcClamp = true;
        Fp8StaticQuantFC::SetUp();
    }

    std::shared_ptr<ov::Node> quantizeActivation(const ov::Output<ov::Node>& x,
                                                 float scale,
                                                 ov::element::Type fp8Type) override {
        const double fp8Max = fp8Type == ov::element::f8e4m3 ? 448.0 : 57344.0;
        auto mul = std::make_shared<ov::op::v1::Multiply>(
            x,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {scale}));
        auto clamp = std::make_shared<ov::op::v0::Clamp>(mul, -fp8Max / 2, fp8Max / 2);
        auto toFp8 = std::make_shared<ov::op::v0::Convert>(clamp, fp8Type);
        auto back = std::make_shared<ov::op::v0::Convert>(toFp8, ov::element::f32);
        return std::make_shared<ov::op::v1::Multiply>(
            back,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0F / scale}));
    }
};

TEST_P(Fp8StaticQuantNarrowClampFC, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!ov::intel_cpu::hasFp8NativeMatmulSupport()) {
        GTEST_SKIP() << "AMX-FP8 is not supported";
    }
    run();
    check_results();
}

namespace {

const std::vector<InputShape> inputShapes = {
    // M == 1 (decode) and M > 1 (prefill) on the same compiled model
    {{-1, 256}, {{1, 256}, {17, 256}, {1, 256}}},
    {{1, -1, 256}, {{1, 1, 256}, {1, 33, 256}}},
};

std::vector<ov::AnyMap> configs() {
    std::vector<ov::AnyMap> result;
    for (const auto& precision : {ov::element::f32, ov::element::bf16, ov::element::f16}) {
        // static (the default): quantized by the FC with the FakeConvert scale
        result.push_back({ov::hint::inference_precision(precision)});
        // dynamic: per-token quantization
        result.push_back({ov::hint::inference_precision(precision), ov::hint::dynamic_quantization_group_size(32)});
    }
    // f16 with ActivationsScaling
    result.push_back({ov::hint::inference_precision(ov::element::f16), ov::hint::activations_scale_factor(8.0F)});
    result.push_back({ov::hint::inference_precision(ov::element::f16),
                      ov::hint::activations_scale_factor(8.0F),
                      ov::hint::dynamic_quantization_group_size(32)});
    return result;
}

INSTANTIATE_TEST_SUITE_P(smoke_Fp8StaticQuantFC,
                         Fp8StaticQuantFC,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(ov::Shape{256, 128}),
                                            ::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                                            ::testing::ValuesIn(configs())),
                         Fp8StaticQuantFC::getTestCaseName);

// part of the inputs (|x| > FP8_MAX / (2 * s), e.g. 1.87 for e4m3) are clipped by the Clamp
INSTANTIATE_TEST_SUITE_P(
    smoke_Fp8StaticQuantNarrowClampFC,
    Fp8StaticQuantNarrowClampFC,
    ::testing::Combine(::testing::ValuesIn(inputShapes),
                       ::testing::Values(ov::Shape{256, 128}),
                       ::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                       ::testing::Values(ov::AnyMap{ov::hint::inference_precision(ov::element::f32)},
                                         ov::AnyMap{ov::hint::inference_precision(ov::element::bf16)},
                                         ov::AnyMap{ov::hint::inference_precision(ov::element::bf16),
                                                    ov::hint::dynamic_quantization_group_size(32)})),
    Fp8StaticQuantFC::getTestCaseName);

// The static quantization is kept in the FC rt_info of an exported model, and is applied by the native fp8 FC only:
// importing it with a group size of 0 fails instead of running the FC on the unquantized src
TEST(Fp8StaticQuantFCImport, ZeroGroupSizeRejected) {
    if (!ov::intel_cpu::hasFp8NativeMatmulSupport()) {
        GTEST_SKIP() << "No native fp8 FC (AMX-FP8)";
    }
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto fakeConvert = std::make_shared<ov::op::v13::FakeConvert>(
        x,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {120.0F}),
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0F}),
        ov::element::f8e4m3);
    const auto weights = ov::test::utils::initMatMulDecompressionSubgraph(ov::Shape{256, 128},
                                                                          -1,
                                                                          ov::element::f32,
                                                                          ov::element::f8e4m3,
                                                                          ov::element::f32,
                                                                          ov::element::f32,
                                                                          false,
                                                                          ov::test::utils::DecompressionType::full,
                                                                          ov::test::utils::DecompressionType::empty,
                                                                          false);
    auto fc = std::make_shared<ov::op::v0::MatMul>(fakeConvert, weights);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{x});

    ov::Core core;
    std::stringstream blob;
    core.compile_model(model, ov::test::utils::DEVICE_CPU).export_model(blob);

    {
        // the FakeConvert is in the FC: no Eltwise in front of it
        std::stringstream copy(blob.str());
        const auto imported = core.import_model(copy, ov::test::utils::DEVICE_CPU);
        for (const auto& node : imported.get_runtime_model()->get_ops()) {
            const auto& type = node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            EXPECT_NE(type, "Eltwise");
            EXPECT_NE(type, "Subgraph");
        }
    }
    EXPECT_ANY_THROW(
        core.import_model(blob, ov::test::utils::DEVICE_CPU, {ov::hint::dynamic_quantization_group_size(0)}));
}

}  // namespace

}  // namespace test
}  // namespace ov

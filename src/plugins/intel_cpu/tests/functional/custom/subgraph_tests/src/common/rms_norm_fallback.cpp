// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/sqrt.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

struct RMSNormFallbackParams {
    std::string name;
    ov::Shape data_shape;
    ov::Shape gain_shape;
    float gain;
    float eps;
    float data_value;
    size_t expected_rms_nodes;
};

// x * 1/Sqrt(ReduceMean(x^2) + eps) * gain, for shapes and values where the fused RMS node must either
// fall back to the decomposition or keep the decomposed numerics
class RMSNormFallbackCPUTest : public SubgraphBaseTest, public testing::WithParamInterface<RMSNormFallbackParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSNormFallbackParams>& obj) {
        return obj.param.name;
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f32});
        const auto& p = GetParam();
        init_input_shapes(static_shapes_to_test_representation({p.data_shape}));

        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto pow = std::make_shared<ov::op::v1::Power>(
            x,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{2.0F}));
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(
            pow,
            utils::make_constant(ov::element::i32, ov::Shape{1}, std::vector<int>{-1}),
            true);
        auto add_eps = std::make_shared<ov::op::v1::Add>(
            mean,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{p.eps}));
        auto rsqrt = std::make_shared<ov::op::v1::Divide>(
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.0F}),
            std::make_shared<ov::op::v0::Sqrt>(add_eps));
        auto norm = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
        auto gain = utils::make_constant(ov::element::f32,
                                         p.gain_shape,
                                         std::vector<float>(ov::shape_size(p.gain_shape), p.gain));
        auto out = std::make_shared<ov::op::v1::Multiply>(gain, norm);
        function = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x}, "RMSNormFallback");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& param = function->get_parameters()[0];
        ov::Tensor t{ov::element::f32, targetInputStaticShapes[0]};
        std::fill_n(t.data<float>(), t.get_size(), GetParam().data_value);
        inputs.insert({param, t});
    }
};

TEST_P(RMSNormFallbackCPUTest, CompareWithRefs) {
    run();
    CheckNumberOfNodesWithType(compiledModel, "RMS", GetParam().expected_rms_nodes);
}

// the fused RMS output keeps the data shape, so these must stay decomposed
INSTANTIATE_TEST_SUITE_P(
    smoke_RMSNormFallback_CPU,
    RMSNormFallbackCPUTest,
    testing::Values(RMSNormFallbackParams{"GainBroadcastsLastDim", {2, 1}, {3}, 1.5F, 1e-6F, 0.5F, 0},
                    RMSNormFallbackParams{"GainBroadcastsRank", {2, 4}, {1, 1, 4}, 1.5F, 1e-6F, 0.5F, 0},
                    RMSNormFallbackParams{"ZeroWidthAxis", {2, 0}, {1}, 1.5F, 1e-6F, 0.5F, 0}),
    RMSNormFallbackCPUTest::getTestCaseName);

#if defined(OPENVINO_ARCH_ARM64)
// a large scalar gain must be applied after the normalization, as in the decomposition, without overflowing
INSTANTIATE_TEST_SUITE_P(
    smoke_RMSNormLargeGain_CPU,
    RMSNormFallbackCPUTest,
    testing::Values(RMSNormFallbackParams{"LargeScalarGain", {1, 4}, {1}, 1.5e38F, 0.1F, 0.25F, 1}),
    RMSNormFallbackCPUTest::getTestCaseName);
#endif

}  // namespace ov::test

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/rms.hpp"

#include "common_test_utils/ov_tensor_utils.hpp"
#include "mlir_test_env.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using RMSParams = std::tuple<ov::Shape,          // input shape
                             ov::element::Type,  // precision
                             bool>;              // with gamma

class RMSTest : public testing::WithParamInterface<RMSParams>, virtual public ov::test::MlirSubgraphStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RMSParams>& obj) {
        const auto& [shape, precision, with_gamma] = obj.param;
        std::ostringstream result;
        result << "Input=" << ov::test::utils::vec2str(shape) << "_";
        result << "precision=" << precision << "_";
        result << "gamma=" << with_gamma;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [shape, precision, with_gamma] = GetParam();
        abs_threshold = 0.01;

        auto input = std::make_shared<ov::op::v0::Parameter>(precision, shape);
        std::shared_ptr<ov::Node> rms;
        if (with_gamma) {
            const size_t last = shape.back();
            std::vector<float> gamma_val(last);
            for (size_t i = 0; i < last; ++i) {
                gamma_val[i] = 0.5F + 0.01F * static_cast<float>(i % 10);
            }
            auto gamma = ov::op::v0::Constant::create(precision, {last}, gamma_val);
            rms = std::make_shared<ov::op::internal::RMS>(input, gamma, 1e-5, precision);
        } else {
            rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5, precision);
        }
        auto result = std::make_shared<ov::op::v0::Result>(rms);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "RMS");
    }
};

class RMSFeatureAxisFallbackTest : public ov::test::MlirSubgraphStaticTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        abs_threshold = 0.01;

        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 24, 8, 16});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5, ov::element::f16, 1);
        auto result = std::make_shared<ov::op::v0::Result>(rms);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "RMSFeatureAxisFallback");
    }

    void check_mlir_execution() override {
        if (!ov::test::is_mlir_enabled()) {
            return;
        }
        EXPECT_FALSE(ov::test::has_mlir_op(compiledModel)) << "Feature-axis RMS must use the native GPU implementation";
    }
};

// ActivationsScaling keeps a scale-down in front of an RMS of f16 values (it removes only a scale-up). The MLIR RMS
// squares and sums in f16 and needs the scaled values, so the plugin must not fold the Multiply into it: the squares of
// the inputs overflow f16, those of the scaled values fit, and an RMS of the unscaled values gives 0 instead of ~1.
class RMSActivationsScalingTest : public testing::WithParamInterface<bool>, virtual public ov::test::MlirSubgraphStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& obj) {
        std::ostringstream result;
        result << "gamma=" << obj.param;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const bool with_gamma = GetParam();
        abs_threshold = 0.01;
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.F));

        // Rows of two values, see generate_inputs(). The Graph Compiler fails to lower this RMS for some small row
        // counts (e.g. 4 or 32), so the test uses 128 rows.
        const ov::Shape shape{1, 128, 2};
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.25F});
        auto scaled = std::make_shared<ov::op::v1::Multiply>(input, scale);
        std::shared_ptr<ov::Node> rms;
        if (with_gamma) {
            auto gamma = ov::op::v0::Constant::create(ov::element::f16, {shape.back()}, {0.5F, 0.75F});
            rms = std::make_shared<ov::op::internal::RMS>(scaled, gamma, 1e-5, ov::element::f16);
        } else {
            rms = std::make_shared<ov::op::internal::RMS>(scaled, 1e-5, ov::element::f16);
        }
        auto result = std::make_shared<ov::op::v0::Result>(rms);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "RMSActivationsScaling");
    }

    // Values in [300, 500): their squares (90000 at least) overflow f16 (65504 at most), while a row of two scaled
    // values sums to 2 * 125^2 = 31250 at most.
    void generate_inputs(const std::vector<ov::Shape>& target_input_shapes) override {
        inputs.clear();
        const auto input = function->input(0);
        const ov::test::utils::InputGenerateData gen(300, 200);
        inputs.insert({input.get_node_shared_ptr(), ov::test::utils::create_and_fill_tensor(input.get_element_type(), target_input_shapes[0], gen)});
    }
};

TEST_P(RMSTest, Inference) {
    run();
}

TEST_F(RMSFeatureAxisFallbackTest, Inference) {
    run();
}

TEST_P(RMSActivationsScalingTest, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(mlir_RMS,
                         RMSTest,
                         ::testing::Combine(::testing::Values(ov::Shape{1, 128, 64}, ov::Shape{1, 24, 128, 64}),
                                            ::testing::Values(ov::element::f16, ov::element::f32),
                                            ::testing::Bool()),
                         RMSTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(mlir_RMSActivationsScaling, RMSActivationsScalingTest, ::testing::Bool(), RMSActivationsScalingTest::getTestCaseName);

}  // namespace

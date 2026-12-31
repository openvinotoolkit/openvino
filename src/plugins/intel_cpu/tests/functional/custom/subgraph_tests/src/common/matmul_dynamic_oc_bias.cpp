// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

namespace ov {
namespace test {

using MatMulDynamicOCBiasParams = std::tuple<InputShape,          // input shape
                                             bool,                // transpose_b
                                             bool,                // Multiply instead of Add
                                             ov::element::Type>;  // inference precision

// MatMul(constant, x) followed by a per-channel Add or Multiply, where the last output dim comes from
// the dynamic input. The vector must not be fused while the channel count is still unknown (issue 41600).
class MatMulDynamicOCBias : public testing::WithParamInterface<MatMulDynamicOCBiasParams>,
                            virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulDynamicOCBiasParams>& obj) {
        const auto& [input_shape, transpose_b, multiply, precision] = obj.param;
        std::ostringstream result;
        result << "IS=" << input_shape << "_transposeB=" << transpose_b << "_op=" << (multiply ? "Multiply" : "Add")
               << "_prc=" << precision;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [input_shape, transpose_b, multiply, precision] = GetParam();
        if (precision == element::bf16 && !ov::with_cpu_x86_bfloat16()) {
            GTEST_SKIP() << "bf16 is not supported on this CPU";
        }
        configuration.insert({ov::hint::inference_precision.name(), precision});
        if (precision == element::bf16) {
            rel_threshold = 0.05F;
            abs_threshold = 0.05F;
        }
        init_input_shapes({input_shape});

        const auto x = std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes[0]);
        const auto a = ov::op::v0::Constant::create(element::f32, Shape{5, 4}, std::vector<float>(20, 0.5F));
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(a, x, false, transpose_b);
        std::vector<float> bias_values(8);
        for (size_t i = 0; i < bias_values.size(); ++i) {
            bias_values[i] = static_cast<float>(i) - 3.0F;
        }
        const auto bias = ov::op::v0::Constant::create(element::f32, Shape{8}, bias_values);
        std::shared_ptr<ov::Node> out;
        if (multiply) {
            out = std::make_shared<ov::op::v1::Multiply>(matmul, bias);
        } else {
            out = std::make_shared<ov::op::v1::Add>(matmul, bias);
        }
        function = std::make_shared<ov::Model>(OutputVector{out}, ParameterVector{x}, "MatMulDynamicOCBias");
    }
};

TEST_P(MatMulDynamicOCBias, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_MatMulDynamicOCBias,
                         MatMulDynamicOCBias,
                         ::testing::Combine(::testing::Values(InputShape{{4, -1}, {{4, 8}, {4, 8}}}),
                                            ::testing::Values(false),
                                            ::testing::Bool(),
                                            ::testing::Values(element::f32, element::bf16)),
                         MatMulDynamicOCBias::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MatMulDynamicOCBiasTransposed,
                         MatMulDynamicOCBias,
                         ::testing::Combine(::testing::Values(InputShape{{-1, 4}, {{8, 4}, {8, 4}}}),
                                            ::testing::Values(true),
                                            ::testing::Bool(),
                                            ::testing::Values(element::f32)),
                         MatMulDynamicOCBias::getTestCaseName);

}  // namespace test
}  // namespace ov

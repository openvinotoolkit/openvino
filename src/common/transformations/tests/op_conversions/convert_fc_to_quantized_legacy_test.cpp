// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_fc_to_quantized_legacy.hpp"

#include <memory>
#include <string>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "ov_ops/fully_connected.hpp"
#include "ov_ops/fully_connected_quantized_legacy.hpp"

namespace {

// u8 activations x i8 weights [24, 16] -> FullyConnected -> Multiply by a constant. Scalar and per-output-channel
// constants become the dequantization scales of FullyConnectedQuantizedLegacy; other constants stay a Multiply.
struct ConvertFCToFCQuantizedLegacyParams {
    ov::Shape input_shape;
    ov::Shape scales_shape;
    bool converted;
};

class ConvertFCToFCQuantizedLegacyTest : public testing::WithParamInterface<ConvertFCToFCQuantizedLegacyParams>,
                                         public TransformationTestsF {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvertFCToFCQuantizedLegacyParams>& info) {
        const auto& p = info.param;
        return "Input_" + ov::test::utils::vec2str(p.input_shape) + "_Scales_" +
               ov::test::utils::vec2str(p.scales_shape) + "_Converted_" + std::to_string(p.converted);
    }
};

TEST_P(ConvertFCToFCQuantizedLegacyTest, CompareFunctions) {
    const auto& [input_shape, scales_shape, converted] = GetParam();
    const auto make_inputs = [&]() {
        return std::make_tuple(std::make_shared<ov::op::v0::Parameter>(ov::element::u8, input_shape),
                               ov::op::v0::Constant::create(ov::element::i8, ov::Shape{24, 16}, {1}),
                               std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}),
                               ov::op::v0::Constant::create(ov::element::f32, scales_shape, {0.5f}));
    };
    {
        const auto [activations, weights, bias, scales] = make_inputs();
        const auto fc =
            std::make_shared<ov::op::internal::FullyConnected>(activations, weights, bias, ov::element::f32);
        const auto multiply = std::make_shared<ov::op::v1::Multiply>(fc, scales);
        model = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{activations});
        manager.register_pass<ov::pass::ConvertFCToFCQuantizedLegacy>();
    }
    if (converted) {
        const auto [activations, weights, bias, scales] = make_inputs();
        const auto zero_points = std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0});
        const auto fc = std::make_shared<ov::op::internal::FullyConnectedQuantizedLegacy>(activations,
                                                                                          weights,
                                                                                          bias,
                                                                                          scales,
                                                                                          zero_points,
                                                                                          ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{activations});
    }
}

const std::vector<ConvertFCToFCQuantizedLegacyParams> params = {
    {{2, 5, 16}, {}, true},
    {{2, 5, 16}, {24}, true},
    {{2, 5, 16}, {1, 1, 24}, true},
    {{2, 5, 16}, {1, 1, 1}, true},
    // Scales that vary along M or the batch
    {{2, 5, 16}, {1, 5, 1}, false},
    {{2, 5, 16}, {2, 1, 1}, false},
    {{2, 5, 16}, {2, 1, 24}, false},
    // Scales of a higher rank than the FullyConnected output, which the Multiply broadcasts to a higher rank
    {{5, 16}, {1, 1, 24}, false},
};

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertFCToFCQuantizedLegacyTest,
                         ::testing::ValuesIn(params),
                         ConvertFCToFCQuantizedLegacyTest::getTestCaseName);

}  // namespace

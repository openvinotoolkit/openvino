// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::InputShape;

using PReluSharedSlopeParams = std::tuple<std::pair<InputShape, InputShape>,  // inputs of the two PRelus
                                          bool,                               // model outputs in reverse order
                                          ov::element::Type>;                 // model precision

// One constant [C] slope feeds two PRelus of different ranks. Each PRelu must apply it per channel,
// whichever PRelu the plugin handles first. That order follows the order of the model outputs, so both are tested.
class PReluSharedSlope : virtual public ov::test::SubgraphBaseTest, public testing::WithParamInterface<PReluSharedSlopeParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<PReluSharedSlopeParams>& obj) {
        const auto& [input_shapes, reverse_outputs, model_type] = obj.param;
        std::ostringstream result;
        for (const auto& input_shape : {input_shapes.first, input_shapes.second}) {
            result << "IS=(" << ov::test::utils::partialShape2str({input_shape.first}) << ")_TS=(";
            for (const auto& item : input_shape.second) {
                result << ov::test::utils::vec2str(item) << "_";
            }
            result << ")_";
        }
        result << "reverse_outputs=" << reverse_outputs << "_precision=" << model_type;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [input_shapes, reverse_outputs, model_type] = GetParam();
        targetDevice = ov::test::utils::DEVICE_GPU;
        inType = outType = model_type;
        init_input_shapes({input_shapes.first, input_shapes.second});

        // A different slope for every channel, so a slope on a wrong axis changes the result
        const size_t channels = targetStaticShapes.front().front()[1];
        std::vector<float> slopes(channels);
        for (size_t i = 0; i < channels; ++i) {
            slopes[i] = -2.0f + 0.5f * static_cast<float>(i);
        }
        const auto slope = ov::op::v0::Constant::create(model_type, ov::Shape{channels}, slopes);

        ov::ParameterVector params;
        for (const auto& shape : inputDynamicShapes) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(model_type, shape));
        }
        const auto prelu_first = std::make_shared<ov::op::v0::PRelu>(params[0], slope);
        const auto prelu_second = std::make_shared<ov::op::v0::PRelu>(params[1], slope);
        // The ID of the second PRelu, "prelu:stage_slope", is the ID the first PRelu would give its slope if slope IDs only added
        // a suffix to the PRelu ID; the plugin rejects two different primitives with one ID.
        prelu_first->set_friendly_name("stage");
        prelu_second->set_friendly_name("stage_slope");
        const auto outputs = reverse_outputs ? ov::OutputVector{prelu_second, prelu_first} : ov::OutputVector{prelu_first, prelu_second};
        function = std::make_shared<ov::Model>(outputs, params, "PReluSharedSlope");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        for (size_t i = 0; i < funcInputs.size(); ++i) {
            // Negative values too, so the slopes are used
            ov::test::utils::InputGenerateData data(-10, 20, 4);
            inputs.insert({funcInputs[i].get_node_shared_ptr(),
                           ov::test::utils::create_and_fill_tensor(funcInputs[i].get_element_type(), targetInputStaticShapes[i], data)});
        }
    }
};

TEST_P(PReluSharedSlope, Inference) {
    run();
}

const std::vector<std::pair<InputShape, InputShape>> input_shapes = {
    // static: ranks 3 and 4 with equal channel and spatial sizes, ranks 3 and 4, ranks 4 and 5
    {{{}, {{2, 3, 3}}}, {{}, {{2, 3, 3, 3}}}},
    {{{}, {{2, 3, 5}}}, {{}, {{2, 3, 4, 5}}}},
    {{{}, {{2, 3, 4, 5}}}, {{}, {{1, 3, 2, 3, 4}}}},
    // dynamic batch and spatial dimensions
    {{{-1, 3, -1}, {{2, 3, 5}, {1, 3, 4}}}, {{-1, 3, -1, -1}, {{2, 3, 4, 5}, {1, 3, 2, 3}}}},
    {{{-1, 3, -1, -1}, {{2, 3, 4, 5}, {1, 3, 2, 3}}}, {{-1, 3, -1, -1, -1}, {{1, 3, 2, 3, 4}, {2, 3, 1, 2, 3}}}},
    // all dimensions dynamic
    {{{-1, -1, -1}, {{2, 3, 5}, {1, 3, 4}}}, {{-1, -1, -1, -1}, {{2, 3, 4, 5}, {1, 3, 2, 3}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_PReluSharedSlope,
                         PReluSharedSlope,
                         ::testing::Combine(::testing::ValuesIn(input_shapes), ::testing::Bool(), ::testing::Values(ov::element::f32, ov::element::f16)),
                         PReluSharedSlope::getTestCaseName);
}  // namespace

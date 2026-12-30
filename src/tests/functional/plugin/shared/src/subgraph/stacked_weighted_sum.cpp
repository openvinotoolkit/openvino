// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/stacked_weighted_sum.hpp"

#include <sstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/unsqueeze.hpp"

namespace ov {
namespace test {

std::string StackedWeightedSum::getTestCaseName(const testing::TestParamInfo<StackedWeightedSumParams>& obj) {
    const auto& [part_shape, exp_parts, precision, device] = obj.param;
    std::ostringstream result;
    result << "IS=" << ov::test::utils::partialShape2str({part_shape.first}) << "_TS=";
    for (const auto& shape : part_shape.second) {
        result << ov::test::utils::vec2str(shape) << "_";
    }
    result << "exp_parts=" << (exp_parts ? "true" : "false") << "_precision=" << precision.get_type_name()
           << "_device=" << device;
    return result.str();
}

void StackedWeightedSum::SetUp() {
    InputShape part_shape;
    ov::element::Type precision;
    std::tie(part_shape, m_exp_parts, precision, targetDevice) = GetParam();
    configuration[ov::hint::inference_precision.name()] = precision;

    constexpr size_t parts_count = 4;
    init_input_shapes(std::vector<InputShape>(parts_count, part_shape));

    ov::ParameterVector params;
    ov::OutputVector unsqueezed;
    for (size_t i = 0; i < parts_count; ++i) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[i]));
        ov::Output<ov::Node> part = params.back();
        if (m_exp_parts) {
            part = std::make_shared<ov::op::v0::Exp>(part);
        }
        unsqueezed.push_back(
            std::make_shared<ov::op::v0::Unsqueeze>(part, ov::op::v0::Constant::create(ov::element::i64, {1}, {0})));
    }
    const auto stack = std::make_shared<ov::op::v0::Concat>(unsqueezed, 0);

    // Exp parts reach ~2.7e5 (above the f16 maximum), so their weights keep the sums in the f16 range
    const float scale = m_exp_parts ? 1e-3f : 1.f;
    const std::vector<std::vector<float>> weights{{1.f, 2.f, 3.f, 4.f},
                                                  {-1.f, 0.5f, 2.f, -0.5f},
                                                  {0.25f, 0.25f, 0.25f, 0.25f}};
    ov::OutputVector sums;
    for (const auto& row : weights) {
        std::vector<float> values;
        for (const auto w : row) {
            values.push_back(w * scale);
        }
        ov::Shape weights_shape(part_shape.first.size() + 1, 1);
        weights_shape[0] = parts_count;
        const auto w = ov::op::v0::Constant::create(ov::element::f32, weights_shape, values);
        sums.push_back(std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(stack, w),
                                                               ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                                               false));
    }
    function = std::make_shared<ov::Model>(sums, params, "StackedWeightedSum");

    abs_threshold = 0.1f;
    rel_threshold = 0.01f;
}

void StackedWeightedSum::generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) {
    inputs.clear();
    // Exp(11.5 .. 12.5) is above the f16 maximum (65504)
    const auto data = m_exp_parts ? ov::test::utils::InputGenerateData(11.5, 1, 1000, 1)
                                  : ov::test::utils::InputGenerateData(-1, 2, 1000, 1);
    const auto& params = function->get_parameters();
    for (size_t i = 0; i < params.size(); ++i) {
        auto part_data = data;
        part_data.seed += static_cast<int32_t>(i);
        inputs.insert({params[i],
                       ov::test::utils::create_and_fill_tensor(params[i]->get_element_type(),
                                                              target_input_static_shapes[i],
                                                              part_data)});
    }
}

// The weighted sums are computed by one MatMul, so no Reduce is left
void StackedWeightedSum::validate() {
    SubgraphBaseTest::validate();
    CheckNumberOfNodesWithType(compiledModel, "Reduce", 0);
}

}  // namespace test
}  // namespace ov

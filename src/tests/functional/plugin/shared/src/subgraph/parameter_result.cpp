// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/parameter_result.hpp"

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/sin.hpp"

namespace ov {
namespace test {

std::string ParameterResultSubgraphTest::getTestCaseName(const testing::TestParamInfo<parameterResultParams>& obj) {
    const auto& [inShape, targetDevice] = obj.param;
    std::ostringstream result;
    result << "IS=";
    result << ov::test::utils::partialShape2str({inShape.first}) << "_";
    result << "TS=";
    for (const auto& shape : inShape.second) {
        result << ov::test::utils::vec2str(shape) << "_";
    }
    result << "TargetDevice=" << targetDevice;
    return result.str();
}

std::shared_ptr<ov::Model> ParameterResultSubgraphTest::createModel(const ov::PartialShape& shape, bool with_sin) {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(parameter)};
    if (with_sin) {
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Sin>(parameter)));
    }
    ov::ParameterVector params = {parameter};
    auto model = std::make_shared<ov::Model>(results, params, "ParameterResult");
    return model;
}

void ParameterResultSubgraphTest::run_with_binding(Binding new_binding, bool with_sin) {
    binding = new_binding;
    function = createModel(inputDynamicShapes.front(), with_sin);
    inferRequest = {};
    run();
}

void ParameterResultSubgraphTest::infer() {
    if (binding == Binding::Default) {
        SubgraphBaseTest::infer();
        return;
    }

    if (!inferRequest) {
        inferRequest = compiledModel.create_infer_request();
    }
    const auto& param = inputs.begin()->first;
    const auto& input = inputs.begin()->second;
    ov::Tensor input_copy(input.get_element_type(), input.get_shape());
    input.copy_to(input_copy);

    // another seed than the generated input, so an output which is not written is detected
    std::vector<ov::Tensor> outputs;
    if (binding != Binding::InputsOnly) {
        for (size_t i = 0; i < function->get_results().size(); ++i) {
            outputs.push_back(utils::create_and_fill_tensor(input.get_element_type(),
                                                            input.get_shape(),
                                                            utils::InputGenerateData(0, 10, 1, 2)));
        }
    }

    if (binding == Binding::OutputsThenInputs) {
        for (size_t i = 0; i < outputs.size(); ++i) {
            inferRequest.set_output_tensor(i, outputs[i]);
        }
    }
    inferRequest.set_tensor(param, input);
    if (binding == Binding::InputsThenOutputs) {
        for (size_t i = 0; i < outputs.size(); ++i) {
            inferRequest.set_output_tensor(i, outputs[i]);
        }
    }

    inferRequest.infer();

    ASSERT_EQ(inferRequest.get_tensor(param).data(), input.data());
    utils::compare(input_copy, input, 0.0, 0.0);  // input is not modified
    if (binding == Binding::InputsOnly) {
        // output which is not set is the input tensor
        ASSERT_EQ(inferRequest.get_output_tensor(0).data(), input.data());
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        ASSERT_EQ(inferRequest.get_output_tensor(i).data(), outputs[i].data());
    }
}

void ParameterResultSubgraphTest::SetUp() {
    const auto& [inShape, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    init_input_shapes({inShape});

    function = createModel(inShape.first);
}

}  // namespace test
}  // namespace ov

// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <sstream>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/runtime/tensor.hpp"
#include "shared_test_classes/subgraph/parameter_result.hpp"

namespace ov {
namespace test {

TEST_P(ParameterResultSubgraphTest, Inference) {
    run();
}

TEST_P(ParameterResultSubgraphTest, CheckSharedTensor) {
    const auto& [input_shape, _targetDevice] = this->GetParam();
    targetDevice = _targetDevice;

    ov::Shape shape = input_shape.second[0];
    auto input = ov::Tensor(ov::element::f32, shape);

    auto compiled_model = core->compile_model(function, targetDevice);
    std::stringstream blob;
    compiled_model.export_model(blob);

    // the imported model keeps the output connected to the input
    for (auto& model : std::vector<ov::CompiledModel>{compiled_model, core->import_model(blob, targetDevice)}) {
        auto infer_req = model.create_infer_request();
        infer_req.set_input_tensor(input);
        infer_req.infer();

        ASSERT_EQ(infer_req.get_input_tensor().data(), infer_req.get_output_tensor().data());
    }
}

// The output bound to the tensor got for a batched input is written when the input is set as one tensor.
TEST_P(ParameterResultSubgraphTest, OutputBoundAfterBatchedInput) {
    const auto target = std::find_if(targetStaticShapes.begin(), targetStaticShapes.end(), [](const auto& shapes) {
        return shapes.front()[0] > 1;
    });
    if (target == targetStaticShapes.end()) {
        GTEST_SKIP() << "No target shape with batch greater than 1";
    }
    const auto& shape = target->front();
    function->get_parameters().front()->set_layout("N...");
    auto infer_req = core->compile_model(function, targetDevice).create_infer_request();

    auto item_shape = shape;
    item_shape[0] = 1;
    std::vector<ov::Tensor> items;
    for (size_t i = 0; i < shape[0]; ++i) {
        items.push_back(
            utils::create_and_fill_tensor(ov::element::f32, item_shape, utils::InputGenerateData(0, 10, 1, i)));
    }
    infer_req.set_input_tensors(items);
    infer_req.infer();

    const auto output = infer_req.get_output_tensor();
    infer_req.set_output_tensor(output);
    const auto input = utils::create_and_fill_tensor(ov::element::f32, shape, utils::InputGenerateData(0, 10, 1, 7));
    infer_req.set_input_tensor(input);
    infer_req.infer();

    ASSERT_EQ(infer_req.get_output_tensor().data(), output.data());
    utils::compare(input, output, 0.0, 0.0);
}

// Input and output tensors set by the user stay independent regardless of the binding order.
TEST_P(ParameterResultSubgraphTest, InputsThenOutputs) {
    run_with_binding(Binding::InputsThenOutputs, false);
}

TEST_P(ParameterResultSubgraphTest, OutputsThenInputs) {
    run_with_binding(Binding::OutputsThenInputs, false);
}

TEST_P(ParameterResultSubgraphTest, InputsThenOutputsWithSin) {
    run_with_binding(Binding::InputsThenOutputs, true);
}

TEST_P(ParameterResultSubgraphTest, OutputsThenInputsWithSin) {
    run_with_binding(Binding::OutputsThenInputs, true);
}

// The output which is not set follows the input tensor set for each target shape.
TEST_P(ParameterResultSubgraphTest, UnsetOutputFollowsInputWithSin) {
    run_with_binding(Binding::InputsOnly, true);
}

}  // namespace test
}  // namespace ov

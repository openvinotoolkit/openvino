// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/subgraph/parameter_result.hpp"
#include "openvino/runtime/tensor.hpp"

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

    // Load model
    auto compiled_model = core->compile_model(function, targetDevice);

    // Infer
    auto infer_req = compiled_model.create_infer_request();
    infer_req.set_input_tensor(input);
    infer_req.infer();

    ASSERT_EQ(infer_req.get_input_tensor().data(), infer_req.get_output_tensor().data());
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

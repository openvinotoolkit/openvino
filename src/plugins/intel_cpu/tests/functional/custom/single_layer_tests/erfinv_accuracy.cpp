// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/op/erfinv.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

// The expected value is erfinv of the f32 input, computed independently of the Giles polynomial.
TEST(smoke_ErfInvAccuracyCPU, TailValuesF32) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2});
    const auto erfinv = std::make_shared<ov::op::v17::ErfInv>(data);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{erfinv}, ov::ParameterVector{data});

    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    float* input = request.get_input_tensor().data<float>();
    input[0] = 0.999f;
    input[1] = -0.999f;
    request.infer();

    const float* output = request.get_output_tensor().data<float>();
    EXPECT_NEAR(output[0], 2.32675624f, 2e-6f);
    EXPECT_NEAR(output[1], -2.32675624f, 2e-6f);
}

}  // namespace

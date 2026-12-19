// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "internal_properties.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"

namespace {

// exp(x) is finite in fp32 up to x = 88.72283f, but 2^n alone overflows from x = 88.37627f on,
// where n = round(x / ln(2)) reaches 128.
TEST(smoke_Activation_CPU, ExpKeepsFiniteResultsNearRangeEnds) {
    const std::vector<float> inputs = {-std::numeric_limits<float>::infinity(),
                                       -87.33654f,  // smallest input with a normal result
                                       -87.33f,
                                       -87.0f,
                                       -86.99f,
                                       -1.0f,
                                       0.0f,
                                       1.0f,
                                       88.0f,
                                       88.37626f,  // n = 127
                                       88.37627f,  // n = 128
                                       88.5f,
                                       88.7f,
                                       88.72283f,  // largest input with a finite result
                                       88.72284f,
                                       89.0f,
                                       1000.0f,
                                       std::numeric_limits<float>::infinity()};
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{inputs.size()});
    auto exp = std::make_shared<ov::op::v0::Exp>(param);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{exp}, ov::ParameterVector{param});

    ov::Core core;
    for (const auto snippets_mode : {ov::intel_cpu::SnippetsMode::ENABLE, ov::intel_cpu::SnippetsMode::DISABLE}) {
        auto compiled = core.compile_model(model,
                                           "CPU",
                                           ov::hint::inference_precision(ov::element::f32),
                                           ov::intel_cpu::snippets_mode(snippets_mode));
        auto request = compiled.create_infer_request();
        request.set_input_tensor(
            ov::Tensor(ov::element::f32, ov::Shape{inputs.size()}, const_cast<float*>(inputs.data())));
        request.infer();
        const auto* output = request.get_output_tensor().data<const float>();
        for (size_t i = 0; i < inputs.size(); ++i) {
            const float expected = static_cast<float>(std::exp(static_cast<double>(inputs[i])));
            if (std::isinf(expected)) {
                EXPECT_TRUE(std::isinf(output[i]) && output[i] > 0) << "exp(" << inputs[i] << ") = " << output[i];
            } else {
                // Without FMA (SSE4.1) the polynomial is up to ~4e-6 off, so allow 1e-5 relative error.
                EXPECT_NEAR(output[i], expected, 1e-5f * expected) << "exp(" << inputs[i] << ")";
            }
        }
    }
}

}  // namespace

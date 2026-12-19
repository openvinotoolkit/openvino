// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <memory>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/system_conf.hpp"

namespace ov::test {
namespace {

TEST(smoke_QDQStrippingCPU, PerChannelU16WithFP16InferenceHint) {
    if (!ov::with_cpu_neon_fp16()) {
        GTEST_SKIP() << "This test requires ARM FP16 support";
    }

    constexpr size_t levels = 65536;
    const ov::Shape input_shape{1, 2, 1, 4};
    const ov::Shape channel_shape{1, 2, 1, 1};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, channel_shape, {0.125f, 0.25f});
    auto zero_point = ov::op::v0::Constant::create(ov::element::f32, channel_shape, {0.f, 2.f});

    // Quantize into [0, 65535] using the same scales and zero points as dequantization.
    auto input_low = ov::op::v0::Constant::create(ov::element::f32, channel_shape, {0.f, -0.5f});
    auto input_high = ov::op::v0::Constant::create(ov::element::f32, channel_shape, {8191.875f, 16383.25f});
    auto quant_low = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.f});
    auto quant_high = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {65535.f});
    auto fq = std::make_shared<ov::op::v0::FakeQuantize>(input, input_low, input_high, quant_low, quant_high, levels);
    auto quantized = std::make_shared<ov::op::v0::Convert>(fq, ov::element::u16);
    auto converted = std::make_shared<ov::op::v0::Convert>(quantized, ov::element::f32);
    auto shifted = std::make_shared<ov::op::v1::Subtract>(converted, zero_point);
    auto dequantized = std::make_shared<ov::op::v1::Multiply>(shifted, scale);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dequantized}, ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f16));
    ASSERT_EQ(compiled.get_property(ov::hint::inference_precision), ov::element::f16);

    const std::array<float, 8> values{-1.f, 0.18f, 0.20f, 0.30f, -1.f, -0.30f, 0.30f, 0.40f};
    const std::array<float, 8> expected{0.f, 0.125f, 0.25f, 0.25f, -0.5f, -0.25f, 0.25f, 0.5f};
    auto request = compiled.create_infer_request();
    ov::Tensor data(ov::element::f32, input_shape);
    std::copy(values.begin(), values.end(), data.data<float>());
    request.set_input_tensor(data);
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_element_type(), ov::element::f32);
    ASSERT_EQ(output.get_shape(), input_shape);
    const auto* actual = output.data<const float>();
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "Output index " << i;
    }
}

}  // namespace
}  // namespace ov::test

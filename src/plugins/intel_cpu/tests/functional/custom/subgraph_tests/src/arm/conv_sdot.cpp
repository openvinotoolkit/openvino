// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

#include "internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "snippets/pass/tokenization.hpp"

namespace ov::test {

#if defined(OPENVINO_ARCH_ARM64)
TEST(smoke_SdotConvolutionCPU, SelectsJitOnlyForZeroPointZero) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    ov::Core core;
    for (const auto& [low, biasFirst, pdpd] : {std::tuple{0.F, false, false},
                                              std::tuple{0.F, true, false},
                                              std::tuple{-0.32F, false, false},
                                              std::tuple{0.F, false, true}}) {
        SCOPED_TRACE(::testing::Message() << "low=" << low << ", biasFirst=" << biasFirst << ", pdpd=" << pdpd);
        const auto scalar = [](float value) {
            return ov::op::v0::Constant::create(element::f32, Shape{}, {value});
        };
        const auto param = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 3, 32, 65});
        const auto lo = scalar(low);
        const auto hi = scalar(low + 2.55F);
        const auto data = std::make_shared<ov::op::v0::FakeQuantize>(param, lo, hi, lo, hi, 256);
        const auto weights = ov::op::v0::Constant::create(element::i8, Shape{16, 3, 3, 3}, {1});
        const auto convert = std::make_shared<ov::op::v0::Convert>(weights, element::f32);
        const auto scaled = std::make_shared<ov::op::v1::Multiply>(convert, scalar(0.02F));
        const auto conv = std::make_shared<ov::op::v1::Convolution>(data,
                                                                    scaled,
                                                                    Strides{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    Strides{1, 1});
        const auto biasValue = pdpd ? ov::op::v0::Constant::create(element::f32, Shape{1, 16, 1, 1}, {-0.2F})
                        : scalar(-0.2F);
        const auto broadcast = pdpd ? ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD, 0)
                        : ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY);
        const auto bias = biasFirst ? std::make_shared<ov::op::v1::Add>(biasValue, conv, broadcast)
                        : std::make_shared<ov::op::v1::Add>(conv, biasValue, broadcast);
        const auto prelu = std::make_shared<ov::op::v0::PRelu>(bias, scalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});
        auto compiled = core.compile_model(model,
                                           utils::DEVICE_CPU,
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 1.F);
        request.infer();

        const auto convolutions = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
    #    if defined(ANDROID) || defined(__ANDROID__)
        EXPECT_NE(impl, "jit_I8");
    #    else
        EXPECT_EQ(impl == "jit_I8", low == 0.F);
    #    endif
        const auto outputTensor = request.get_output_tensor();
        const auto* output = outputTensor.data<float>();
        EXPECT_NEAR(output[0], 0.04F, 0.002F);
        EXPECT_NEAR(output[66], 0.34F, 0.002F);
    }
}

TEST(smoke_SdotConvolutionCPU, SpatialAddMatchesReference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    constexpr size_t batches = 2;
    constexpr size_t channels = 16;
    constexpr size_t height = 8;
    constexpr size_t width = 128;
    const auto scalar = [](float value) {
        return ov::op::v0::Constant::create(element::f32, Shape{}, {value});
    };
    const auto param = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{batches, 3, height, width});
    const auto low = scalar(0.F);
    const auto high = scalar(2.55F);
    const auto data = std::make_shared<ov::op::v0::FakeQuantize>(param, low, high, low, high, 256);
    const auto weights = ov::op::v0::Constant::create(element::i8, Shape{channels, 3, 3, 3}, {1});
    const auto convert = std::make_shared<ov::op::v0::Convert>(weights, element::f32);
    std::vector<float> channelScales(channels);
    for (size_t channel = 0; channel < channels; ++channel) {
        channelScales[channel] = 0.02F * static_cast<float>(channel + 1);
    }
    const auto scales = ov::op::v0::Constant::create(element::f32, Shape{channels, 1, 1, 1}, channelScales);
    const auto scaled = std::make_shared<ov::op::v1::Multiply>(convert, scales);
    const auto conv = std::make_shared<ov::op::v1::Convolution>(data,
                                                               scaled,
                                                               Strides{1, 1},
                                                               CoordinateDiff{1, 1},
                                                               CoordinateDiff{1, 1},
                                                               Strides{1, 1});
    std::vector<float> biasValues(batches * height);
    for (size_t row = 0; row < biasValues.size(); ++row) {
        biasValues[row] = static_cast<float>(row + 1);
    }
    const auto spatialBias = ov::op::v0::Constant::create(element::f32, Shape{batches, 1, height, 1}, biasValues);
    ov::Core core;
    for (const bool biasFirst : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "biasFirst=" << biasFirst);
        const auto add = biasFirst ? std::make_shared<ov::op::v1::Add>(spatialBias, conv)
                                   : std::make_shared<ov::op::v1::Add>(conv, spatialBias);
        const auto prelu = std::make_shared<ov::op::v0::PRelu>(add, scalar(0.1F));
        const auto model = std::make_shared<Model>(OutputVector{prelu}, ParameterVector{param});
        auto compiled = core.compile_model(model, utils::DEVICE_CPU, ov::hint::inference_precision(element::f32));
        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::fill_n(input.data<float>(), input.get_size(), 0.F);
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (Shape{batches, channels, height, width}));
        const auto* values = output.data<const float>();
        for (size_t index = 0; index < output.get_size(); ++index) {
            const auto batch = index / (channels * height * width);
            const auto row = (index / width) % height;
            ASSERT_FLOAT_EQ(values[index], biasValues[batch * height + row]) << "index=" << index;
        }
    }
}

TEST(smoke_SdotConvolutionCPU, Oc1MatchesReference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    constexpr size_t height = 32;
    constexpr size_t width = 65;
    constexpr size_t channels = 28;
    constexpr float scale = 0.125F;
    constexpr float bias = 7.F;
    constexpr uint8_t zeroPoint = 116;
    ov::Core core;
    for (const bool asymmetric : {false, true}) {
#    if defined(ANDROID) || defined(__ANDROID__)
        if (asymmetric) {
            continue;  // The unsigned path requires a Snippets epilogue.
        }
#    endif
        SCOPED_TRACE(::testing::Message() << "asymmetric=" << asymmetric);
        const Shape inputShape{1, channels, height, width};
        const auto param = std::make_shared<ov::op::v0::Parameter>(asymmetric ? element::u8 : element::i8, inputShape);
        Output<Node> data = param;
        if (asymmetric) {
            const auto zp = ov::op::v0::Constant::create(element::u8, Shape{1, channels, 1, 1}, {zeroPoint});
            data = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Subtract>>(
                element::TypeVector{element::f32, element::f32},
                element::TypeVector{element::f32},
                ov::op::TemporaryReplaceOutputType(param, element::f32).get(),
                ov::op::TemporaryReplaceOutputType(zp, element::f32).get());
            data.get_node_shared_ptr()->set_friendly_name("ActivationZeroPointSubtract");
            // Tokenize the epilogue, but leave the subtract visible to the zero-point fusion.
            ov::snippets::pass::SetSnippetsNodeType(data.get_node_shared_ptr(),
                                                    ov::snippets::pass::SnippetsNodeType::SkippedByPlugin);
        }
        std::vector<int8_t> weights(channels * 9);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<int8_t>(static_cast<int>(i % 7) - 2);
        }
        const auto filter = ov::op::v0::Constant::create(element::i8, Shape{1, channels, 3, 3}, weights);
        const auto conv = std::make_shared<ov::op::TypeRelaxed<ov::op::v1::Convolution>>(
            element::TypeVector{element::f32, element::f32},
            element::TypeVector{element::f32},
            ov::op::TemporaryReplaceOutputType(data, element::f32).get(),
            ov::op::TemporaryReplaceOutputType(filter, element::f32).get(),
            Strides{1, 1},
            CoordinateDiff{0, 1},
            CoordinateDiff{2, 1},
            Strides{1, 1});
        const auto scaleConst = ov::op::v0::Constant::create(element::f32, Shape{}, {scale});
        Output<Node> result;
        if (asymmetric) {
            const auto prelu = std::make_shared<ov::op::v0::PRelu>(conv, scaleConst);
            result = std::make_shared<ov::op::v1::Multiply>(prelu, scaleConst);
        } else {
            const auto biasConst = ov::op::v0::Constant::create(element::f32, Shape{1, 1, 1, 1}, {bias});
            result = std::make_shared<ov::op::v1::Add>(conv, biasConst);
        }
        const auto model = std::make_shared<Model>(OutputVector{result}, ParameterVector{param});
        auto compiled =
            core.compile_model(model,
                               utils::DEVICE_CPU,
                               ov::hint::inference_precision(element::f32),
                               ov::intel_cpu::snippets_mode(asymmetric ? ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK
                                                                       : ov::intel_cpu::SnippetsMode::DISABLE));
        const auto convolutions = GetNodesWithTypes(compiled.get_runtime_model(), {"Convolution"});
        ASSERT_EQ(convolutions.size(), 1U);
        const auto impl = convolutions.front()->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
        ASSERT_EQ(impl, asymmetric ? "jit_I8" : "jit_i8");
        if (asymmetric) {
            const auto names =
                convolutions.front()->get_rt_info().at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
            EXPECT_NE(names.find("ActivationZeroPointSubtract"), std::string::npos);
        }

        auto request = compiled.create_infer_request();
        auto input = request.get_input_tensor();
        std::vector<int> inputValues(input.get_size());
        for (size_t i = 0; i < inputValues.size(); ++i) {
            inputValues[i] = static_cast<int>(i % 23) - 11;
            if (asymmetric) {
                input.data<uint8_t>()[i] = static_cast<uint8_t>(inputValues[i] + zeroPoint);
            } else {
                input.data<int8_t>()[i] = static_cast<int8_t>(inputValues[i]);
            }
        }
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (Shape{1, 1, height, width}));
        const auto* outputValues = output.data<const float>();
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                int sum = 0;
                for (size_t c = 0; c < channels; ++c) {
                    for (size_t ky = 0; ky < 3; ++ky) {
                        for (size_t kx = 0; kx < 3; ++kx) {
                            const auto iy = y + ky;
                            const auto ix = x + kx;
                            if (iy < height && ix > 0 && ix <= width) {
                                sum += inputValues[(c * height + iy) * width + ix - 1] * weights[(c * 3 + ky) * 3 + kx];
                            }
                        }
                    }
                }
                EXPECT_FLOAT_EQ(outputValues[y * width + x],
                                asymmetric ? sum * scale * (sum < 0 ? scale : 1.F) : sum + bias)
                    << "y=" << y << ", x=" << x;
            }
        }
    }
}
#endif

}  // namespace ov::test

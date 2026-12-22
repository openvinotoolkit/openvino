// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/exec_model_info.hpp"

namespace ov::test {
namespace {

constexpr size_t inputChannels = 64;
constexpr size_t outputChannels = 32;

ov::CompiledModel compileFullyConnected(const ov::PartialShape& inputShape, const std::vector<size_t>& layerWidths) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    ov::Output<ov::Node> output = input;
    size_t channels = inputChannels;
    for (const auto width : layerWidths) {
        std::vector<float> weightsData(width * channels, 0.0f);
        for (size_t i = 0; i < width; ++i) {
            weightsData[i * channels + i % channels] = 1.0f;
        }
        auto weights = ov::op::v0::Constant::create(ov::element::f32, {width, channels}, weightsData);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(output, weights, false, true);
        auto bias = ov::op::v0::Constant::create(ov::element::f32, {width}, {1.0f});
        output = std::make_shared<ov::op::v1::Add>(matmul, bias);
        channels = width;
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    return ov::Core().compile_model(model,
                                    "CPU",
                                    ov::hint::inference_precision(ov::element::f32),
                                    ov::streams::num(1),
                                    ov::inference_num_threads(2));
}

void expectAclFullyConnected(const ov::CompiledModel& compiledModel, size_t layerCount) {
    std::vector<std::string> implementations;
    for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
        const auto& info = node->get_rt_info();
        if (info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "FullyConnected") {
            implementations.push_back(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>());
        }
    }
    ASSERT_THAT(implementations, ::testing::SizeIs(layerCount));
    EXPECT_THAT(implementations, ::testing::Each("acl_f32"));
}

void fillInput(ov::Tensor& input, float value) {
    auto* data = input.data<float>();
    for (size_t i = 0; i < input.get_size(); i += 2) {
        data[i] = value;
        data[i + 1] = -value;
    }
}

void expectValues(const ov::Tensor& output, float value, float bias) {
    std::vector<float> expected(output.get_size());
    for (size_t i = 0; i < expected.size(); i += 2) {
        expected[i] = bias + value;
        expected[i + 1] = bias - value;
    }
    const auto* data = output.data<const float>();
    EXPECT_THAT(std::vector<float>(data, data + output.get_size()), ::testing::ContainerEq(expected));
}

TEST(smoke_AclFullyConnectedMemory, RebindsStaticInputAndOutput) {
    const ov::Shape inputShape{2, inputChannels};
    const ov::Shape outputShape{2, outputChannels};
    auto compiledModel = compileFullyConnected(ov::PartialShape(inputShape), {outputChannels});
    auto request = compiledModel.create_infer_request();

    ov::Tensor input(ov::element::f32, inputShape);
    ov::Tensor output(ov::element::f32, outputShape);
    fillInput(input, 1.0f);
    std::fill_n(output.data<float>(), output.get_size(), 0.0f);
    request.set_input_tensor(input);
    request.set_output_tensor(output);
    request.infer();
    expectAclFullyConnected(compiledModel, 1);
    expectValues(output, 1.0f, 1.0f);

    ov::Tensor newInput(ov::element::f32, inputShape);
    ov::Tensor newOutput(ov::element::f32, outputShape);
    fillInput(newInput, 2.0f);
    std::fill_n(newOutput.data<float>(), newOutput.get_size(), 0.0f);
    request.set_input_tensor(newInput);
    request.set_output_tensor(newOutput);
    request.infer();
    expectValues(newOutput, 2.0f, 1.0f);
    expectValues(output, 1.0f, 1.0f);

    fillInput(newInput, 3.0f);
    request.infer();
    expectValues(newOutput, 3.0f, 1.0f);
}

TEST(smoke_AclFullyConnectedMemory, RebindsDynamicInputWithAndWithoutReshape) {
    // The CPU graph can prepare shapes and parameters in parallel for this chain.
    const std::vector<size_t> layerWidths{32, 32, 64, 32, 128, 32, 256, 32, 64, 32, 128, outputChannels};
    auto compiledModel = compileFullyConnected({-1, inputChannels}, layerWidths);
    auto request = compiledModel.create_infer_request();
    auto otherRequest = compiledModel.create_infer_request();
    const std::vector<size_t> batches{2, 2, 5, 5, 2};
    for (size_t i = 0; i < batches.size(); ++i) {
        SCOPED_TRACE(i);
        const auto batch = batches[i];
        ov::Tensor input(ov::element::f32, {batch, inputChannels});
        const auto value = static_cast<float>(i + 1);
        fillInput(input, value);
        auto& currentRequest = i % 2 == 0 ? request : otherRequest;
        currentRequest.set_input_tensor(input);
        currentRequest.infer();
        const auto output = currentRequest.get_output_tensor();
        ASSERT_THAT(output.get_shape(), ::testing::ElementsAre(batch, outputChannels));
        expectValues(output, value, static_cast<float>(layerWidths.size()));
        expectAclFullyConnected(compiledModel, layerWidths.size());
    }
}

TEST(smoke_AclFullyConnectedMemory, RetriesOriginalShapeAfterPreparationFails) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, inputChannels});
    auto suffix = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, {outputChannels, inputChannels}, {1.0f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, false, true);
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{matmul, suffix}, 1);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{input, suffix});
    auto compiledModel = ov::Core().compile_model(model,
                                                  "CPU",
                                                  ov::hint::inference_precision(ov::element::f32),
                                                  ov::streams::num(1),
                                                  ov::inference_num_threads(2));
    auto request = compiledModel.create_infer_request();

    constexpr size_t batch = 5;
    ov::Tensor originalInput(ov::element::f32, {batch, inputChannels});
    ov::Tensor suffixInput(ov::element::f32, {batch, 1});
    std::fill_n(originalInput.data<float>(), originalInput.get_size(), 1.0f);
    std::fill_n(suffixInput.data<float>(), suffixInput.get_size(), 3.0f);
    request.set_input_tensor(0, originalInput);
    request.set_input_tensor(1, suffixInput);
    request.infer();
    expectAclFullyConnected(compiledModel, 1);

    // The new batch prepares MatMul before Concat rejects the mismatched inputs.
    ov::Tensor rejectedInput(ov::element::f32, {2, inputChannels});
    std::fill_n(rejectedInput.data<float>(), rejectedInput.get_size(), 0.0f);
    request.set_input_tensor(0, rejectedInput);
    ASSERT_THROW(request.infer(), ov::Exception);

    std::fill_n(originalInput.data<float>(), originalInput.get_size(), 2.0f);
    request.set_input_tensor(0, originalInput);
    ASSERT_NO_THROW(request.infer());
    const auto output = request.get_output_tensor();
    ASSERT_THAT(output.get_shape(), ::testing::ElementsAre(batch, outputChannels + 1));
    auto expected = std::vector<float>(output.get_size(), 2.0f * inputChannels);
    for (size_t row = 0; row < batch; ++row) {
        expected[row * (outputChannels + 1) + outputChannels] = 3.0f;
    }
    const auto* data = output.data<const float>();
    EXPECT_THAT(std::vector<float>(data, data + output.get_size()), ::testing::ContainerEq(expected));
}

}  // namespace
}  // namespace ov::test

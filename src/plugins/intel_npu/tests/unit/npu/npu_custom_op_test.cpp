// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/ops/npu_custom_op.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>

#include "openvino/core/model.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"

using ov::intel_npu::op::NPUCustomOp;

namespace {

NPUCustomOp::Attributes make_attributes() {
    NPUCustomOp::Attributes attributes;
    attributes.kernel_id = "CustomFoo";
    attributes.original_type = "custom_opset::CustomFoo";
    attributes.params = {
        NPUCustomOp::make_param("flag", true),
        NPUCustomOp::make_param("small", NPUCustomOp::ParamType::i8, int64_t{-128}),
        NPUCustomOp::make_param("count", NPUCustomOp::ParamType::i32, int64_t{42}),
        NPUCustomOp::make_param("big", NPUCustomOp::ParamType::i64, std::numeric_limits<int64_t>::min()),
        NPUCustomOp::make_param("mask", NPUCustomOp::ParamType::u64, std::numeric_limits<uint64_t>::max()),
        NPUCustomOp::make_param("alpha", 0.1f),
        NPUCustomOp::make_param("beta", 0.1),
    };
    attributes.outputs = {{ov::element::f16, {1, 2, 3, 4}}, {ov::element::i32, {}}};
    return attributes;
}

NPUCustomOp::KernelResources make_resources() {
    return {R"(<CustomLayer name="CustomFoo"><Kernel type="PREBUILT"/></CustomLayer>)",
            "4000",
            {0x7F, 'E', 'L', 'F', 0x00, 0x01, 0xFF, 0x80}};
}

std::string serialize_xml(const std::shared_ptr<ov::Model>& model) {
    std::stringstream xml, bin;
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::Serialize>(xml, bin);
    manager.run_passes(model);
    return xml.str();
}

size_t count_occurrences(const std::string& text, const std::string& pattern) {
    size_t count = 0;
    for (auto pos = text.find(pattern); pos != std::string::npos; pos = text.find(pattern, pos + 1)) {
        ++count;
    }
    return count;
}

std::shared_ptr<ov::Model> make_model(const NPUCustomOp::Attributes& attributes) {
    auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 3, 4});
    auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8});
    auto op = std::make_shared<NPUCustomOp>(ov::OutputVector{a, b}, attributes);
    op->set_friendly_name("foo");
    ov::ResultVector results;
    for (const auto& output : op->outputs()) {
        results.push_back(std::make_shared<ov::op::v0::Result>(output));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{a, b});
}

std::shared_ptr<NPUCustomOp> find_custom_op(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ops()) {
        if (auto op = ov::as_type_ptr<NPUCustomOp>(node)) {
            return op;
        }
    }
    return nullptr;
}

}  // namespace

TEST(NPUCustomOpTest, InfersOutputsFromAttributes) {
    const auto model = make_model(make_attributes());
    const auto op = find_custom_op(model);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->get_output_size(), 2);
    EXPECT_EQ(op->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(op->get_output_shape(0), (ov::Shape{1, 2, 3, 4}));
    EXPECT_EQ(op->get_output_element_type(1), ov::element::i32);
    EXPECT_EQ(op->get_output_shape(1), ov::Shape{});
}

TEST(NPUCustomOpTest, ClonePreservesAttributes) {
    const auto model = make_model(make_attributes());
    const auto op = find_custom_op(model);
    ASSERT_NE(op, nullptr);
    const auto clone = ov::as_type_ptr<NPUCustomOp>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_attributes(), op->get_attributes());
}

TEST(NPUCustomOpTest, SerializeDeserializeRoundTrip) {
    const auto attributes = make_attributes();
    const auto model = make_model(attributes);

    std::stringstream xml, bin;
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::Serialize>(xml, bin);
    manager.run_passes(model);

    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<NPUCustomOp>>());
    const auto restored = core.read_model(xml.str(), ov::Tensor());
    const auto op = find_custom_op(restored);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->get_friendly_name(), "foo");
    EXPECT_EQ(op->get_attributes(), attributes);
    EXPECT_EQ(op->get_output_shape(0), (ov::Shape{1, 2, 3, 4}));
}

TEST(NPUCustomOpTest, ParamsKeepOrderTypesAndExactValues) {
    const auto attributes = make_attributes();
    const auto decoded = NPUCustomOp::decode_params(NPUCustomOp::encode_params(attributes.params));
    ASSERT_EQ(decoded, attributes.params);

    EXPECT_TRUE(NPUCustomOp::get_bool(decoded[0]));
    EXPECT_EQ(NPUCustomOp::get_int(decoded[1]), -128);
    EXPECT_EQ(decoded[2].type, NPUCustomOp::ParamType::i32);
    EXPECT_EQ(NPUCustomOp::get_int(decoded[3]), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(NPUCustomOp::get_uint(decoded[4]), std::numeric_limits<uint64_t>::max());
    // f32 and f64 values must round-trip bit-exactly, at their own precision.
    EXPECT_EQ(static_cast<float>(NPUCustomOp::get_float(decoded[5])), 0.1f);
    EXPECT_EQ(NPUCustomOp::get_float(decoded[6]), 0.1);
    EXPECT_EQ(decoded[5].type, NPUCustomOp::ParamType::f32);
    EXPECT_EQ(decoded[6].type, NPUCustomOp::ParamType::f64);
}

TEST(NPUCustomOpTest, FloatEdgeValuesRoundTrip) {
    for (const float value : {0.0f,
                              -0.0f,
                              std::numeric_limits<float>::denorm_min(),
                              std::numeric_limits<float>::max(),
                              std::numeric_limits<float>::lowest(),
                              1.0f / 3.0f}) {
        const auto param = NPUCustomOp::decode_params(NPUCustomOp::encode_params({NPUCustomOp::make_param("v", value)}));
        const auto restored = static_cast<float>(NPUCustomOp::get_float(param.at(0)));
        EXPECT_EQ(std::signbit(restored), std::signbit(value));
        EXPECT_EQ(restored, value);
    }
}

TEST(NPUCustomOpTest, RejectsOutOfRangeAndMalformedParams) {
    EXPECT_THROW(NPUCustomOp::make_param("v", NPUCustomOp::ParamType::i8, int64_t{128}), ov::Exception);
    EXPECT_THROW(NPUCustomOp::make_param("v", NPUCustomOp::ParamType::u16, uint64_t{65536}), ov::Exception);
    EXPECT_THROW(NPUCustomOp::make_param("v", NPUCustomOp::ParamType::f32, int64_t{1}), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_params("v:i32"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_params("v:i32:1.5"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_params("v:string:x"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_params("v;w:i32:1"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::encode_params({{"bad name", NPUCustomOp::ParamType::i32, "1"}}), ov::Exception);
    EXPECT_THROW(NPUCustomOp::get_int(NPUCustomOp::make_param("v", 1.0f)), ov::Exception);
}

TEST(NPUCustomOpTest, OutputsRoundTrip) {
    const std::vector<NPUCustomOp::Output> outputs{{ov::element::f32, {8}}, {ov::element::u8, {}}, {ov::element::f16, {1, 1}}};
    const auto text = NPUCustomOp::encode_outputs(outputs);
    EXPECT_EQ(text, "f32:8;u8:;f16:1,1");
    EXPECT_EQ(NPUCustomOp::decode_outputs(text), outputs);
    EXPECT_TRUE(NPUCustomOp::decode_outputs("").empty());
    EXPECT_THROW(NPUCustomOp::decode_outputs("dynamic:1"), ov::Exception);
}

TEST(NPUCustomOpTest, Base64RoundTrip) {
    EXPECT_EQ(NPUCustomOp::encode_base64({'M', 'a', 'n'}), "TWFu");
    EXPECT_EQ(NPUCustomOp::encode_base64({'M', 'a'}), "TWE=");
    EXPECT_EQ(NPUCustomOp::encode_base64({'M'}), "TQ==");
    for (size_t size = 0; size < 8; ++size) {
        std::vector<uint8_t> data(size);
        for (size_t i = 0; i < size; ++i) {
            data[i] = static_cast<uint8_t>(0xF0 + i * 37);
        }
        EXPECT_EQ(NPUCustomOp::decode_base64(NPUCustomOp::encode_base64(data)), data);
    }
    EXPECT_THROW(NPUCustomOp::decode_base64("TWF"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_base64("T=Fu"), ov::Exception);
    EXPECT_THROW(NPUCustomOp::decode_base64("TW!u"), ov::Exception);
}

TEST(NPUCustomOpTest, RejectsUnknownSchemaVersion) {
    const auto model = make_model(make_attributes());
    std::stringstream xml, bin;
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::Serialize>(xml, bin);
    manager.run_passes(model);

    auto text = xml.str();
    const auto pos = text.find("schema_version=\"1\"");
    ASSERT_NE(pos, std::string::npos);
    text.replace(pos, std::string("schema_version=\"1\"").size(), "schema_version=\"2\"");

    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<NPUCustomOp>>());
    EXPECT_THROW(core.read_model(text, ov::Tensor()), ov::Exception);
}

TEST(NPUCustomOpTest, KernelTableRoundTripsOncePerKernel) {
    // Two ops share one kernel: the model stores its resources once
    const auto attributes = make_attributes();
    auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 3, 4});
    auto first = std::make_shared<NPUCustomOp>(ov::OutputVector{a}, attributes);
    auto second = std::make_shared<NPUCustomOp>(ov::OutputVector{first->output(0)}, attributes);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{second->output(0), second->output(1)},
                                             ov::ParameterVector{a});
    const auto resources = make_resources();
    NPUCustomOp::set_kernel_resources(*model, attributes.kernel_id, resources);
    EXPECT_TRUE(NPUCustomOp::has_kernel_resources(*model, attributes.kernel_id));
    EXPECT_EQ(NPUCustomOp::get_kernel_resources(*model, attributes.kernel_id), resources);

    const auto xml = serialize_xml(model);
    EXPECT_EQ(count_occurrences(xml, NPUCustomOp::encode_base64(resources.elf)), 1);

    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<NPUCustomOp>>());
    const auto restored = core.read_model(xml, ov::Tensor());
    EXPECT_EQ(NPUCustomOp::get_kernel_resources(*restored, attributes.kernel_id), resources);
}

TEST(NPUCustomOpTest, MissingKernelResourcesThrow) {
    const auto model = make_model(make_attributes());
    EXPECT_FALSE(NPUCustomOp::has_kernel_resources(*model, "CustomFoo"));
    EXPECT_THROW(NPUCustomOp::get_kernel_resources(*model, "CustomFoo"), ov::Exception);
}

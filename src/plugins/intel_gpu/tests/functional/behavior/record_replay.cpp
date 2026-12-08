// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

#include <algorithm>
#include <string>

#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace {

ov::Core make_core() {
    return ov::Core();
}

// record/replay drives the Level Zero command-list recorder, so the whole feature
// is exercised only when the plugin runs on the Level Zero stream.
bool is_level_zero(const ov::Core& core) {
    return core.get_property(ov::test::utils::DEVICE_GPU, "GPU_RUNTIME_TYPE").as<std::string>() == "ZE";
}

// With ENABLE_ONEDNN_FOR_GPU=OFF the default stream is out-of-order and cannot record;
// such a valid configuration must be skipped instead of failing the assertion.
bool stream_recording_unsupported(const std::exception& e) {
    return std::string(e.what()).find("Stream recording is not supported") != std::string::npos;
}

bool contains(const std::vector<ov::PropertyName>& properties, const std::string& name) {
    return std::find_if(properties.begin(),
                        properties.end(),
                        [&](const ov::PropertyName& p) {
                            return p == name;
                        }) != properties.end();
}

// A dynamic-shaped model: rejected by prepare_record_replay() with the static-only
// option, accepted once the dynamic bypass is enabled.
std::shared_ptr<ov::Model> make_dynamic_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(input, scale);
    auto result = std::make_shared<ov::op::v0::Result>(mul);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "DynamicModel");
}

class TestRecordReplayGPU : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        model = ov::test::utils::make_conv_pool_relu();
    }
};

TEST_F(TestRecordReplayGPU, PropertiesAreVisibleAndReadable) {
    ov::Core core = make_core();
    const auto supported = core.get_property(ov::test::utils::DEVICE_GPU, ov::supported_properties);
    ASSERT_TRUE(contains(supported, "GPU_RECORD_REPLAY"));
    ASSERT_TRUE(contains(supported, "GPU_RECORD_REPLAY_DYNAMIC"));

    ASSERT_FALSE(core.get_property(ov::test::utils::DEVICE_GPU, "GPU_RECORD_REPLAY").as<bool>());
    ASSERT_FALSE(core.get_property(ov::test::utils::DEVICE_GPU, "GPU_RECORD_REPLAY_DYNAMIC").as<bool>());
}

TEST_F(TestRecordReplayGPU, CompileStaticModelWithRecordReplay) {
    ov::Core core = make_core();
    if (!is_level_zero(core))
        GTEST_SKIP() << "record/replay requires the Level Zero stream";
    try {
        core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::AnyMap{{"GPU_RECORD_REPLAY", true}});
    } catch (const std::exception& e) {
        if (stream_recording_unsupported(e))
            GTEST_SKIP() << "stream does not support recording (out-of-order queue)";
        throw;
    }
}

TEST_F(TestRecordReplayGPU, DynamicModelRejectedWithoutDynamicFlag) {
    ov::Core core = make_core();
    if (!is_level_zero(core))
        GTEST_SKIP() << "record/replay requires the Level Zero stream";
    const auto dynamic_model = make_dynamic_model();
    // A dynamic model is rejected by the static-only record/replay gate.
    EXPECT_ANY_THROW(
        core.compile_model(dynamic_model, ov::test::utils::DEVICE_GPU, ov::AnyMap{{"GPU_RECORD_REPLAY", true}}));
    // The dynamic bypass lets the same model through the gate.
    try {
        core.compile_model(dynamic_model,
                           ov::test::utils::DEVICE_GPU,
                           ov::AnyMap{{"GPU_RECORD_REPLAY", true}, {"GPU_RECORD_REPLAY_DYNAMIC", true}});
    } catch (const std::exception& e) {
        if (stream_recording_unsupported(e))
            GTEST_SKIP() << "stream does not support recording (out-of-order queue)";
        throw;
    }
}

}  // namespace

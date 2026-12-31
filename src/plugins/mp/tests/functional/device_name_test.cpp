// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The rank devices come from the device name, "MP:<devices>": the core treats
// MP as a virtual device, so the list arrives as ov::device::priorities and
// ov::device::properties(<device>, ...) reach the rank compilations.

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "mp/internal_properties.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/runtime/core.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::HasSubstr;

/// "<rank device type>.<id>": a device name that need not exist.
std::string named(size_t id) {
    return rank_device_type() + "." + std::to_string(id);
}

// Rejected before any device is touched, so no rank device is needed.
TEST(MPDeviceNameTest, RequiresAtLeastTwoDevices) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP"), ov::Exception, HasSubstr("at least 2 devices, got 0"));
    OV_EXPECT_THROW(core.compile_model(model, "MP:"), ov::Exception, HasSubstr("at least 2 devices, got 0"));
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + named(0)),
                    ov::Exception,
                    HasSubstr("at least 2 devices, got 1 (\"" + named(0) + "\")"));
    // A device id on MP itself becomes the list; the message shows what was understood.
    OV_EXPECT_THROW(core.compile_model(model, "MP.0"), ov::Exception, HasSubstr("got 1 (\"0\")"));
}

// Other virtual devices cannot host ranks: their names do not share one device type with the rest,
// or their plugin has no collectives.
class MPDeviceNameVirtualRankTest : public ::testing::TestWithParam<std::string> {};

TEST_P(MPDeviceNameVirtualRankTest, RejectsVirtualDevicesAsRanks) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    const auto list = GetParam() + ":" + named(0) + "," + named(1);
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + list), ov::Exception, HasSubstr("one device type"));
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPDeviceNameVirtualRankTest,
                         ::testing::Values("HETERO", "MP"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

// Properties of "MP:<devices>" are the core's to refuse (CoreTests in ov_inference_unit_tests); the MP plugin
// refuses a remote context.
TEST(MPDeviceNameTest, HasNoRemoteContextOfItsOwn) {
    TestCore core;
    const auto name = "MP:" + named(0) + "," + named(1);
    OV_EXPECT_THROW(core.create_context(name, {}), ov::Exception, HasSubstr("[MP] has no remote context of its own"));
    OV_EXPECT_THROW(core.get_default_context(name), ov::Exception, HasSubstr("[MP] has no remote context of its own"));
}

TEST(MPDeviceNameTest, ReportsItsVersionAndThoseOfTheRankDevices) {
    // The core loads the rank device plugin for its version.
    TestCore core;
    const auto versions = core.get_versions("MP:" + named(0) + "," + named(1));
    EXPECT_EQ(versions.count("MP"), 1u);
    EXPECT_EQ(versions.count(rank_device_type()), 1u);
}

TEST(MPDeviceNameTest, RejectsMixedDeviceTypes) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + named(0) + ",OTHER.0"),
                    ov::Exception,
                    HasSubstr("one device type"));
}

TEST(MPDeviceNameTest, RejectsEmptyEntry) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + named(0) + ",," + named(1)),
                    ov::Exception,
                    HasSubstr("empty entry"));
}

// A collective call is matched across the ranks by the channel of one stream.
TEST(MPDeviceNameTest, RejectsSeveralStreams) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    const auto device = "MP:" + named(0) + "," + named(1);
    OV_EXPECT_THROW(core.compile_model(model, device, ov::num_streams(2)),
                    ov::Exception,
                    HasSubstr("one stream per device"));
    OV_EXPECT_THROW(core.compile_model(model, device, ov::num_streams(ov::streams::AUTO)),
                    ov::Exception,
                    HasSubstr("one stream per device"));
    OV_EXPECT_THROW(core.compile_model(model, device, ov::device::properties(named(1), ov::num_streams(2))),
                    ov::Exception,
                    HasSubstr("one stream per device"));
}

TEST(MPDeviceNameTest, RejectsLinearAttentionState) {
    TestCore core;
    const auto device = "MP:" + named(0) + "," + named(1);
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    state->output(0).set_names({"conv_state_table.0"});
    auto sum = std::make_shared<ov::op::v1::Add>(x, state);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{x, state});
    OV_EXPECT_THROW(core.compile_model(model, device, tensor_parallel()),
                    ov::Exception,
                    HasSubstr("[MP] does not support models with linear-attention state yet: 'conv_state_table.0'"));

    // A converted model: the paged op, its state table an input of no telling name.
    const auto f32 = [](const ov::PartialShape& shape) {
        return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    };
    const auto i32 = [] {
        return std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    };
    const ov::ParameterVector
        inputs{f32({-1, 16}), f32({-1, 16, 4}), f32({16, 1, 4}), f32({16}), i32(), i32(), i32(), i32(), i32()};
    const auto conv =
        std::make_shared<ov::op::internal::PagedCausalConv1D>(ov::OutputVector(inputs.begin(), inputs.end()));
    conv->set_friendly_name("conv");
    OV_EXPECT_THROW(
        core.compile_model(std::make_shared<ov::Model>(ov::OutputVector{conv}, inputs), device, tensor_parallel()),
        ov::Exception,
        HasSubstr("[MP] does not support models with linear-attention state yet: 'conv'"));
}

// The kind of parallelism has no default: what the model is split into depends on it.
TEST(MPDeviceNameTest, RequiresTheParallelism) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + named(0) + "," + named(1)),
                    ov::Exception,
                    HasSubstr("[MP] compile_model needs the kind of parallelism: set MP_PARALLELISM"));
}

// Nor does the plugin report one until the caller chooses it.
TEST(MPDeviceNameTest, ReportsNoParallelismUntilSet) {
    TestCore core;
    EXPECT_TRUE(core.get_property("MP", ov::mp::parallelism.name()).empty());
    core.set_property("MP", ov::mp::parallelism(ov::mp::Parallelism::TENSOR));
    EXPECT_EQ(core.get_property("MP", ov::mp::parallelism), ov::mp::Parallelism::TENSOR);
}

class MPDeviceNameParallelismTest : public ::testing::TestWithParam<ov::mp::Parallelism> {};

TEST_P(MPDeviceNameParallelismTest, RejectsAParallelismItDoesNotRun) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    std::ostringstream name;
    name << GetParam();
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + named(0) + "," + named(1), ov::mp::parallelism(GetParam())),
                    ov::Exception,
                    HasSubstr("[MP] MP_PARALLELISM " + name.str() + " is not supported yet; supported: TENSOR"));
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPDeviceNameParallelismTest,
                         ::testing::Values(ov::mp::Parallelism::PIPELINE, ov::mp::Parallelism::DATA),
                         ::testing::PrintToStringParamName());

// A device plugin with collectives that cannot serve the devices, e.g. GPU on the OpenCL runtime: refused with its
// reason before anything is compiled.
TEST(MPDeviceNameTest, RejectsRankDevicesWithoutCollectives) {
    const std::string reason = "the runtime has no collectives";
    const ov::test::mp_mock::ScopedSettings settings({.unsupported_reason = reason});
    TestCore core;
    const std::vector<std::string> devices{rank_device(0), rank_device(1)};
    ASSERT_EQ(core.get_property(rank_device_type(),
                                ov::mp::internal::communication_support.name(),
                                {{ov::mp::internal::device_group.name(), devices}})
                  .as<std::string>(),
              reason);
    OV_EXPECT_THROW(core.compile_model(make_transformer_block(BlockConfig{}), mp_device(2), tensor_parallel()),
                    ov::Exception,
                    HasSubstr("[MP] " + reason + "; communication backends available for " + devices[0] + "," +
                              devices[1] + ": none"));
}

TEST(MPDeviceNameTest, RejectsAnUnknownParallelism) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(
        core.compile_model(model, "MP:" + named(0) + "," + named(1), ov::AnyMap{{"MP_PARALLELISM", "ROW_ONLY"}}),
        ov::Exception,
        HasSubstr("Invalid value: ROW_ONLY for property: MP_PARALLELISM"));
}

TEST(MPDeviceNameTest, RejectsWhatIsNoModelOrProperty) {
    TestCore core;
    OV_EXPECT_THROW(core.query_model(nullptr, "MP:" + named(0) + "," + named(1)),
                    ov::Exception,
                    HasSubstr("[MP] query_model: model is null"));
    OV_EXPECT_THROW(std::ignore = core.get_property("MP", "MP_NO_SUCH_PROPERTY"),
                    ov::Exception,
                    HasSubstr("[MP] Unsupported property: MP_NO_SUCH_PROPERTY"));
}

}  // namespace
}  // namespace ov::mp::tp::tests

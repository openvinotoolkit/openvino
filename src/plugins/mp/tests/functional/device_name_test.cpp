// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The rank devices come from the device name, "MP:<devices>": the core treats
// MP as a virtual device, so the list arrives as ov::device::priorities and
// ov::device::properties(<device>, ...) reach the rank compilations.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <future>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>

#include "common_test_utils/test_assertions.hpp"
#include "mp/internal_properties.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/common_util.hpp"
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

// The core treats "MP:<devices>" as it treats the other virtual devices with their devices.
TEST(MPDeviceNameTest, TheCoreTreatsItLikeTheOtherVirtualDevices) {
    TestCore core;
    const auto name = "MP:" + named(0) + "," + named(1);
    OV_EXPECT_THROW(core.get_property(name, ov::supported_properties),
                    ov::Exception,
                    HasSubstr("You can only get_property of the MP itself"));
    OV_EXPECT_THROW(core.set_property(name, ov::enable_profiling(true)),
                    ov::Exception,
                    HasSubstr("set_property is supported only for MP itself"));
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

class MPDevicePropertiesTest : public ::testing::Test {
protected:
    /// The rank device plugin's answer to whether it can serve `devices` with `backend`.
    static std::string support(ov::Core& core, const std::vector<std::string>& devices, const std::string& backend) {
        return core
            .get_property(rank_device_type(),
                          ov::mp::internal::communication_support.name(),
                          {{ov::mp::internal::device_group.name(), devices},
                           {ov::mp::internal::communication_backend.name(), backend}})
            .as<std::string>();
    }

    /// The backends the rank device plugin has for `devices`.
    static std::vector<std::string> backends(ov::Core& core, const std::vector<std::string>& devices) {
        return core
            .get_property(rank_device_type(),
                          ov::mp::internal::communication_backends.name(),
                          {{ov::mp::internal::device_group.name(), devices}})
            .as<std::vector<std::string>>();
    }
};

// A property for the device type reaches the ranks; the compiled model answers
// rank properties from rank 0.
class MPDevicePropertiesPrecisionTest : public MPDevicePropertiesTest,
                                        public ::testing::WithParamInterface<ov::element::Type> {};

TEST_P(MPDevicePropertiesPrecisionTest, DeviceTypePropertiesReachRanks) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    auto compiled =
        core.compile_model(model,
                           mp_device(2),
                           tensor_parallel(),
                           ov::device::properties(rank_device_type(), ov::hint::inference_precision(GetParam())));
    EXPECT_EQ(compiled.get_property(ov::hint::inference_precision), GetParam());
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPDevicePropertiesPrecisionTest,
                         ::testing::Values(ov::element::f32, ov::element::f16),
                         [](const ::testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

// A property for one device applies to that rank only, over the device type's.
TEST_F(MPDevicePropertiesTest, PerDevicePropertiesOverrideDeviceType) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    auto compiled =
        core.compile_model(model,
                           mp_device(2),
                           tensor_parallel(),
                           ov::device::properties(rank_device_type(), ov::hint::inference_precision(ov::element::f16)),
                           ov::device::properties(rank_device(0), ov::hint::inference_precision(ov::element::f32)));
    EXPECT_EQ(compiled.get_property(ov::hint::inference_precision), ov::element::f32);
}

// What the rank devices can serve is the device plugin's answer, given before
// anything is compiled, with its reason and the backends that would serve them.
TEST_F(MPDevicePropertiesTest, RejectsAGroupTheDevicePluginCannotServe) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    const std::vector<std::string> devices{rank_device(0), rank_device(1)};
    const auto unknown_backend = support(core, devices, "NO_SUCH_BACKEND");
    ASSERT_NE(unknown_backend, "");
    OV_EXPECT_THROW(
        core.compile_model(model, mp_device(2), tensor_parallel(), ov::mp::communication_backend("NO_SUCH_BACKEND")),
        ov::Exception,
        HasSubstr(unknown_backend + "; communication backends available for " + devices[0] + "," + devices[1] + ": " +
                  ov::util::join(backends(core, devices), ",")));

    const auto repeated = support(core, {rank_device(0), rank_device(0)}, ov::mp::auto_backend);
    if (repeated.empty())
        GTEST_SKIP() << "the device plugin serves several ranks on one device";
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + rank_device(0) + "," + rank_device(0), tensor_parallel()),
                    ov::Exception,
                    HasSubstr(repeated));
    // The same device under its default name.
    const auto aliased = support(core, {rank_device_type(), rank_device(0)}, ov::mp::auto_backend);
    EXPECT_NE(aliased, "");
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + rank_device_type() + "," + rank_device(0), tensor_parallel()),
                    ov::Exception,
                    HasSubstr(aliased));
}

/// A device id the device plugin does not know.
struct MissingDevice {
    std::string name;
    std::string id;
};

void PrintTo(const MissingDevice& missing, std::ostream* os) {
    *os << missing.id;
}

class MPDevicePropertiesMissingDeviceTest : public MPDevicePropertiesTest,
                                            public ::testing::WithParamInterface<MissingDevice> {};

// Device names the device plugin does not know: refused with its reason before anything is compiled.
TEST_P(MPDevicePropertiesMissingDeviceTest, RejectsDevicesThatDoNotExist) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    const auto missing = rank_device_type() + "." + GetParam().id;
    const auto reason = support(core, {rank_device(0), missing}, ov::mp::auto_backend);
    ASSERT_NE(reason, "");
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + rank_device(0) + "," + missing, tensor_parallel()),
                    ov::Exception,
                    HasSubstr(reason));
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPDevicePropertiesMissingDeviceTest,
                         ::testing::Values(MissingDevice{"OutOfRange", "99"},
                                           MissingDevice{"Negative", "-1"},
                                           MissingDevice{"NotANumber", "x"}),
                         [](const ::testing::TestParamInfo<MissingDevice>& info) {
                             return info.param.name;
                         });

// With too little device memory free the rank weights do not fit: the compilation stops before any rank is built
// and says how many devices it would take.
TEST_F(MPDevicePropertiesTest, RejectsWeightsThatDoNotFitTheDevice) {
    const ov::test::mp_mock::ScopedSettings small_devices({.total_memory = 64 * 1024});
    TestCore core;
    OV_EXPECT_THROW(core.compile_model(make_transformer_block(BlockConfig{}), mp_device(2), tensor_parallel()),
                    ov::Exception,
                    HasSubstr("The model does not fit even split over 2 devices: rank 0 needs at least"));
}

// The memory check counts the f32 constants in the precision the ranks infer in: f16 halves them, f32 and the
// ACCURACY mode keep them whole.
TEST_F(MPDevicePropertiesTest, MemoryCheckCountsTheWeightsInTheRankPrecision) {
    const BlockConfig config;
    size_t in_f16 = 0;
    size_t in_f32 = 0;
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const auto rank_model = make_transformer_block(config, RankView{rank, 2});
        in_f16 = std::max(in_f16, constant_bytes(*rank_model, 2));
        in_f32 = std::max(in_f32, constant_bytes(*rank_model));
    }
    ASSERT_LT(in_f16, in_f32) << "the model has no f32 constants";
    const ov::test::mp_mock::ScopedSettings devices({.total_memory = (in_f16 + in_f32) / 2});
    TestCore core;
    const auto model = make_transformer_block(config);
    const auto f16 = ov::hint::inference_precision(ov::element::f16);
    const auto f32 = ov::hint::inference_precision(ov::element::f32);
    const auto accuracy = ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY);
    const auto does_not_fit = HasSubstr("The model does not fit even split over 2 devices");
    OV_ASSERT_NO_THROW(core.compile_model(model, mp_device(2), tensor_parallel(), f16));
    OV_EXPECT_THROW(core.compile_model(model, mp_device(2), tensor_parallel(), f32), ov::Exception, does_not_fit);
    OV_EXPECT_THROW(core.compile_model(model, mp_device(2), tensor_parallel(), f16, accuracy),
                    ov::Exception,
                    does_not_fit);
}

TEST_F(MPDevicePropertiesTest, RejectsADevicePluginWithoutCollectives) {
    TestCore core;
    ov::test::mp_mock::register_devices(core, "MOCKNC", /*collectives=*/false);
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP:MOCKNC.0,MOCKNC.1", tensor_parallel()),
                    ov::Exception,
                    HasSubstr("the MOCKNC plugin does not support model-parallel collectives"));
}

// The backend name reaches the device plugin unchanged; the compiled model
// reports its world size.
TEST_F(MPDevicePropertiesTest, NamedBackendAndWorldSize) {
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    const auto available = backends(core, {rank_device(0), rank_device(1)});
    ASSERT_FALSE(available.empty());
    auto compiled = core.compile_model(model,
                                       mp_device(2),
                                       ov::mp::communication_backend(available.front()),
                                       ov::mp::parallelism(ov::mp::Parallelism::TENSOR));
    EXPECT_EQ(compiled.get_property(ov::mp::internal::world_size.name()).as<uint32_t>(), 2u);
    EXPECT_EQ(compiled.get_property(ov::num_streams), ov::streams::Num{1});
}

// An MP model has no single device: its context hands out host memory only, and
// an input in that memory gives the same result as one in ordinary memory.
TEST_F(MPDevicePropertiesTest, ContextGivesHostTensorsOnly) {
    TestCore core;
    const BlockConfig config;
    auto compiled = core.compile_model(make_transformer_block(config), mp_device(2), tensor_parallel());
    auto context = compiled.get_context();
    EXPECT_EQ(context.get_device_name(), "MP");
    OV_EXPECT_THROW(context.create_tensor(ov::element::f32, ov::Shape{1, 4}, ov::AnyMap{}),
                    ov::Exception,
                    HasSubstr("an MP model has no single device"));

    const ov::Shape shape{1, 5, config.hidden};
    ov::Tensor plain(ov::element::f32, shape);
    auto host = context.create_host_tensor(ov::element::f32, shape);
    for (size_t i = 0; i < plain.get_size(); ++i) {
        plain.data<float>()[i] = static_cast<float>(i % 13) * 0.01f;
    }
    plain.copy_to(host);

    auto request = compiled.create_infer_request();
    request.set_input_tensor(plain);
    request.infer();
    ov::Tensor expected(request.get_output_tensor().get_element_type(), request.get_output_tensor().get_shape());
    request.get_output_tensor().copy_to(expected);

    request.set_input_tensor(host);
    request.infer();
    const auto actual = request.get_output_tensor();
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.get_byte_size()), 0);
}

// Two MP models over the same devices, listed in opposite rank order, inferred
// from two threads at once: their requests take the devices one at a time and
// in one order, so neither deadlocks nor sees the other's data.
TEST_F(MPDevicePropertiesTest, OverlappingModelsRunConcurrently) {
    TestCore core;
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    auto forward = core.compile_model(model, mp_device(2), tensor_parallel());
    auto backward = core.compile_model(model, "MP:" + rank_device(1) + "," + rank_device(0), tensor_parallel());

    ov::Tensor input(ov::element::f32, ov::Shape{1, 5, config.hidden});
    for (size_t i = 0; i < input.get_size(); ++i) {
        input.data<float>()[i] = static_cast<float>(i % 11) * 0.02f;
    }
    auto run = [&input](ov::CompiledModel& compiled, size_t iterations) {
        auto request = compiled.create_infer_request();
        request.set_input_tensor(input);
        std::vector<float> first;
        for (size_t i = 0; i < iterations; ++i) {
            request.infer();
            const auto output = request.get_output_tensor();
            const auto* data = output.data<const float>();
            std::vector<float> values(data, data + output.get_size());
            if (i == 0) {
                first = std::move(values);
            } else if (values != first) {
                return false;
            }
        }
        return true;
    };

    auto forward_done = std::async(std::launch::async, [&] {
        return run(forward, 50);
    });
    auto backward_done = std::async(std::launch::async, [&] {
        return run(backward, 50);
    });
    EXPECT_TRUE(forward_done.get());
    EXPECT_TRUE(backward_done.get());
}

}  // namespace
}  // namespace ov::mp::tp::tests

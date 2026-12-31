// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The rank devices behind "MP:<devices>": the properties that reach them, what their device plugin refuses before
// anything is compiled, and the compiled model's context and device order.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <future>
#include <ostream>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "mp/internal_properties.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/common_util.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::HasSubstr;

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
TEST_F(MPDevicePropertiesTest, RejectsABackendTheDevicesDoNotHave) {
    TestCore core;
    const std::vector<std::string> devices{rank_device(0), rank_device(1)};
    const auto unknown_backend = support(core, devices, "NO_SUCH_BACKEND");
    ASSERT_NE(unknown_backend, "");
    OV_EXPECT_THROW(core.compile_model(make_transformer_block(BlockConfig{}),
                                       mp_device(2),
                                       tensor_parallel(),
                                       ov::mp::communication_backend("NO_SUCH_BACKEND")),
                    ov::Exception,
                    HasSubstr(unknown_backend + "; communication backends available for " + devices[0] + "," +
                              devices[1] + ": " + ov::util::join(backends(core, devices), ",")));
}

// One device named twice, also once under its default name: the mock serves neither.
TEST_F(MPDevicePropertiesTest, RejectsADeviceRepeatedInTheGroup) {
    TestCore core;
    const auto repeated = support(core, {rank_device(0), rank_device(0)}, ov::mp::auto_backend);
    ASSERT_NE(repeated, "");
    const auto model = make_transformer_block(BlockConfig{});
    OV_EXPECT_THROW(core.compile_model(model, "MP:" + rank_device(0) + "," + rank_device(0), tensor_parallel()),
                    ov::Exception,
                    HasSubstr(repeated));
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
// and says how many devices it would take. The memory taken by a tensor counts, not the total alone.
TEST_F(MPDevicePropertiesTest, RejectsWeightsThatDoNotFitTheDevice) {
    constexpr uint64_t total = uint64_t{64} << 20;
    const ov::test::mp_mock::ScopedSettings devices({.total_memory = total});
    TestCore core;
    const auto model = make_transformer_block(BlockConfig{});
    OV_ASSERT_NO_THROW(core.compile_model(model, mp_device(2), tensor_parallel()));
    const auto taken = core.get_default_context(rank_device(0)).create_tensor(ov::element::u8, {total - 64 * 1024}, {});
    OV_EXPECT_THROW(core.compile_model(model, mp_device(2), tensor_parallel()),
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

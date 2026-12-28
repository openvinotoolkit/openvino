// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The MP plugin's options end to end: what it lists, what it forwards to the
// rank contexts, the state API on a split model, and the request driven
// asynchronously, from two threads and past its compiled model.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "mp/internal_properties.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/util/container_util.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::HasSubstr;

constexpr size_t world_size = 2;

ov::Tensor to_host(const ov::Tensor& tensor) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    return host;
}

ov::Tensor infer(ov::InferRequest& request, const ov::Tensor& input) {
    request.set_input_tensor(input);
    request.infer();
    return to_host(request.get_output_tensor(0));
}

void expect_same_bits(const ov::Tensor& expected, const ov::Tensor& actual) {
    ASSERT_EQ(expected.get_shape(), actual.get_shape());
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.get_byte_size()), 0);
}

/// Sets an environment variable for the lifetime of the object.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : m_name(name) {
#ifdef _WIN32
        _putenv_s(name, value.c_str());
#else
        setenv(name, value.c_str(), 1);
#endif
    }
    ~ScopedEnv() {
#ifdef _WIN32
        _putenv_s(m_name, "");
#else
        unsetenv(m_name);
#endif
    }

private:
    const char* m_name;
};

// Listed by the plugin: the release options only; tuning knobs and debug options are not.
TEST(MPOptionsTest, ListsItsReleaseOptions) {
    TestCore core;
    const auto supported = core.get_property("MP", ov::supported_properties);
    for (const auto* name : {ov::device::priorities.name(),
                             ov::mp::parallelism.name(),
                             ov::mp::communication_backend.name(),
                             ov::mp::communication_timeout_ms.name(),
                             ov::mp::communication_buffer_size.name()}) {
        EXPECT_TRUE(ov::util::contains(supported, name)) << name;
    }
    for (const auto* name : {ov::mp::input_stage_max_bytes.name(),
                             ov::mp::verbose.name(),
                             ov::mp::tp::shard_only.name(),
                             ov::mp::tp::dump_sharding_states.name()}) {
        EXPECT_FALSE(ov::util::contains(supported, name)) << name;
    }
}

TEST(MPOptionsTest, RejectsANegativeTimeout) {
    TestCore core;
    OV_EXPECT_THROW(core.compile_model(make_transformer_block(BlockConfig{}),
                                       "MP:" + rank_device_type() + ".0," + rank_device_type() + ".1",
                                       {tensor_parallel(), {ov::mp::communication_timeout_ms.name(), int64_t{-1}}}),
                    ov::Exception,
                    HasSubstr("MP_COMMUNICATION_TIMEOUT_MS"));
}

// The parallelism is part of the cache key: a blob holds the model split one way.
TEST(MPOptionsTest, TheParallelismIsACachingProperty) {
    TestCore core;
    const auto caching = core.get_property("MP", ov::internal::caching_properties);
    EXPECT_TRUE(ov::util::contains(caching, ov::mp::parallelism.name()));
}

class MPOptionsOnDevicesTest : public ::testing::Test {
protected:
    ov::Tensor run(const std::shared_ptr<ov::Model>& model, const ov::Tensor& input, ov::AnyMap config = {}) {
        config.insert(tensor_parallel());
        auto request = core.compile_model(model, mp_device(world_size), config).create_infer_request();
        return infer(request, input);
    }

    TestCore core;
};

// Set on the plugin instead of the call, the parallelism counts as chosen just the same.
TEST_F(MPOptionsOnDevicesTest, TheParallelismCanBeSetOnThePlugin) {
    core.set_property("MP", {tensor_parallel()});
    EXPECT_NO_THROW(core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size)));
}

// The staging size reaches the rank contexts, and the ranks run with it.
TEST_F(MPOptionsOnDevicesTest, ACommBufferSizeReachesTheRankContexts) {
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    const auto input = make_block_input(config, 16);
    const auto whole = run(model, input);
    auto compiled = core.compile_model(model,
                                       mp_device(world_size),
                                       {tensor_parallel(), {ov::mp::communication_buffer_size.name(), uint64_t{4096}}});
    // A mock rank model answers what its MP context was created with.
    EXPECT_EQ(compiled.get_property(ov::mp::internal::communication_buffer_size.name()).as<uint64_t>(), 4096u);
    auto request = compiled.create_infer_request();
    expect_same_bits(whole, infer(request, input));
}

TEST_F(MPOptionsOnDevicesTest, TheTimeoutReachesTheRankContexts) {
    auto compiled = core.compile_model(make_transformer_block(BlockConfig{}),
                                       mp_device(world_size),
                                       {tensor_parallel(), {ov::mp::communication_timeout_ms.name(), int64_t{1234}}});
    // A mock rank model answers what its MP context was created with.
    EXPECT_EQ(compiled.get_property(ov::mp::internal::communication_timeout_ms.name()).as<int64_t>(), 1234);
}

// A staging no device can allocate is refused by name before any context exists.
TEST_F(MPOptionsOnDevicesTest, RejectsAStagingLargerThanADeviceAllocates) {
    OV_EXPECT_THROW(
        core.compile_model(make_transformer_block(BlockConfig{}),
                           mp_device(world_size),
                           {tensor_parallel(), {ov::mp::communication_buffer_size.name(), uint64_t{1} << 60}}),
        ov::Exception,
        HasSubstr("MP_COMMUNICATION_BUFFER_SIZE of 1152921504606846976 bytes is more than"));
}

// Inputs copied through plugin-owned host memory or handed over as they are: the same result.
TEST_F(MPOptionsOnDevicesTest, InputStagingDoesNotChangeTheResult) {
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    const auto input = make_block_input(config, 16);
    const auto staged = run(model, input);
    ScopedEnv never_staged("OV_MP_INPUT_STAGE_MAX_BYTES", "0");
    expect_same_bits(staged, run(model, input));
}

// An output tensor the caller sets is the one the result is written to.
TEST_F(MPOptionsOnDevicesTest, WritesTheResultIntoTheCallersOutputTensor) {
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    const auto input = make_block_input(config, 16);
    const auto expected = run(model, input);

    auto request = core.compile_model(model, mp_device(world_size), tensor_parallel()).create_infer_request();
    ov::Tensor output(expected.get_element_type(), expected.get_shape());
    std::memset(output.data(), 0, output.get_byte_size());
    request.set_output_tensor(output);
    request.set_input_tensor(input);
    request.infer();
    expect_same_bits(expected, output);
    EXPECT_EQ(request.get_output_tensor().data(), output.data());
}

// An output tensor of the caller's that no longer fits the model fails the call before any rank runs, so the
// request works again once the tensor fits.
TEST_F(MPOptionsOnDevicesTest, AnOutputTensorThatNoLongerFitsFailsBeforeTheRanksRun) {
    const BlockConfig config;
    const auto block = make_transformer_block(config);
    // Pooled over the tokens, so that the output shape is static and the tensor is checked against it.
    const auto tokens = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto pooled = std::make_shared<ov::op::v1::ReduceMean>(block->get_results()[0]->input_value(0), tokens);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{pooled}, block->get_parameters());
    const auto input = make_block_input(config, 16);
    const auto expected = run(model, input);

    auto request = core.compile_model(model, mp_device(world_size), tensor_parallel()).create_infer_request();
    ov::Tensor output(expected.get_element_type(), expected.get_shape());
    request.set_output_tensor(output);
    request.set_input_tensor(input);
    output.set_shape({1, config.hidden - 1});
    OV_EXPECT_THROW_HAS_SUBSTRING(request.infer(), ov::Exception, "output tensor size is not equal");

    output.set_shape(expected.get_shape());
    request.infer();
    expect_same_bits(expected, output);
}

TEST_F(MPOptionsOnDevicesTest, RunsAsynchronouslyAndCallsBack) {
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    const auto input = make_block_input(config, 16);
    const auto expected = run(model, input);

    auto request = core.compile_model(model, mp_device(world_size), tensor_parallel()).create_infer_request();
    std::promise<std::exception_ptr> called;
    auto callback = called.get_future();
    request.set_callback([&](std::exception_ptr error) {
        called.set_value(error);
    });
    request.set_input_tensor(input);
    request.start_async();
    ASSERT_EQ(callback.wait_for(std::chrono::minutes{1}), std::future_status::ready);
    request.wait();
    EXPECT_EQ(callback.get(), nullptr);
    expect_same_bits(expected, to_host(request.get_output_tensor(0)));
}

// Two requests of one model take the devices in turn: neither waits for the other forever nor sees its data.
TEST_F(MPOptionsOnDevicesTest, TwoRequestsOfOneModelRunFromTwoThreads) {
    const BlockConfig config;
    auto compiled = core.compile_model(make_transformer_block(config), mp_device(world_size), tensor_parallel());
    auto first = compiled.create_infer_request();
    auto second = compiled.create_infer_request();
    const auto first_input = make_block_input(config, 16, 1);
    const auto second_input = make_block_input(config, 7, 2);
    const auto first_expected = infer(first, first_input);
    const auto second_expected = infer(second, second_input);
    for (int round = 0; round < 10; ++round) {
        auto first_done = std::async(std::launch::async, [&] {
            return infer(first, first_input);
        });
        auto second_done = std::async(std::launch::async, [&] {
            return infer(second, second_input);
        });
        expect_same_bits(first_expected, first_done.get());
        expect_same_bits(second_expected, second_done.get());
    }
}

TEST_F(MPOptionsOnDevicesTest, ARequestOutlivesItsCompiledModelAndCore) {
    const BlockConfig config;
    const auto model = make_transformer_block(config);
    const auto input = make_block_input(config, 16);
    const auto expected = run(model, input);
    ov::InferRequest request;
    {
        TestCore other;
        request = other.compile_model(model, mp_device(world_size), tensor_parallel()).create_infer_request();
    }
    expect_same_bits(expected, infer(request, input));
}

// After a reset every rank's slice of the state starts over: a prompt gives what it gave first.
TEST_F(MPOptionsOnDevicesTest, ResetStateStartsEveryRankOver) {
    BlockConfig config;
    config.stateful = true;
    auto compiled = core.compile_model(make_transformer_block(config), mp_device(world_size), tensor_parallel());
    auto request = compiled.create_infer_request();
    const auto prompt = make_block_input(config, 16, 1);
    const auto other = make_block_input(config, 16, 2);

    const auto first = infer(request, prompt);
    const auto after_prompt = infer(request, other);
    request.reset_state();
    expect_same_bits(first, infer(request, prompt));

    // The run in between did read the state, or the reset proved nothing.
    auto fresh = compiled.create_infer_request();
    const auto alone = infer(fresh, other);
    EXPECT_NE(std::memcmp(alone.data(), after_prompt.data(), alone.get_byte_size()), 0);
}

// A state the ranks split by KV head is set whole, with all of its KV heads.
TEST_F(MPOptionsOnDevicesTest, RejectsAStateOfOtherKvHeads) {
    BlockConfig config;
    config.stateful = true;
    auto request = core.compile_model(make_transformer_block(config), mp_device(world_size), tensor_parallel())
                       .create_infer_request();
    const ov::Tensor half(ov::element::f32, {1, config.num_kv_heads / 2, 4, config.head_dim});
    for (auto& state : request.query_state()) {
        OV_EXPECT_THROW(state.set_state(half),
                        ov::Exception,
                        ::testing::HasSubstr("takes a tensor of all its KV heads"));
    }
}

TEST_F(MPOptionsOnDevicesTest, AWholeVocabularyProjectionGivesTheSameLogits) {
    const BlockConfig config;
    const auto model = make_block_with_lm_head(config, 768);
    const auto input = make_block_input(config, 16);
    const ov::AnyMap f32{ov::hint::inference_precision(ov::element::f32)};
    const auto sharded = run(model, input, f32);
    ScopedEnv whole("OV_MP_TP_DISABLE_LM_HEAD_SHARDING", "YES");
    ov::test::utils::compare(sharded, run(model, input, f32), 1e-5, 1e-5);
}

// The option changes the rank models, so an entry cached with it is not loaded without it.
TEST_F(MPOptionsOnDevicesTest, AWholeVocabularyProjectionGetsItsOwnCacheEntry) {
    const auto dir = std::filesystem::temp_directory_path() / "ov_mp_lm_head_cache_test";
    std::filesystem::remove_all(dir);
    core.set_property(ov::cache_dir(dir.string()));
    const auto model = make_block_with_lm_head(BlockConfig{}, 768);
    const auto from_cache = [&] {
        return core.compile_model(model, mp_device(world_size), tensor_parallel()).get_property(ov::loaded_from_cache);
    };
    EXPECT_FALSE(from_cache());
    {
        ScopedEnv whole("OV_MP_TP_DISABLE_LM_HEAD_SHARDING", "YES");
        EXPECT_FALSE(from_cache());
        EXPECT_TRUE(from_cache());
    }
    EXPECT_TRUE(from_cache());
    core.set_property(ov::cache_dir(""));
    std::filesystem::remove_all(dir);
}

#ifdef ENABLE_MP_DEBUG_CAPS

TEST_F(MPOptionsOnDevicesTest, DumpsTheShardingStates) {
    const auto dir = std::filesystem::temp_directory_path() / "ov_mp_sharding_states_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        ScopedEnv dump("OV_MP_TP_DUMP_SHARDING_STATES", dir.string());
        core.compile_model(make_transformer_block(BlockConfig{}), mp_device(world_size), tensor_parallel());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        files.push_back(entry.path());
    std::filesystem::remove_all(dir);
    ASSERT_EQ(files.size(), 1u);
    EXPECT_THAT(files.front().filename().string(), HasSubstr("_2ranks.txt"));
}

#endif  // ENABLE_MP_DEBUG_CAPS

}  // namespace
}  // namespace ov::mp::tp::tests

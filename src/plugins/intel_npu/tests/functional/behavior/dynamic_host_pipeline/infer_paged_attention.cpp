// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common/utils.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace ov {
namespace test {
namespace behavior {

namespace {

constexpr size_t NUM_Q_HEADS = 4;
constexpr size_t NUM_KV_HEADS = 2;
constexpr size_t HEAD_SIZE = 64;
constexpr size_t BLOCK_SIZE = 64;
constexpr size_t NUM_BLOCKS = 8;
constexpr float SCALE = 0.125f;
constexpr double OUTPUT_TOLERANCE = 1e-2;

const std::string KEY_CACHE = "key_cache.0";
const std::string VALUE_CACHE = "value_cache.0";

// A sequence owns the physical blocks in its block table, in logical order. Out-of-order block ids check that the
// kernel follows the table.
struct Sequence {
    std::vector<int32_t> blocks;
    std::vector<float> keys;    // [length, NUM_KV_HEADS * HEAD_SIZE], every token stored so far
    std::vector<float> values;  // [length, NUM_KV_HEADS * HEAD_SIZE]
    size_t length = 0;
};

// The new tokens of one call: how many each sequence gets.
using Step = std::vector<size_t>;

std::shared_ptr<ov::Model> makePagedAttentionModel() {
    ov::ParameterVector parameters;
    const auto parameter = [&](ov::element::Type type, const ov::PartialShape& shape, const std::string& name) {
        auto node = std::make_shared<ov::op::v0::Parameter>(type, shape);
        node->set_friendly_name(name);
        node->output(0).get_tensor().set_names({name});
        parameters.push_back(node);
        return node;
    };
    const auto i32 = ov::element::i32;
    const auto f32 = ov::element::f32;
    const ov::PartialShape dyn{ov::Dimension::dynamic()};
    const auto qkv = static_cast<int64_t>(NUM_KV_HEADS * HEAD_SIZE);

    // The caches are what SDPAToPagedAttention leaves: dynamic type and shape. The plugin gives them the NPU layout.
    const ov::OutputVector inputs{
        parameter(ov::element::f16, {-1, static_cast<int64_t>(NUM_Q_HEADS * HEAD_SIZE)}, "query"),
        parameter(ov::element::f16, {-1, qkv}, "key"),
        parameter(ov::element::f16, {-1, qkv}, "value"),
        parameter(ov::element::dynamic, ov::PartialShape::dynamic(4), KEY_CACHE),
        parameter(ov::element::dynamic, ov::PartialShape::dynamic(4), VALUE_CACHE),
        parameter(i32, dyn, "past_lens"),
        parameter(i32, dyn, "subsequence_begins"),
        parameter(i32, dyn, "block_indices"),
        parameter(i32, dyn, "block_indices_begins"),
        ov::op::v0::Constant::create(f32, ov::Shape{}, {SCALE}),
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),  // sliding_window
        ov::op::v0::Constant::create(f32, ov::Shape{0}, {}),  // alibi_slopes
        parameter(i32, ov::PartialShape{}, "max_context_len"),
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),           // score_aggregation_window
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),           // rotated_block_indices
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),           // rotation_deltas
        ov::op::v0::Constant::create(f32, ov::Shape{0}, {}),           // rotation_trig_lut
        ov::op::v0::Constant::create(f32, ov::Shape{0}, {}),           // xattention_threshold
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),           // xattention_block_size
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),           // xattention_stride
        ov::op::v0::Constant::create(f32, ov::Shape{0, 0, 0, 0}, {}),  // sinks
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),           // adaptive_rkv_start_size
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),           // adaptive_rkv_evictable_sizes
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),           // adaptive_rkv_diversity_block_set_indices
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),  // adaptive_rkv_diversity_block_set_indices_begins
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),  // token_type_ids
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, {}),  // qq_bias
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),              // qq_bias_begins
    };
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(inputs);
    pa->get_rt_info()["num_k_heads"] = NUM_KV_HEADS;
    pa->get_rt_info()["k_head_size"] = HEAD_SIZE;
    pa->get_rt_info()["num_v_heads"] = NUM_KV_HEADS;
    pa->get_rt_info()["v_head_size"] = HEAD_SIZE;

    auto result = std::make_shared<ov::op::v0::Result>(pa->output(0));
    return std::make_shared<ov::Model>(ov::ResultVector{result}, parameters, "PagedAttention");
}

// Values rounded to f16, so the reference and the expected cache contents see exactly what the device gets.
std::vector<float> randomF16Values(std::mt19937& generator, size_t count) {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (auto& value : values) {
        value = static_cast<float>(ov::float16(distribution(generator)));
    }
    return values;
}

ov::Tensor makeF16Tensor(const std::vector<float>& values, const ov::Shape& shape) {
    ov::Tensor tensor(ov::element::f16, shape);
    std::transform(values.begin(), values.end(), tensor.data<ov::float16>(), [](float value) {
        return ov::float16(value);
    });
    return tensor;
}

ov::Tensor makeI32Tensor(const std::vector<int32_t>& values, const ov::Shape& shape) {
    ov::Tensor tensor(ov::element::i32, shape);
    std::copy(values.begin(), values.end(), tensor.data<int32_t>());
    return tensor;
}

// Causal attention of the new tokens of one sequence over every token stored for it, in double.
void referenceAttention(const Sequence& sequence,
                        const std::vector<float>& query,
                        size_t firstToken,
                        size_t pastLength,
                        size_t numNewTokens,
                        std::vector<double>& output) {
    constexpr size_t group = NUM_Q_HEADS / NUM_KV_HEADS;
    constexpr size_t qRow = NUM_Q_HEADS * HEAD_SIZE;
    constexpr size_t kvRow = NUM_KV_HEADS * HEAD_SIZE;
    for (size_t t = 0; t < numNewTokens; ++t) {
        const size_t contextLength = pastLength + t + 1;
        for (size_t h = 0; h < NUM_Q_HEADS; ++h) {
            const size_t kvHead = h / group;
            const float* q = &query[(firstToken + t) * qRow + h * HEAD_SIZE];
            std::vector<double> logits(contextLength);
            for (size_t pos = 0; pos < contextLength; ++pos) {
                const float* k = &sequence.keys[pos * kvRow + kvHead * HEAD_SIZE];
                double dot = 0.0;
                for (size_t d = 0; d < HEAD_SIZE; ++d) {
                    dot += static_cast<double>(q[d]) * k[d];
                }
                logits[pos] = dot * SCALE;
            }
            const double maxLogit = *std::max_element(logits.begin(), logits.end());
            double sum = 0.0;
            for (auto& logit : logits) {
                logit = std::exp(logit - maxLogit);
                sum += logit;
            }
            double* out = &output[(firstToken + t) * qRow + h * HEAD_SIZE];
            for (size_t pos = 0; pos < contextLength; ++pos) {
                const float* v = &sequence.values[pos * kvRow + kvHead * HEAD_SIZE];
                for (size_t d = 0; d < HEAD_SIZE; ++d) {
                    out[d] += logits[pos] / sum * v[d];
                }
            }
        }
    }
}

}  // namespace

using InferPagedAttentionParams = std::tuple<std::string,  // Device name
                                             ov::AnyMap,   // Config
                                             std::string   // Cache source
                                             >;

// A PagedAttention model through compile_model with the compilation mode left to the plugin, and two calls on one
// request. The kernel writes the new K / V rows into the caller's caches in place, so after each call every token
// stored so far must sit in its block, the blocks no sequence owns must stay zero, and the output must match a
// reference that reads the whole history, i.e. call 2 reads the rows call 1 wrote.
class InferPagedAttentionTests : public testing::WithParamInterface<InferPagedAttentionParams>,
                                 public OVInferRequestTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<InferPagedAttentionParams>& obj) {
        auto [targetDevice, configuration, cacheSource] = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');
        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        for (auto& configItem : configuration) {
            result << "configItem=" << configItem.first << "_";
            configItem.second.print(result);
            result << "_";
        }
        result << "caches=" << cacheSource;
        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        std::tie(target_device, configuration, cacheSource) = GetParam();
        const auto deviceNames = core.get_property("NPU", ov::available_devices.name()).as<std::vector<std::string>>();
        isTargetDevice = std::any_of(deviceNames.begin(), deviceNames.end(), [&](const std::string& name) {
            return target_device.find(name) != std::string::npos;
        });
        APIBaseTest::SetUp();
    }

protected:
    ov::Core core;
    ov::AnyMap configuration;
    std::string cacheSource;
    bool isTargetDevice = false;
};

TEST_P(InferPagedAttentionTests, CachesHoldEveryTokenAfterTwoCalls) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!isTargetDevice) {
        GTEST_SKIP() << "Skip test for current device";
    }

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(makePagedAttentionModel(), target_device, configuration));

    const ov::Shape keyCacheShape{NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE};
    const ov::Shape valueCacheShape{NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE};
    EXPECT_EQ(compiledModel.input(KEY_CACHE).get_element_type(), ov::element::f16);
    EXPECT_EQ(compiledModel.input(VALUE_CACHE).get_element_type(), ov::element::f16);
    EXPECT_EQ(compiledModel.input(KEY_CACHE).get_partial_shape(),
              ov::PartialShape({-1, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE}));
    EXPECT_EQ(compiledModel.input(VALUE_CACHE).get_partial_shape(),
              ov::PartialShape({-1, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE}));

    ov::InferRequest request;
    OV_ASSERT_NO_THROW(request = compiledModel.create_infer_request());

    ov::Tensor keyCache;
    ov::Tensor valueCache;
    if (cacheSource == "HostTensor") {
        auto context = compiledModel.get_context();
        OV_ASSERT_NO_THROW(keyCache = context.create_host_tensor(ov::element::f16, keyCacheShape));
        OV_ASSERT_NO_THROW(valueCache = context.create_host_tensor(ov::element::f16, valueCacheShape));
        OV_ASSERT_NO_THROW(request.set_tensor(KEY_CACHE, keyCache));
        OV_ASSERT_NO_THROW(request.set_tensor(VALUE_CACHE, valueCache));
    } else {
        keyCache = request.get_tensor(KEY_CACHE);
        valueCache = request.get_tensor(VALUE_CACHE);
        OV_ASSERT_NO_THROW(keyCache.set_shape(keyCacheShape));
        OV_ASSERT_NO_THROW(valueCache.set_shape(valueCacheShape));
    }
    std::fill_n(keyCache.data<ov::float16>(), keyCache.get_size(), ov::float16(0.0f));
    std::fill_n(valueCache.data<ov::float16>(), valueCache.get_size(), ov::float16(0.0f));

    // Prefill of 80 and 7 tokens, then decode of 1 next to a 60-token prefill continuation: both sequences cross a
    // block boundary, one inside a call and one between the calls.
    std::vector<Sequence> sequences{{{5, 2}, {}, {}, 0}, {{0, 7}, {}, {}, 0}};
    const std::vector<Step> steps{{80, 7}, {1, 60}};

    std::mt19937 generator(7);
    constexpr size_t qRow = NUM_Q_HEADS * HEAD_SIZE;
    constexpr size_t kvRow = NUM_KV_HEADS * HEAD_SIZE;
    for (size_t call = 0; call < steps.size(); ++call) {
        const auto& step = steps[call];
        size_t numTokens = 0;
        for (const auto count : step) {
            numTokens += count;
        }
        const auto query = randomF16Values(generator, numTokens * qRow);
        const auto key = randomF16Values(generator, numTokens * kvRow);
        const auto value = randomF16Values(generator, numTokens * kvRow);

        std::vector<int32_t> pastLens;
        std::vector<int32_t> subsequenceBegins{0};
        std::vector<int32_t> blockIndices;
        std::vector<int32_t> blockIndicesBegins{0};
        int32_t maxContextLen = 0;
        std::vector<double> expected(numTokens * qRow, 0.0);
        size_t firstToken = 0;
        for (size_t s = 0; s < sequences.size(); ++s) {
            auto& sequence = sequences[s];
            const size_t past = sequence.length;
            const size_t contextLength = past + step[s];
            const size_t usedBlocks = (contextLength + BLOCK_SIZE - 1) / BLOCK_SIZE;
            ASSERT_LE(usedBlocks, sequence.blocks.size());

            pastLens.push_back(static_cast<int32_t>(past));
            subsequenceBegins.push_back(static_cast<int32_t>(firstToken + step[s]));
            blockIndices.insert(blockIndices.end(), sequence.blocks.begin(), sequence.blocks.begin() + usedBlocks);
            blockIndicesBegins.push_back(static_cast<int32_t>(blockIndices.size()));
            maxContextLen = std::max(maxContextLen, static_cast<int32_t>(contextLength));

            sequence.keys.insert(sequence.keys.end(),
                                 key.begin() + firstToken * kvRow,
                                 key.begin() + (firstToken + step[s]) * kvRow);
            sequence.values.insert(sequence.values.end(),
                                   value.begin() + firstToken * kvRow,
                                   value.begin() + (firstToken + step[s]) * kvRow);
            sequence.length = contextLength;
            referenceAttention(sequence, query, firstToken, past, step[s], expected);
            firstToken += step[s];
        }

        const size_t numSequences = sequences.size();
        OV_ASSERT_NO_THROW(request.set_tensor("query", makeF16Tensor(query, {numTokens, qRow})));
        OV_ASSERT_NO_THROW(request.set_tensor("key", makeF16Tensor(key, {numTokens, kvRow})));
        OV_ASSERT_NO_THROW(request.set_tensor("value", makeF16Tensor(value, {numTokens, kvRow})));
        OV_ASSERT_NO_THROW(request.set_tensor("past_lens", makeI32Tensor(pastLens, {numSequences})));
        OV_ASSERT_NO_THROW(
            request.set_tensor("subsequence_begins", makeI32Tensor(subsequenceBegins, {numSequences + 1})));
        OV_ASSERT_NO_THROW(request.set_tensor("block_indices", makeI32Tensor(blockIndices, {blockIndices.size()})));
        OV_ASSERT_NO_THROW(
            request.set_tensor("block_indices_begins", makeI32Tensor(blockIndicesBegins, {numSequences + 1})));
        OV_ASSERT_NO_THROW(request.set_tensor("max_context_len", makeI32Tensor({maxContextLen}, {})));
        OV_ASSERT_NO_THROW(request.infer());

        const auto output = request.get_output_tensor(0);
        ASSERT_EQ(output.get_shape(), ov::Shape({numTokens, qRow}));
        ASSERT_EQ(output.get_element_type(), ov::element::f16);
        const auto* actual = output.data<const ov::float16>();
        double maxError = 0.0;
        size_t worst = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            if (error > maxError) {
                maxError = error;
                worst = i;
            }
        }
        EXPECT_LE(maxError, OUTPUT_TOLERANCE) << "call " << call << ": output element " << worst << " is "
                                              << static_cast<float>(actual[worst]) << ", expected " << expected[worst];

        const auto* keys = keyCache.data<const ov::float16>();
        const auto* values = valueCache.data<const ov::float16>();
        std::vector<bool> keyWritten(keyCache.get_size(), false);
        std::vector<bool> valueWritten(valueCache.get_size(), false);
        size_t cacheMismatches = 0;
        std::ostringstream firstMismatch;
        for (size_t s = 0; s < sequences.size(); ++s) {
            const auto& sequence = sequences[s];
            for (size_t pos = 0; pos < sequence.length; ++pos) {
                const size_t block = static_cast<size_t>(sequence.blocks[pos / BLOCK_SIZE]);
                const size_t slot = pos % BLOCK_SIZE;
                for (size_t h = 0; h < NUM_KV_HEADS; ++h) {
                    for (size_t d = 0; d < HEAD_SIZE; ++d) {
                        const size_t keyIndex = ((block * NUM_KV_HEADS + h) * BLOCK_SIZE + slot) * HEAD_SIZE + d;
                        const size_t valueIndex = ((block * NUM_KV_HEADS + h) * HEAD_SIZE + d) * BLOCK_SIZE + slot;
                        const float expectedKey = sequence.keys[pos * kvRow + h * HEAD_SIZE + d];
                        const float expectedValue = sequence.values[pos * kvRow + h * HEAD_SIZE + d];
                        keyWritten[keyIndex] = true;
                        valueWritten[valueIndex] = true;
                        if (static_cast<float>(keys[keyIndex]) != expectedKey ||
                            static_cast<float>(values[valueIndex]) != expectedValue) {
                            if (cacheMismatches++ == 0) {
                                firstMismatch << "sequence " << s << " token " << pos << " head " << h << " dim " << d
                                              << ": K " << static_cast<float>(keys[keyIndex]) << " (expected "
                                              << expectedKey << "), V " << static_cast<float>(values[valueIndex])
                                              << " (expected " << expectedValue << ")";
                            }
                        }
                    }
                }
            }
        }
        EXPECT_EQ(cacheMismatches, 0u) << "call " << call << ": first wrong cache entry: " << firstMismatch.str();

        size_t strayWrites = 0;
        for (size_t i = 0; i < keyWritten.size(); ++i) {
            strayWrites += !keyWritten[i] && static_cast<float>(keys[i]) != 0.0f;
            strayWrites += !valueWritten[i] && static_cast<float>(values[i]) != 0.0f;
        }
        EXPECT_EQ(strayWrites, 0u) << "call " << call << ": cache entries no token owns were written";
    }
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

namespace {

using ov::test::behavior::InferPagedAttentionTests;

const std::vector<std::string> pagedAttentionDevices = {"NPU.4000", "NPU.5010", "NPU.6010"};

// No compilation mode: the plugin selects HostCompile_Interpreter for a PagedAttention model.
const std::vector<ov::AnyMap> pagedAttentionConfigs = {{{"NPU_COMPILER_TYPE", "PLUGIN"}}};

// HostTensor: caches from the compiled model's context, set before the first call. RequestTensor: the request's own
// cache tensors, resized in place.
const std::vector<std::string> cacheSources = {"HostTensor", "RequestTensor"};

// GenAI sizes its block tables from the block size the runtime model publishes.
TEST_P(InferPagedAttentionTests, RuntimeModelPublishesBlockSize) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!isTargetDevice) {
        GTEST_SKIP() << "Skip test for current device";
    }

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(makePagedAttentionModel(), target_device, configuration));

    const auto runtimeModel = compiledModel.get_runtime_model();
    ASSERT_TRUE(runtimeModel->has_rt_info(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE));
    EXPECT_EQ(runtimeModel->get_rt_info<size_t>(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE), BLOCK_SIZE);
}

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         InferPagedAttentionTests,
                         ::testing::Combine(::testing::ValuesIn(pagedAttentionDevices),
                                            ::testing::ValuesIn(pagedAttentionConfigs),
                                            ::testing::ValuesIn(cacheSources)),
                         ov::test::utils::appendPlatformTypeTestName<InferPagedAttentionTests>);

}  // namespace

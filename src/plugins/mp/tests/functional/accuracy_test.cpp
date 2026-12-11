// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Accuracy of the whole TP pipeline.
//
// Each case compiles one synthetic transformer block twice -- once on a single
// rank device, once on TP with the model split across several of them -- feeds both
// the same input and compares the outputs. Tensor parallelism is a pure
// refactoring of the computation, so the two must agree up to the reordering of
// the AllReduce summation.
//
// What varies between cases is the sharding: MLP shape, bias, weight layout,
// quantization group alignment, head split. Attention is here to make the
// block realistic, not as the subject -- these blocks use SDPA, and the
// PagedAttention formulation has its own suite in paged_attention_test.cpp.
//
// Needs two or more rank devices (rank_devices.hpp); the suite skips otherwise.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/runtime/core.hpp"
#include "rank_devices.hpp"
#include "tp_test_models.hpp"

namespace ov::mp::tp::tests {
namespace {

constexpr size_t sequence_length = 16;

using Param = std::tuple<uint32_t, ov::element::Type>;

const std::vector<uint32_t> world_sizes = {2, 3, 4};
const std::vector<ov::element::Type> precisions = {ov::element::f32, ov::element::f16};

class TPAccuracyTest : public ::testing::TestWithParam<Param> {
protected:
    static uint32_t world_size() {
        return std::get<0>(GetParam());
    }

    static ov::element::Type inference_precision() {
        return std::get<1>(GetParam());
    }

    void SetUp() override {
        if (const auto missing = missing_rank_devices(world_size()); !missing.empty())
            GTEST_SKIP() << missing;
    }

    static double tolerance() {
        return inference_precision() == ov::element::f16 ? 1e-2 : 1e-5;
    }

    /// The single-device reference and the TP model over the parameter's world size.
    std::pair<ov::InferRequest, ov::InferRequest> compile_both(const std::shared_ptr<ov::Model>& model) {
        return {core.compile_model(model, rank_device(0), precision_config()).create_infer_request(),
                core.compile_model(model, mp_device(world_size()), tp_config()).create_infer_request()};
    }

    /// Compiles `model` on a single rank device and on TP over the parameter's
    /// world size, runs both on `input` and returns the two outputs.
    ///
    /// The outputs are copied to host memory: an output tensor is owned by the
    /// infer request that produced it and does not outlive the pipelines torn
    /// down when this returns.
    std::pair<ov::Tensor, ov::Tensor> run_both(const std::shared_ptr<ov::Model>& model, const ov::Tensor& input) {
        auto [reference, parallel] = compile_both(model);

        reference.set_input_tensor(input);
        parallel.set_input_tensor(input);
        reference.infer();
        parallel.infer();

        return {to_host(reference.get_output_tensor(0)), to_host(parallel.get_output_tensor(0))};
    }

    /// Compares two outputs at the tolerance the current precision warrants.
    static void expect_close(const ov::Tensor& reference, const ov::Tensor& parallel) {
        ov::test::utils::compare(reference, parallel, tolerance(), tolerance());
    }

    static ov::Tensor to_host(const ov::Tensor& tensor) {
        ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
        tensor.copy_to(host);
        return host;
    }

    /// Drops the trailing `tokens` positions from every KV cache state, the
    /// same read-slice-write GenAI performs between chat turns. KV cache
    /// states are [batch, kv_heads, seq, head_dim].
    static void trim_kv_cache(ov::InferRequest& request, size_t tokens) {
        constexpr size_t seq_axis = 2;
        for (auto&& state : request.query_state()) {
            auto cached = state.get_state();
            auto shape = cached.get_shape();
            ASSERT_GE(shape[seq_axis], tokens) << state.get_name();
            shape[seq_axis] -= tokens;

            ov::Tensor trimmed(cached.get_element_type(), shape);
            ov::Tensor(cached, ov::Coordinate(shape.size(), 0), ov::Coordinate(shape)).copy_to(trimmed);
            state.set_state(trimmed);
        }
    }

    static ov::AnyMap precision_config() {
        return {ov::hint::inference_precision(inference_precision())};
    }

    static ov::AnyMap tp_config() {
        auto config = precision_config();
        config.insert(tensor_parallel());
        return config;
    }

    static ov::Tensor make_typed_input(ov::element::Type et, const ov::Shape& shape, int32_t seed = 7) {
        ov::test::utils::InputGenerateData data(-1, 2, 32, seed);
        return ov::test::utils::create_and_fill_tensor(et, shape, data);
    }

    bool device_supports_systolic_moe() {
        if (rank_device_type() != "GPU")
            return false;
        try {
            const auto caps = core.get_property(rank_device(0), ov::device::capabilities);
            return std::find(caps.begin(), caps.end(), "HW_MATMUL") != caps.end();
        } catch (const std::exception&) {
            return false;
        }
    }

    static void expect_fused_moe_in_runtime_model(const ov::CompiledModel& compiled,
                                                  size_t expected_moe_layers,
                                                  bool expect_shared_expert_fused) {
        auto runtime = compiled.get_runtime_model();
        ASSERT_NE(runtime, nullptr);

        size_t fused_moe_count = 0;
        size_t fused_moe_with_shared_count = 0;
        size_t fused_router_count = 0;
        std::vector<std::string> unfused_shared_layers;

        for (const auto& op : runtime->get_ops()) {
            const auto& rt = op->get_rt_info();
            const auto lt_it = rt.find("layerType");
            if (lt_it == rt.end())
                continue;
            const auto layer_type = lt_it->second.as<std::string>();
            const auto orig_it = rt.find("originalLayersNames");
            const std::string orig_names = orig_it != rt.end() ? orig_it->second.as<std::string>() : "";

            if (layer_type == "moe_3gemm_fused_compressed") {
                ++fused_moe_count;
                if (orig_names.find("moe_combine_add") != std::string::npos) {
                    ++fused_moe_with_shared_count;
                }
            } else if (layer_type == "moe_router_fused") {
                ++fused_router_count;
            } else if (expect_shared_expert_fused &&
                       (layer_type == "FullyConnected" || layer_type == "FullyConnectedCompressed")) {
                if (orig_names.find("shared_gate") != std::string::npos ||
                    orig_names.find("shared_up") != std::string::npos ||
                    orig_names.find("shared_down") != std::string::npos ||
                    orig_names.find("shared_expert_gate") != std::string::npos) {
                    unfused_shared_layers.push_back(layer_type + "(" + orig_names + ")");
                }
            }
        }

        EXPECT_EQ(fused_moe_count, expected_moe_layers);
        EXPECT_EQ(fused_router_count, expected_moe_layers);
        if (expect_shared_expert_fused) {
            EXPECT_EQ(fused_moe_with_shared_count, expected_moe_layers);
            EXPECT_TRUE(unfused_shared_layers.empty())
                << "Expected shared expert fused into moe_3gemm_fused_compressed, but found unfused FC: "
                << unfused_shared_layers.front();
        }
    }

    ov::Core core;
};

TEST_P(TPAccuracyTest, MatchesSingleDeviceOnGatedMlpBlock) {
    BlockConfig config;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceOnSingleBranchMlpBlock) {
    BlockConfig config;
    config.gated_mlp = false;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceOnBiasedProjections) {
    BlockConfig config;
    config.with_bias = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// A row-parallel projection sums partial products across ranks, so its bias
// must be added exactly once. Adding it on every rank would scale the bias by
// the world size, which only shows up once the collective has run.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnUntransposedWeights) {
    BlockConfig config;
    config.transpose_b = false;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// Two generation steps over a stateful KV cache: the second one reads back what
// the first wrote, so a cache that was sharded inconsistently with the query
// heads shows up as a mismatch only on the second call.
TEST_P(TPAccuracyTest, MatchesSingleDeviceAcrossStatefulSteps) {
    BlockConfig config;
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    for (size_t step = 0; step < 2; ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        // Prefill, then a single-token generation step reusing the cache.
        auto input = make_block_input(config, step == 0 ? sequence_length : 1, static_cast<int32_t>(step) + 1);

        reference.set_input_tensor(input);
        parallel.set_input_tensor(input);
        reference.infer();
        parallel.infer();

        expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
    }
}

// GenAI drops the tail of the KV cache between chat turns by reading each
// state, slicing off the trailing tokens and writing it back. On TP every
// rank holds a slice of the kv heads, so the read has to gather and the write
// has to scatter; getting that wrong overwrites the other ranks' heads with
// rank 0's and the next step silently produces a different answer.
TEST_P(TPAccuracyTest, MatchesSingleDeviceAfterKvCacheTrim) {
    constexpr size_t trimmed_tokens = 4;

    BlockConfig config;
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    auto prefill = make_block_input(config, sequence_length, 1);
    reference.set_input_tensor(prefill);
    parallel.set_input_tensor(prefill);
    reference.infer();
    parallel.infer();

    trim_kv_cache(reference, trimmed_tokens);
    trim_kv_cache(parallel, trimmed_tokens);

    auto next = make_block_input(config, 1, 2);
    reference.set_input_tensor(next);
    parallel.set_input_tensor(next);
    reference.infer();
    parallel.infer();

    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
}

// Restoring a sequence-trimmed KV cache directly from a non-contiguous ROI view
// (retaining the original head stride) must scatter each head's retained tokens
// rather than reading discarded tokens as subsequent heads.
TEST_P(TPAccuracyTest, MatchesSingleDeviceAfterNonContiguousRoiKvCacheTrim) {
    constexpr size_t trimmed_tokens = 4;
    constexpr size_t seq_axis = 2;

    BlockConfig config;
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    auto prefill = make_block_input(config, sequence_length, 1);
    reference.set_input_tensor(prefill);
    parallel.set_input_tensor(prefill);
    reference.infer();
    parallel.infer();

    auto trim_with_roi = [&](ov::InferRequest& request) {
        for (auto&& state : request.query_state()) {
            auto cached = state.get_state();
            auto shape = cached.get_shape();
            ASSERT_GE(shape[seq_axis], trimmed_tokens) << state.get_name();
            shape[seq_axis] -= trimmed_tokens;

            ov::Tensor roi(cached, ov::Coordinate(shape.size(), 0), ov::Coordinate(shape));
            ASSERT_FALSE(roi.is_continuous()) << state.get_name();
            state.set_state(roi);
        }
    };
    trim_kv_cache(reference, trimmed_tokens);
    trim_with_roi(parallel);

    auto next = make_block_input(config, 1, 2);
    reference.set_input_tensor(next);
    parallel.set_input_tensor(next);
    reference.infer();
    parallel.infer();

    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
}

// Small non-contiguous host ROI inputs (<= 4096 B default stage limit) go through
// MP's input staging path and must be copied with stride awareness rather than a flat memcpy.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnNonContiguousRoiHostInput) {
    BlockConfig config;
    config.hidden = 256;
    config.num_heads = 24;
    config.num_kv_heads = 12;
    config.head_dim = 8;
    config.intermediate = 384;  // 12 groups of 32; divides 2, 3, and 4
    auto model = make_transformer_block(config);

    constexpr size_t small_seq = 2;  // 2 * 256 * sizeof(f32) = 2048 B <= 4096 B default stage limit
    auto parent = make_typed_input(ov::element::f32, ov::Shape{1, small_seq, config.hidden * 2}, 42);
    ov::Tensor roi(parent,
                   ov::Coordinate{0, 0, config.hidden / 2},
                   ov::Coordinate{1, small_seq, config.hidden / 2 + config.hidden});
    ASSERT_FALSE(roi.is_continuous());
    ASSERT_LE(roi.get_byte_size(), 4096u);

    ov::Tensor packed(roi.get_element_type(), roi.get_shape());
    roi.copy_to(packed);

    auto [reference, parallel] = compile_both(model);
    reference.set_input_tensor(packed);
    parallel.set_input_tensor(roi);
    reference.infer();
    parallel.infer();

    expect_close(to_host(reference.get_output_tensor(0)), to_host(parallel.get_output_tensor(0)));
}

// Three groups of 64 per rank in the MLP: the packed u4 zero points of the down projection are cut
// inside a byte on every world size.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnZeroPointsCutInsideAByte) {
    BlockConfig config;
    config.group_size = 64;
    config.intermediate = 3 * 64 * world_size();
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// Fewer KV heads than ranks: every rank keeps the one KV head and its share of the query heads,
// and the KV-cache state read and written whole takes one copy of each head.
BlockConfig one_kv_head() {
    BlockConfig config;
    config.num_kv_heads = 1;
    config.num_heads = 12;  // divides by every world size under test
    return config;
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceWithOneKvHead) {
    auto config = one_kv_head();
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// Two KV heads on four ranks: ranks 0-1 keep head 0, ranks 2-3 head 1.
TEST_P(TPAccuracyTest, MatchesSingleDeviceWithTwoKvHeadsOnMoreRanks) {
    if (world_size() % 2 != 0)
        GTEST_SKIP() << "2 KV heads do not divide " << world_size() << " ranks";
    auto config = one_kv_head();
    config.num_kv_heads = 2;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceWithOneKvHeadAfterKvCacheTrim) {
    auto config = one_kv_head();
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    auto prefill = make_block_input(config, sequence_length, 1);
    reference.set_input_tensor(prefill);
    parallel.set_input_tensor(prefill);
    reference.infer();
    parallel.infer();
    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));

    trim_kv_cache(reference, 4);
    trim_kv_cache(parallel, 4);
    for (auto&& state : parallel.query_state())
        EXPECT_EQ(state.get_state().get_shape()[1], 1u) << state.get_name();

    auto next = make_block_input(config, 1, 2);
    reference.set_input_tensor(next);
    parallel.set_input_tensor(next);
    reference.infer();
    parallel.infer();
    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
}

// Fused qkv_proj / gate_up_proj (Phi-3): one weight per fused projection, cut per part, and the
// split after it taking the rank's parts. A contiguous cut gives rank 0 only gate features.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnFusedProjections) {
    BlockConfig config;
    config.qkv = Fused::SLICES;
    config.gate_up = Fused::SPLIT;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceOnFusedProjectionsWithVariadicSplitsAndBias) {
    BlockConfig config;
    config.qkv = Fused::VARIADIC_SPLIT;
    config.gate_up = Fused::VARIADIC_SPLIT;
    config.with_bias = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

TEST_P(TPAccuracyTest, MatchesSingleDeviceOnAFusedQkvWithOneKvHeadAfterKvCacheTrim) {
    BlockConfig config;
    config.qkv = Fused::SLICES;
    config.gate_up = Fused::SPLIT;
    config.num_heads = 24;
    config.num_kv_heads = 1;
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    auto prefill = make_block_input(config, sequence_length, 1);
    reference.set_input_tensor(prefill);
    parallel.set_input_tensor(prefill);
    reference.infer();
    parallel.infer();
    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));

    trim_kv_cache(reference, 4);
    trim_kv_cache(parallel, 4);
    auto next = make_block_input(config, 1, 2);
    reference.set_input_tensor(next);
    parallel.set_input_tensor(next);
    reference.infer();
    parallel.infer();
    expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
}

// The vocabulary projection is split by output feature and the bands are
// copied back into rank 0 -- the only rank whose outputs anyone reads. A band
// written at the wrong offset, or a rank whose slice never arrives, shows up
// here as logits that stop matching partway along the vocabulary.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnAVocabularyProjection) {
    BlockConfig config;
    auto model = make_block_with_lm_head(config, 768);  // divides by every world size under test

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// A vocabulary no world size divides has to stay whole on every rank, with no
// gather inserted; the logits must come out right all the same.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnAnIndivisibleVocabulary) {
    BlockConfig config;
    auto model = make_block_with_lm_head(config, 769);  // prime

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// Gated Output Attention (Qwen3.5): q_proj packs (Q, gate) per head, splits via dynamic
// VariadicSplit, applies q_norm/k_norm, and multiplies attention output by Sigmoid(gate).
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnGatedOutputAttention) {
    BlockConfig config;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = run_both(model, make_block_input(config, sequence_length));
    expect_close(reference, parallel);
}

// Qwen3.5 Gated Output Attention geometry (Q=32, KV=2): at world_size=4, kv_replicas=2 so
// ranks 0-1 share KV head 0 and ranks 2-3 share KV head 1 while Q and output gates split 8/rank.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnQwen35GatedOutputAttentionWithKvReplicas) {
    if (32 % world_size() != 0)
        GTEST_SKIP() << "32 query heads do not divide " << world_size() << " ranks";

    BlockConfig config;
    config.num_heads = 32;
    config.num_kv_heads = 2;
    config.head_dim = 32;
    config.intermediate = 256;
    config.group_size = 32;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;
    config.stateful = true;
    auto model = make_transformer_block(config);

    auto [reference, parallel] = compile_both(model);

    for (size_t step = 0; step < 2; ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        auto input = make_block_input(config, step == 0 ? sequence_length : 1, static_cast<int32_t>(step) + 1);
        reference.set_input_tensor(input);
        parallel.set_input_tensor(input);
        reference.infer();
        parallel.infer();
        expect_close(reference.get_output_tensor(0), parallel.get_output_tensor(0));
    }
}

// Tiled 3-GEMM MoE (Expert-Intermediate TP) without shared expert in uncompressed f32/f16.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnTiled3GemmMoEWithoutSharedExpert) {
    MoEConfig config;
    config.hidden = 256;
    config.num_heads = 24;
    config.num_kv_heads = 12;  // GQA 2:1; divides 2, 3, and 4
    config.head_dim = 8;
    config.num_experts = 8;
    config.top_k = 2;
    config.moe_intermediate = 96;  // divides 2, 3, and 4
    config.group_size = -1;
    config.weights_precision = inference_precision();
    config.activation_precision = inference_precision();
    config.shared_expert = false;
    auto model = make_tiled_3gemm_moe_block(config);

    auto input = make_typed_input(config.activation_precision, ov::Shape{1, sequence_length, config.hidden});
    auto [reference, parallel] = run_both(model, input);
    expect_close(reference, parallel);
}

// Tiled 3-GEMM MoE with co-sharded gated shared expert and Combined MoE AllReduce (ADR 0001).
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnTiled3GemmMoEWithGatedSharedExpert) {
    MoEConfig config;
    config.hidden = 256;
    config.num_heads = 24;
    config.num_kv_heads = 12;  // GQA 2:1; divides 2, 3, and 4
    config.head_dim = 8;
    config.num_experts = 8;
    config.top_k = 2;
    config.moe_intermediate = 96;  // divides 2, 3, and 4
    config.group_size = -1;
    config.weights_precision = inference_precision();
    config.activation_precision = inference_precision();
    config.shared_expert = true;
    config.shared_expert_gated = true;
    auto model = make_tiled_3gemm_moe_block(config);

    auto input = make_typed_input(config.activation_precision, ov::Shape{1, sequence_length, config.hidden});
    auto [reference, parallel] = run_both(model, input);
    expect_close(reference, parallel);
}

// Compressed u4 (group_size=128) tiled 3-GEMM MoE (with and without gated shared expert) at
// world_size in {2, 4} (local_inter=512 and 256 -> >=2 quantization groups per rank).
// On systolic GPUs (e.g. Arc Pro B70) in f16 mode, explicitly asserts that
// moe_3gemm_fused_compressed (and shared expert fusion when enabled) executes on hardware
// for both prefill (seq=16) and decode (seq=1).
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnCompressedU4Tiled3GemmMoEAndFusesKernel) {
    if (world_size() != 2 && world_size() != 4)
        GTEST_SKIP() << "u4 group_size=128 with inter=1024 requires world_size in {2, 4}";

    const bool check_fusion = (inference_precision() == ov::element::f16) && device_supports_systolic_moe();

    for (const bool with_shared : {false, true}) {
        SCOPED_TRACE(with_shared ? "with_gated_shared_expert" : "routed_only");
        MoEConfig config;
        config.hidden = 256;
        config.num_heads = 16;
        config.num_kv_heads = 4;
        config.head_dim = 16;
        config.num_experts = 8;
        config.top_k = 2;
        config.moe_intermediate = 1024;  // local_inter = 512 (N=2) or 256 (N=4) -> >=2 groups/rank
        config.group_size = 128;
        config.weights_precision = ov::element::u4;
        config.activation_precision = inference_precision();
        config.shared_expert = with_shared;
        config.shared_expert_gated = with_shared;
        auto model = make_tiled_3gemm_moe_block(config);

        auto reference_compiled = core.compile_model(model, rank_device(0), precision_config());
        auto parallel_compiled = core.compile_model(model, mp_device(world_size()), tp_config());

        if (check_fusion) {
            expect_fused_moe_in_runtime_model(reference_compiled, /*expected_moe_layers=*/1, with_shared);
            expect_fused_moe_in_runtime_model(parallel_compiled, /*expected_moe_layers=*/1, with_shared);
        }

        auto reference = reference_compiled.create_infer_request();
        auto parallel = parallel_compiled.create_infer_request();

        // Exercise both prefill (16 tokens -> oneDNN grouped GEMM path) and decode (1 token -> OCL GEMV path).
        for (const size_t tokens : {sequence_length, size_t{1}}) {
            SCOPED_TRACE("tokens=" + std::to_string(tokens));
            auto input = make_typed_input(config.activation_precision, ov::Shape{1, tokens, config.hidden},
                                          static_cast<int32_t>(tokens) + (with_shared ? 20 : 10));
            reference.set_input_tensor(input);
            parallel.set_input_tensor(input);
            reference.infer();
            parallel.infer();

            // u4 group-quantized 1024-wide SwiGLU MoE without pre-norm reaches ~50 magnitude in f16,
            // where splitting the 1024-dim reduction across ranks yields ~0.5% relative f16 rounding diff.
            const double abs_tol = inference_precision() == ov::element::f16 ? 0.25 : 1e-4;
            const double rel_tol = inference_precision() == ov::element::f16 ? 3e-2 : 1e-4;
            ov::test::utils::compare(to_host(reference.get_output_tensor(0)),
                                     to_host(parallel.get_output_tensor(0)),
                                     abs_tol,
                                     rel_tol);
        }
    }
}

// 4-layer Qwen3.5-topology hybrid block: 3 replicated linear-attention layers + 1 Gated Output
// Attention layer (Q=32, KV=2) + 4 compressed u4 tiled 3-GEMM MoE + gated shared expert layers + lm_head.
TEST_P(TPAccuracyTest, MatchesSingleDeviceOnQwen35FourLayerHybridMoE) {
    if (world_size() != 2 && world_size() != 4)
        GTEST_SKIP() << "Qwen3.5 4-layer hybrid topology requires world_size in {2, 4}";

    Qwen35HybridConfig cfg;
    cfg.num_linear_layers = 3;
    cfg.hidden = 256;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.la_heads = 4;
    cfg.la_k_dim = 8;
    cfg.la_v_dim = 16;
    cfg.num_experts = 8;
    cfg.top_k = 2;
    cfg.moe_intermediate = 1024;
    cfg.group_size = 128;
    cfg.vocab_size = 256;
    cfg.weights_precision = ov::element::u4;
    cfg.activation_precision = inference_precision();
    cfg.paged = false;
    cfg.gather_before_lm_head = false;

    auto model = make_qwen35_hybrid_block(cfg);
    auto reference_compiled = core.compile_model(model, rank_device(0), precision_config());
    auto parallel_compiled = core.compile_model(model, mp_device(world_size()), tp_config());

    if (inference_precision() == ov::element::f16 && device_supports_systolic_moe()) {
        expect_fused_moe_in_runtime_model(reference_compiled, /*expected_moe_layers=*/4, /*expect_shared_expert_fused=*/true);
        expect_fused_moe_in_runtime_model(parallel_compiled, /*expected_moe_layers=*/4, /*expect_shared_expert_fused=*/true);
    }

    auto reference = reference_compiled.create_infer_request();
    auto parallel = parallel_compiled.create_infer_request();

    for (size_t step = 0; step < 2; ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        // Step 1 uses 2 tokens so stateful GroupConvolution stays out of single-GPU
        // b_fs_yx_fsv16 1xCx1->1x1xC runtime-skip-permute; 1-token decode is covered in TPHybridCacheTest.
        const size_t tokens = step == 0 ? 8 : 2;
        auto input = make_typed_input(cfg.activation_precision, ov::Shape{1, tokens, cfg.hidden},
                                      static_cast<int32_t>(step) + 31);
        reference.set_input_tensor(input);
        parallel.set_input_tensor(input);
        reference.infer();
        parallel.infer();

        const double abs_tol = inference_precision() == ov::element::f16 ? 1e-1 : 5e-4;
        const double rel_tol = inference_precision() == ov::element::f16 ? 5e-2 : 5e-4;
        ov::test::utils::compare(to_host(reference.get_output_tensor(0)),
                                 to_host(parallel.get_output_tensor(0)),
                                 abs_tol,
                                 rel_tol);
    }
}

INSTANTIATE_TEST_SUITE_P(TP,
                         TPAccuracyTest,
                         ::testing::Combine(::testing::ValuesIn(world_sizes),
                                            ::testing::ValuesIn(precisions)),
                         [](const ::testing::TestParamInfo<Param>& info) {
                             return "world" + std::to_string(std::get<0>(info.param)) + "_" +
                                    std::get<1>(info.param).get_type_name();
                         });

}  // namespace
}  // namespace ov::mp::tp::tests

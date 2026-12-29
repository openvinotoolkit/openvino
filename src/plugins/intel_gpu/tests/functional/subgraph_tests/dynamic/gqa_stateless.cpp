// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"

namespace {

bool has_stateless_kv(const ov::CompiledModel& compiled_model) {
    const auto runtime_ops = compiled_model.get_runtime_model()->get_ops();
    return std::any_of(runtime_ops.begin(), runtime_ops.end(), [](const std::shared_ptr<ov::Node>& node) {
        const auto& rt_info = node->get_rt_info();
        const auto layer_type = rt_info.find(ov::exec_model_info::LAYER_TYPE);
        return layer_type != rt_info.end() && layer_type->second.as<std::string>() == "stateless_kv";
    });
}

// Reproducer for the PR #40285 review finding N1 (CVS-200600):
// With the fixed-capacity StatelessKV growth path enabled (query_seqlens + static past + runtime
// total_sequence_length > past rows), StatelessKV writes only the Q valid rows at [P, P+Q) and leaves
// the padded rows [P+Q, P+S) of its output buffer untouched. When the same InferRequest is reused for
// a second, shorter (branch-back) padded chunk whose attention window [0, P2+S2) overlaps a row that
// the first inference left NaN, the explicit attention chain (softcap => additive mask; NaN + (-FLT_MAX)
// == NaN) propagates that stale NaN into the second inference's attention output, even though *all*
// second-inference inputs are finite.
//
// The fallback variant (each present output wired to two Results, so it is no longer exclusively
// Result-connected and the common CPU-style decomposition with full S-row sanitization is used)
// returns the analytic value and acts as a positive control for the model/oracle itself.
class GQAStatelessCapacityReuseTests : public ::testing::Test {
public:
    // Builds: GQA(num_heads=2, kv_num_heads=1, head_size=64, causal, softcap=2.0),
    // static past capacity C=8, padded chunk S=4 with Q=1 valid rows, runtime total=12.
    static std::shared_ptr<ov::Model> make_gqa_model(bool duplicated_present_results) {
        const auto f32 = ov::element::f32;
        auto q = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 2, 4, 64});
        auto k = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 1, 4, 64});
        auto v = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 1, 4, 64});
        auto past_key = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 1, 8, 64});
        auto past_value = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 1, 8, 64});
        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
        auto query_seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});

        ov::OutputVector inputs(17);
        inputs[0] = q;
        inputs[1] = k;
        inputs[2] = v;
        inputs[3] = past_key;
        inputs[4] = past_value;
        inputs[5] = seqlens_k;
        inputs[6] = total_sequence_length;
        for (size_t i = 7; i <= 15; ++i) {
            inputs[i] = ov::op::v0::Constant::create(f32, ov::Shape{0}, {});
        }
        inputs[16] = query_seqlens;

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                           2,
                                                                           1,
                                                                           /*scale=*/0.0f,
                                                                           /*do_rotary=*/false,
                                                                           /*rotary_interleaved=*/false,
                                                                           /*kv_cache_bit_width=*/0,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           /*local_window_size=*/-1,
                                                                           /*sliding_window_cache=*/false,
                                                                           /*smooth_softmax=*/false,
                                                                           /*causal=*/true,
                                                                           /*softcap=*/2.0f,
                                                                           /*smooth_eps=*/1e-6f,
                                                                           ov::op::internal::GroupQueryAttentionQKOutput::NONE);

        ov::ResultVector results{std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                                 std::make_shared<ov::op::v0::Result>(gqa->output(1)),
                                 std::make_shared<ov::op::v0::Result>(gqa->output(2))};
        if (duplicated_present_results) {
            // Second Result on each present output: the pass-level exclusive-to-Result gate sees two
            // consumers and falls back to the common decomposition, which sanitizes all S rows.
            results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(1)));
            results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(2)));
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{q, k, v, past_key, past_value, seqlens_k, total_sequence_length, query_seqlens});
    }

    static void fill(ov::Tensor& t, float value) {
        std::fill_n(t.data<float>(), t.get_size(), value);
    }

    void run_branch_back_reuse(bool duplicated_present_results) {
#if defined(ANDROID)
        GTEST_SKIP();
#endif
        const std::string device = ov::test::utils::DEVICE_GPU;
        auto core = ov::test::utils::PluginCache::get().core();
        const auto model = make_gqa_model(duplicated_present_results);
        auto compiled_model = core->compile_model(model, device, {{ov::hint::inference_precision.name(), ov::element::f32}});
        if (!duplicated_present_results && !has_stateless_kv(compiled_model)) {
            GTEST_SKIP() << "not using statelesskv";
        }
        auto req = compiled_model.create_infer_request();  // ONE request instance reused for both calls

        auto q = ov::Tensor(ov::element::f32, {1, 2, 4, 64});
        auto k = ov::Tensor(ov::element::f32, {1, 1, 4, 64});
        auto v = ov::Tensor(ov::element::f32, {1, 1, 4, 64});
        auto past_key = ov::Tensor(ov::element::f32, {1, 1, 8, 64});
        auto past_value = ov::Tensor(ov::element::f32, {1, 1, 8, 64});
        auto seqlens_k = ov::Tensor(ov::element::i32, {1});
        auto total = ov::Tensor(ov::element::i32, {});
        auto query_seqlens = ov::Tensor(ov::element::i32, {1});

        fill(q, 0.5f);
        fill(past_key, 0.f);
        fill(past_value, 0.f);
        fill(k, std::numeric_limits<float>::quiet_NaN());  // step 1: the single valid new key row is NaN (caller data)
        fill(v, 2.0f);
        seqlens_k.data<int32_t>()[0] = 8;  // T1 = 9, P1 = 8 -> the NaN row lands at cache row 8
        total.data<int32_t>()[0] = 12;     // headroom total > capacity -> fixed-capacity growth path
        query_seqlens.data<int32_t>()[0] = 1;

        const std::vector<ov::Tensor> inputs{q, k, v, past_key, past_value, seqlens_k, total, query_seqlens};
        for (size_t i = 0; i < inputs.size(); ++i) {
            req.set_input_tensor(i, inputs[i]);
        }
        req.infer();

        // Step 2 (same request): branch back to P2 = 7 with entirely finite inputs. The attention window is
        // rows [0, P2+S) = [0, 11), so cache row 8 is read as a (masked) column for the padded queries.
        fill(k, 1.0f);
        fill(v, 2.0f);
        seqlens_k.data<int32_t>()[0] = 7;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].get_element_type() != ov::element::f32) {
                continue;
            }
            ASSERT_TRUE(std::all_of(inputs[i].data<float>(),
                                    inputs[i].data<float>() + inputs[i].get_size(),
                                    [](float x) {
                                        return std::isfinite(x);
                                    }))
                << "test precondition violated: input " << i << " of the second inference is not finite";
        }
        req.infer();

        // Analytic oracle for query row s=0 of the second chunk: P2 = 7 zero past rows (score 0 -> e^0 = 1)
        // plus the new row (q.k * 1/sqrt(64) = 4 -> softcap exp(2*tanh(4/2))); the V values are 0 past / 2 new.
        const float ex = std::exp(2.0f * std::tanh(4.0f / 2.0f));
        const float expected_attention = 2.0f * ex / (7.0f + ex);

        const ov::Tensor attention = req.get_output_tensor(0);  // [B, S, num_heads*head_size]
        const float* out = attention.data<float>();
        // Only the first Q=1 query rows have defined outputs (ORT leaves padded query rows unspecified).
        const size_t check_elements = 1 /*Q*/ * 2 /*num_heads*/ * 64 /*head_size*/;
        size_t nonfinite = 0;
        float max_err = 0.f;
        for (size_t i = 0; i < check_elements; ++i) {
            if (!std::isfinite(out[i])) {
                ++nonfinite;
            } else {
                max_err = std::max(max_err, std::abs(out[i] - expected_attention));
            }
        }

        // N1 at PR #40285 HEAD (GPU.0 and GPU.1): nonfinite == check_elements — the stale NaN row 8 of
        // the first inference poisons every softmax row (including the valid query row) via
        // `logits + mask`, and NaN survives the additive mask because NaN + (-FLT_MAX) == NaN. With the
        // growth path disabled, or with the common-decomposition fallback, the valid rows are finite and
        // match the oracle.
        EXPECT_EQ(nonfinite, 0u) << "second-inference attention contains " << nonfinite << " non-finite elements "
                                 << "although every input was finite (stale unwritten StatelessKV tail rows: "
                                 << "expected_attention=" << expected_attention << ")";
        EXPECT_LT(max_err, 1e-4f) << "attention max abs error " << max_err << " vs analytic expected value " << expected_attention;
    }
};

// Reproduces N1: FAILS at PR #40285 HEAD (attention all-NaN on the second, finite-input inference).
TEST_F(GQAStatelessCapacityReuseTests, smoke_gqa_query_seqlens_capacity_growth_second_inference_finite) {
    this->run_branch_back_reuse(/*duplicated_present_results=*/false);
}

// Positive control: identical scenario forced through the common-decomposition fallback (present outputs
// not exclusively Result-connected). PASSES at HEAD, proving the model, inputs and oracle are correct and
// isolating the defect to the StatelessKV fast path.
TEST_F(GQAStatelessCapacityReuseTests, smoke_gqa_query_seqlens_capacity_growth_second_inference_finite_fallback) {
    this->run_branch_back_reuse(/*duplicated_present_results=*/true);
}

struct GQAStatelessParams {
    int64_t local_window_size;
    bool sliding_window_cache;
    std::optional<int32_t> query_seqlens;
};

class GQAStatelessAttentionTests : public ::testing::TestWithParam<GQAStatelessParams> {
public:
    static constexpr size_t kHeads = 2;
    static constexpr size_t kKVHeads = 1;
    static constexpr size_t kHeadSize = 64;
    static constexpr size_t kSequenceLength = 4;
    static constexpr size_t kPastLength = 9;
    static constexpr size_t kCacheCapacity = 8;

    static std::string get_test_case_name(const ::testing::TestParamInfo<GQAStatelessParams>& info) {
        const auto& p = info.param;
        return std::string(p.local_window_size < 1 ? "NoSWA" : "SWA") +
             (p.sliding_window_cache ? "_SWC" : "_NoSWC") +
             (p.query_seqlens ? "_QueryLens" : "_NoQueryLens");
    }

    static std::shared_ptr<ov::Model> make_gqa_model(const GQAStatelessParams& p) {
        const auto f32 = ov::element::f32;
        const auto past_length = p.sliding_window_cache ? ov::Dimension(static_cast<int64_t>(kCacheCapacity))
                                                        : ov::Dimension::dynamic();

        auto query = std::make_shared<ov::op::v0::Parameter>(
            f32,
            ov::PartialShape{1, static_cast<int64_t>(kHeads), static_cast<int64_t>(kSequenceLength), static_cast<int64_t>(kHeadSize)});
        auto key = std::make_shared<ov::op::v0::Parameter>(
            f32,
            ov::PartialShape{1, static_cast<int64_t>(kKVHeads), static_cast<int64_t>(kSequenceLength), static_cast<int64_t>(kHeadSize)});
        auto value = std::make_shared<ov::op::v0::Parameter>(
            f32,
            ov::PartialShape{1, static_cast<int64_t>(kKVHeads), static_cast<int64_t>(kSequenceLength), static_cast<int64_t>(kHeadSize)});
        auto past_key = std::make_shared<ov::op::v0::Parameter>(
            f32,
            ov::PartialShape{1, static_cast<int64_t>(kKVHeads), past_length, static_cast<int64_t>(kHeadSize)});
        auto past_value = std::make_shared<ov::op::v0::Parameter>(
            f32,
            ov::PartialShape{1, static_cast<int64_t>(kKVHeads), past_length, static_cast<int64_t>(kHeadSize)});
        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});

        ov::OutputVector inputs(p.query_seqlens.has_value() ? 17 : 16);
        inputs[0] = query;
        inputs[1] = key;
        inputs[2] = value;
        inputs[3] = past_key;
        inputs[4] = past_value;
        inputs[5] = seqlens_k;
        inputs[6] = total_sequence_length;
        for (size_t i = 7; i <= 15; ++i) {
            inputs[i] = ov::op::v0::Constant::create(f32, ov::Shape{0}, {});
        }

        ov::ParameterVector parameters{query, key, value, past_key, past_value, seqlens_k, total_sequence_length};
        if (p.query_seqlens.has_value()) {
            auto query_seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
            inputs[16] = query_seqlens;
            parameters.push_back(query_seqlens);
        }

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                           static_cast<int64_t>(kHeads),
                                                                           static_cast<int64_t>(kKVHeads),
                                                                           /*scale=*/0.0f,
                                                                           /*do_rotary=*/false,
                                                                           /*rotary_interleaved=*/false,
                                                                           /*kv_cache_bit_width=*/0,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           p.local_window_size,
                                                                           p.sliding_window_cache,
                                                                           /*smooth_softmax=*/false,
                                                                           /*causal=*/true,
                                                                           /*softcap=*/0.0f,
                                                                           /*smooth_eps=*/1e-6f,
                                                                           ov::op::internal::GroupQueryAttentionQKOutput::NONE);

        ov::ResultVector results;
        for (size_t i = 0; i < gqa->get_output_size(); ++i) {
            results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(i)));
        }
        return std::make_shared<ov::Model>(results, parameters);
    }

    static std::vector<float> make_values(float tag, size_t count) {
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = 0.5f * std::sin(0.37f * static_cast<float>(i) + tag);
        }
        return values;
    }

    static size_t get_resident_cache_rows(size_t total_length, int64_t window_size) {
        if (total_length <= kCacheCapacity) {
            return total_length;
        }
        const size_t gap = kCacheCapacity - static_cast<size_t>(window_size) + 1;
        return total_length - gap * ((total_length - kCacheCapacity + gap - 1) / gap);
    }

    static void expect_prefix_near(const ov::Tensor& expected,
                                   const ov::Tensor& actual,
                                   size_t element_count,
                                   const std::string& output_name) {
        ASSERT_GE(expected.get_size(), element_count) << output_name;
        ASSERT_GE(actual.get_size(), element_count) << output_name;
        const float* expected_data = expected.data<float>();
        const float* actual_data = actual.data<float>();
        for (size_t i = 0; i < element_count; ++i) {
            EXPECT_TRUE(std::isfinite(expected_data[i])) << output_name << " reference element " << i;
            EXPECT_TRUE(std::isfinite(actual_data[i])) << output_name << " GPU element " << i;
            EXPECT_NEAR(actual_data[i], expected_data[i], 1e-3f) << output_name << " element " << i;
        }
    }

    void run_gqa_case(const GQAStatelessParams& p) {
#if defined(ANDROID)
        GTEST_SKIP();
#endif
        auto core = ov::test::utils::PluginCache::get().core();
        const auto model = make_gqa_model(p);
        ASSERT_EQ(model->get_output_size(), 3u) << "this suite covers GQA without qk_output";

        auto gpu_model = core->compile_model(model,
                                             ov::test::utils::DEVICE_GPU,
                                             {{ov::hint::inference_precision.name(), ov::element::f32}});
        ASSERT_TRUE(has_stateless_kv(gpu_model)) << "compiled model does not use stateless_kv";
        auto reference_model = core->compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
        auto gpu_request = gpu_model.create_infer_request();
        auto reference_request = reference_model.create_infer_request();

        const bool windowed_cache = p.sliding_window_cache;
        const size_t input_past_rows = windowed_cache ? kCacheCapacity : kPastLength;
        const size_t valid_query_rows = p.query_seqlens ? static_cast<size_t>(*p.query_seqlens) : kSequenceLength;
        const auto query_values = make_values(1.f, kHeads * kSequenceLength * kHeadSize);
        const auto key_values = make_values(2.f, kKVHeads * kSequenceLength * kHeadSize);
        const auto value_values = make_values(3.f, kKVHeads * kSequenceLength * kHeadSize);
        const auto past_key_values = make_values(4.f, kKVHeads * input_past_rows * kHeadSize);
        const auto past_value_values = make_values(5.f, kKVHeads * input_past_rows * kHeadSize);

        ov::Tensor seqlens_k(ov::element::i32, {1});
        seqlens_k.data<int32_t>()[0] = static_cast<int32_t>(kPastLength + valid_query_rows - 1);
        ov::Tensor total_sequence_length(ov::element::i32, {});
        total_sequence_length.data<int32_t>()[0] = static_cast<int32_t>(kPastLength + kSequenceLength);

        std::vector<ov::Tensor> inputs{
            ov::Tensor(ov::element::f32, {1, kHeads, kSequenceLength, kHeadSize}, query_values.data()),
            ov::Tensor(ov::element::f32, {1, kKVHeads, kSequenceLength, kHeadSize}, key_values.data()),
            ov::Tensor(ov::element::f32, {1, kKVHeads, kSequenceLength, kHeadSize}, value_values.data()),
            ov::Tensor(ov::element::f32, {1, kKVHeads, input_past_rows, kHeadSize}, past_key_values.data()),
            ov::Tensor(ov::element::f32, {1, kKVHeads, input_past_rows, kHeadSize}, past_value_values.data()),
            seqlens_k,
            total_sequence_length,
        };
        if (p.query_seqlens.has_value()) {
            ov::Tensor query_seqlens(ov::element::i32, {1});
            query_seqlens.data<int32_t>()[0] = *p.query_seqlens;
            inputs.push_back(query_seqlens);
        }

        for (size_t i = 0; i < inputs.size(); ++i) {
            gpu_request.set_input_tensor(i, inputs[i]);
            reference_request.set_input_tensor(i, inputs[i]);
        }
        gpu_request.infer();
        reference_request.infer();

        const auto gpu_attention = gpu_request.get_output_tensor(0);
        const auto reference_attention = reference_request.get_output_tensor(0);
        ASSERT_EQ(gpu_attention.get_shape(), (ov::Shape{1, kSequenceLength, kHeads * kHeadSize}));
        ASSERT_EQ(reference_attention.get_shape(), gpu_attention.get_shape());
        expect_prefix_near(reference_attention,
                           gpu_attention,
                           valid_query_rows * kHeads * kHeadSize,
                           "attention");

        const size_t expected_present_rows = windowed_cache ? kCacheCapacity : kPastLength + kSequenceLength;
        const ov::Shape expected_present_shape{1, kKVHeads, expected_present_rows, kHeadSize};
        const size_t present_rows_to_compare =
            windowed_cache ? get_resident_cache_rows(kPastLength + valid_query_rows, p.local_window_size)
                           : kPastLength + valid_query_rows;
        for (size_t output_idx : {1u, 2u}) {
            const auto gpu_present = gpu_request.get_output_tensor(output_idx);
            const auto reference_present = reference_request.get_output_tensor(output_idx);
            ASSERT_EQ(gpu_present.get_shape(), expected_present_shape) << "present output " << output_idx;
            ASSERT_EQ(reference_present.get_shape(), gpu_present.get_shape()) << "present output " << output_idx;
            expect_prefix_near(reference_present,
                               gpu_present,
                               present_rows_to_compare * kHeadSize,
                               output_idx == 1 ? "present_key" : "present_value");
        }
    }
};

TEST_P(GQAStatelessAttentionTests, matches_template) {
    run_gqa_case(GetParam());
}

INSTANTIATE_TEST_SUITE_P(smoke_GQAStatelessAttention,
                         GQAStatelessAttentionTests,
                         ::testing::Values(GQAStatelessParams{-1, false, std::nullopt},
                                           GQAStatelessParams{-1, false, 2},
                                           GQAStatelessParams{4, false, std::nullopt},
                                           GQAStatelessParams{4, false, 2},
                                           GQAStatelessParams{4, true, std::nullopt},
                                           GQAStatelessParams{4, true, 2}),
                         GQAStatelessAttentionTests::get_test_case_name);

// qk_output keeps absolute score columns and spans total_sequence_length while StatelessKV trims its buffer.
class GQAQKOutputStatelessTests : public ::testing::Test {
public:
    static constexpr size_t kHeads = 2;
    static constexpr size_t kKVHeads = 1;
    static constexpr size_t kHeadSize = 64;
    static constexpr size_t kCapacity = 8;
    static constexpr size_t kPast = 4;
    static constexpr size_t kNew = 1;

    struct QKCase {
        int64_t local_window_size;
        ov::op::internal::GroupQueryAttentionQKOutput qk_output;
        int32_t total_sequence_length;
    };

    struct Reference {
        std::vector<float> attention;  // [S, num_heads * head_size]
        std::vector<float> qk;         // [num_heads, S, total_sequence_length]
    };

    // Builds: GQA(num_heads=2, kv_num_heads=1, head_size=64, causal, qk_output), static past capacity C=8,
    // one new token after P=4 past rows, no query_seqlens.
    static std::shared_ptr<ov::Model> make_model(const QKCase& c) {
        const auto f32 = ov::element::f32;
        auto q = std::make_shared<ov::op::v0::Parameter>(f32, ov::Shape{1, kHeads, kNew, kHeadSize});
        auto k = std::make_shared<ov::op::v0::Parameter>(f32, ov::Shape{1, kKVHeads, kNew, kHeadSize});
        auto v = std::make_shared<ov::op::v0::Parameter>(f32, ov::Shape{1, kKVHeads, kNew, kHeadSize});
        auto past_key = std::make_shared<ov::op::v0::Parameter>(f32, ov::Shape{1, kKVHeads, kCapacity, kHeadSize});
        auto past_value = std::make_shared<ov::op::v0::Parameter>(f32, ov::Shape{1, kKVHeads, kCapacity, kHeadSize});
        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{});

        ov::OutputVector inputs(17);
        inputs[0] = q;
        inputs[1] = k;
        inputs[2] = v;
        inputs[3] = past_key;
        inputs[4] = past_value;
        inputs[5] = seqlens_k;
        inputs[6] = total_sequence_length;
        for (size_t i = 7; i < inputs.size(); ++i) {
            inputs[i] = ov::op::v0::Constant::create(f32, ov::Shape{0}, {});
        }

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                           static_cast<int64_t>(kHeads),
                                                                           static_cast<int64_t>(kKVHeads),
                                                                           /*scale=*/0.0f,
                                                                           /*do_rotary=*/false,
                                                                           /*rotary_interleaved=*/false,
                                                                           /*kv_cache_bit_width=*/0,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                           c.local_window_size,
                                                                           /*sliding_window_cache=*/false,
                                                                           /*smooth_softmax=*/false,
                                                                           /*causal=*/true,
                                                                           /*softcap=*/0.0f,
                                                                           /*qk_norm_epsilon=*/1e-6f,
                                                                           c.qk_output);

        ov::ResultVector results;
        for (size_t i = 0; i < 4; ++i) {
            results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(i)));
        }
        return std::make_shared<ov::Model>(results,
                                           ov::ParameterVector{q, k, v, past_key, past_value, seqlens_k, total_sequence_length});
    }

    static float sample(float tag, size_t index) {
        return 0.5f * std::sin(0.37f * static_cast<float>(index) + tag);
    }

    static std::vector<float> make_values(float tag, size_t count) {
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = sample(tag, i);
        }
        return values;
    }

    // Past rows [0, P) are filled; the unused capacity rows stay zero.
    static std::vector<float> make_past(float tag) {
        std::vector<float> past(kKVHeads * kCapacity * kHeadSize, 0.f);
        for (size_t h = 0; h < kKVHeads; ++h) {
            for (size_t p = 0; p < kPast; ++p) {
                for (size_t d = 0; d < kHeadSize; ++d) {
                    const size_t index = (h * kCapacity + p) * kHeadSize + d;
                    past[index] = sample(tag, index);
                }
            }
        }
        return past;
    }

    // Naive GQA over the kPast + kNew valid keys; masked qk_output entries are 0, as in ONNX Runtime.
    static Reference make_reference(const QKCase& c,
                                    const std::vector<float>& q,
                                    const std::vector<float>& past_key,
                                    const std::vector<float>& past_value,
                                    const std::vector<float>& key,
                                    const std::vector<float>& value) {
        const size_t total = static_cast<size_t>(c.total_sequence_length);
        const size_t keys = kPast + kNew;
        const size_t kv_per_group = kHeads / kKVHeads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadSize));
        const bool after_softmax = c.qk_output == ov::op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX;

        const auto key_at = [&](size_t kv_head, size_t pos, size_t d) {
            return pos < kPast ? past_key[(kv_head * kCapacity + pos) * kHeadSize + d]
                               : key[(kv_head * kNew + (pos - kPast)) * kHeadSize + d];
        };
        const auto value_at = [&](size_t kv_head, size_t pos, size_t d) {
            return pos < kPast ? past_value[(kv_head * kCapacity + pos) * kHeadSize + d]
                               : value[(kv_head * kNew + (pos - kPast)) * kHeadSize + d];
        };

        Reference ref;
        ref.attention.assign(kNew * kHeads * kHeadSize, 0.f);
        ref.qk.assign(kHeads * kNew * total, 0.f);
        for (size_t h = 0; h < kHeads; ++h) {
            const size_t kv_head = h / kv_per_group;
            for (size_t s = 0; s < kNew; ++s) {
                const size_t query_pos = kPast + s;
                std::vector<bool> valid(keys, false);
                std::vector<float> logits(keys, 0.f);
                for (size_t j = 0; j < keys; ++j) {
                    valid[j] = j <= query_pos &&
                               (c.local_window_size < 1 || query_pos - j < static_cast<size_t>(c.local_window_size));
                    if (!valid[j]) {
                        continue;
                    }
                    float dot = 0.f;
                    for (size_t d = 0; d < kHeadSize; ++d) {
                        dot += q[(h * kNew + s) * kHeadSize + d] * key_at(kv_head, j, d);
                    }
                    logits[j] = dot * scale;
                }

                float max_logit = std::numeric_limits<float>::lowest();
                for (size_t j = 0; j < keys; ++j) {
                    if (valid[j]) {
                        max_logit = std::max(max_logit, logits[j]);
                    }
                }
                std::vector<float> probs(keys, 0.f);
                float denom = 0.f;
                for (size_t j = 0; j < keys; ++j) {
                    if (valid[j]) {
                        probs[j] = std::exp(logits[j] - max_logit);
                        denom += probs[j];
                    }
                }
                for (size_t j = 0; j < keys; ++j) {
                    probs[j] /= denom;
                }

                for (size_t j = 0; j < std::min(total, keys); ++j) {
                    ref.qk[(h * kNew + s) * total + j] = after_softmax ? probs[j] : (valid[j] ? logits[j] : 0.f);
                }
                for (size_t j = 0; j < keys; ++j) {
                    for (size_t d = 0; d < kHeadSize; ++d) {
                        ref.attention[s * kHeads * kHeadSize + h * kHeadSize + d] += probs[j] * value_at(kv_head, j, d);
                    }
                }
            }
        }
        return ref;
    }

    static ov::Tensor make_tensor(const std::vector<float>& values, const ov::Shape& shape) {
        ov::Tensor tensor(ov::element::f32, shape);
        std::copy(values.begin(), values.end(), tensor.data<float>());
        return tensor;
    }

    static void expect_near(const ov::Tensor& actual, const std::vector<float>& expected, const std::string& name) {
        ASSERT_EQ(actual.get_size(), expected.size()) << name;
        const float* data = actual.data<float>();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(data[i], expected[i], 1e-3f) << name << " element " << i;
        }
    }

    void run_qk_output_case(const QKCase& c) {
#if defined(ANDROID)
        GTEST_SKIP();
#endif
        auto core = ov::test::utils::PluginCache::get().core();
        const auto model = make_model(c);
        auto compiled_model = core->compile_model(model,
                                                  ov::test::utils::DEVICE_GPU,
                                                  {{ov::hint::inference_precision.name(), ov::element::f32}});
        ASSERT_TRUE(has_stateless_kv(compiled_model)) << "compiled model does not use stateless_kv";

        const auto q = make_values(1.f, kHeads * kNew * kHeadSize);
        const auto key = make_values(2.f, kKVHeads * kNew * kHeadSize);
        const auto value = make_values(3.f, kKVHeads * kNew * kHeadSize);
        const auto past_key = make_past(4.f);
        const auto past_value = make_past(5.f);

        ov::Tensor seqlens_k(ov::element::i32, {1});
        seqlens_k.data<int32_t>()[0] = static_cast<int32_t>(kPast + kNew - 1);
        ov::Tensor total(ov::element::i32, {});
        total.data<int32_t>()[0] = c.total_sequence_length;

        const std::vector<ov::Tensor> inputs{
            make_tensor(q, {1, kHeads, kNew, kHeadSize}),
            make_tensor(key, {1, kKVHeads, kNew, kHeadSize}),
            make_tensor(value, {1, kKVHeads, kNew, kHeadSize}),
            make_tensor(past_key, {1, kKVHeads, kCapacity, kHeadSize}),
            make_tensor(past_value, {1, kKVHeads, kCapacity, kHeadSize}),
            seqlens_k,
            total,
        };
        auto request = compiled_model.create_infer_request();
        for (size_t i = 0; i < inputs.size(); ++i) {
            request.set_input_tensor(i, inputs[i]);
        }
        request.infer();

        const auto attention = request.get_output_tensor(0);
        const auto present_key = request.get_output_tensor(1);
        const auto present_value = request.get_output_tensor(2);
        const auto qk_output = request.get_output_tensor(3);

        EXPECT_EQ(attention.get_shape(), (ov::Shape{1, kNew, kHeads * kHeadSize}));
        EXPECT_EQ(present_key.get_shape(), (ov::Shape{1, kKVHeads, kCapacity, kHeadSize}));
        EXPECT_EQ(present_value.get_shape(), (ov::Shape{1, kKVHeads, kCapacity, kHeadSize}));
        ASSERT_EQ(qk_output.get_shape(), (ov::Shape{1, kHeads, kNew, static_cast<size_t>(c.total_sequence_length)}));

        const auto reference = make_reference(c, q, past_key, past_value, key, value);
        expect_near(attention, reference.attention, "attention");
        expect_near(qk_output, reference.qk, "qk_output");
    }
};

// Trailing columns: StatelessKV buffer is past + new (5), qk_output must be padded to total (8) with zeros.
TEST_F(GQAQKOutputStatelessTests, smoke_gqa_qk_output_stateless_kv_trailing_total) {
    this->run_qk_output_case({/*local_window_size=*/-1,
                              ov::op::internal::GroupQueryAttentionQKOutput::BEFORE_SOFTMAX,
                              /*total_sequence_length=*/8});
}

// Leading columns: window 2 keeps absolute keys {3, 4}, so qk_output columns 3 and 4 hold them.
TEST_F(GQAQKOutputStatelessTests, smoke_gqa_qk_output_stateless_kv_window_leading_columns) {
    this->run_qk_output_case({/*local_window_size=*/2,
                              ov::op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX,
                              /*total_sequence_length=*/8});
}

}  // namespace
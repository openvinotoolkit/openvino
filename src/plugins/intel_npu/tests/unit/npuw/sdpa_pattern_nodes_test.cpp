// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/openvino.hpp"
#include "util.hpp"

namespace {

using ExpectedNodes = ov::npuw::util::SDPAPatternNodes;

struct ModelBuildResult {
    std::shared_ptr<ov::Model> model;
    std::vector<ExpectedNodes> expected;
};

ModelBuildResult build_sdpa_model(size_t num_sdpa, bool miss_key_concat = false, bool miss_past_key_param = false) {
    using namespace ov;

    const Shape past_shape = {1, 4, 8, 64};
    const Shape new_token_shape = {1, 4, 1, 64};
    const Shape mask_shape = {1, 1, 1, 9};

    ParameterVector params;
    ResultVector results;
    std::vector<ExpectedNodes> expected;
    expected.reserve(num_sdpa);

    std::shared_ptr<ov::Node> prev_attn_out;  // Track output of previous SDPA to chain them

    for (size_t n = 0; n < num_sdpa; ++n) {
        const std::string idx = std::to_string(n);

        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = ov::test::utils::make_param(element::f32, shape, name);
            params.push_back(p);
            return p;
        };

        auto past_value = make_param("past_key_values." + idx + ".value", past_shape);
        std::shared_ptr<op::v0::Parameter> past_key;
        std::shared_ptr<op::v0::Parameter> fallback_key;
        if (miss_past_key_param) {
            fallback_key = make_param("fallback_key." + idx, past_shape);
        } else {
            past_key = make_param("past_key_values." + idx + ".key", past_shape);
        }

        // Use output from previous SDPA as query for current SDPA (chain layers)
        std::shared_ptr<ov::Node> query;
        if (n == 0) {
            query = make_param("query." + idx, new_token_shape);
        } else {
            // Reshape previous attention output to query shape and use as input
            auto reshape_shape = op::v0::Constant::create(element::i64, Shape{4}, {1, 4, 1, 64});
            query = std::make_shared<op::v1::Reshape>(prev_attn_out, reshape_shape, false);
            query->set_friendly_name("query_from_prev." + idx);
        }

        auto new_key = make_param("new_key." + idx, new_token_shape);
        auto new_value = make_param("new_value." + idx, new_token_shape);
        auto mask = make_param("mask." + idx, mask_shape);

        std::shared_ptr<ov::Node> key_path;
        std::shared_ptr<ov::Node> key_concat;
        if (miss_key_concat) {
            key_path = new_key;
        } else {
            key_concat =
                std::make_shared<op::v0::Concat>(OutputVector{(miss_past_key_param ? fallback_key : past_key), new_key},
                                                 2);
            key_concat->set_friendly_name("concat_key." + idx);
            key_path = key_concat;
        }

        auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 2);
        value_concat->set_friendly_name("concat_value." + idx);

        auto qk = std::make_shared<op::v0::MatMul>(query, key_path, false, true);
        qk->set_friendly_name("matmul1." + idx);
        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add." + idx);
        auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
        softmax->set_friendly_name("softmax." + idx);
        auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), value_concat->output(0));
        matmul2->set_friendly_name("matmul2." + idx);

        auto make_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).get_tensor().set_names({name});
            results.push_back(r);
        };

        make_result(key_path->output(0), "present." + idx + ".key");
        make_result(value_concat->output(0), "present." + idx + ".value");
        make_result(matmul2->output(0), "attn_out." + idx);

        prev_attn_out = matmul2;  // Store output for next iteration

        {
            ExpectedNodes en;
            en.matmul1_node = qk;
            en.matmul2_node = matmul2;
            en.softmax_node = softmax;
            en.add_node = add;
            en.past_key_concat_node = key_concat;
            en.past_value_concat_node = value_concat;
            expected.push_back(std::move(en));
        }
    }

    auto model = std::make_shared<Model>(results, params, "sdpa_pattern_nodes_test_model");
    model->validate_nodes_and_infer_types();
    // ov::save_model(model, "sdpa_pattern_nodes_test_model.xml");
    return {model, expected};
}

std::shared_ptr<ov::Model> build_sdpa_model_with_attention_sink(int64_t slice_begin = 0,
                                                                int64_t slice_end = 9,
                                                                int64_t slice_step = 1,
                                                                int64_t slice_axis = -1,
                                                                bool include_slice = true) {
    using namespace ov;

    const Shape past_shape = {1, 4, 8, 64};
    const Shape new_token_shape = {1, 4, 1, 64};
    const Shape mask_shape = {1, 1, 1, 9};
    const int64_t softmax_dim = 10;
    std::size_t value_context = softmax_dim;
    if (include_slice && (slice_axis == -1 || slice_axis == 3)) {
        const auto clipped_begin = std::max<int64_t>(0, std::min(slice_begin, softmax_dim));
        const auto clipped_end = std::max<int64_t>(clipped_begin, std::min(slice_end, softmax_dim));
        if (slice_step > 0) {
            value_context = static_cast<std::size_t>((clipped_end - clipped_begin + slice_step - 1) / slice_step);
        }
    }

    ParameterVector params;
    auto make_param = [&](const std::string& name, const Shape& shape) {
        auto param = std::make_shared<op::v0::Parameter>(element::f32, shape);
        param->set_friendly_name(name);
        param->output(0).get_tensor().set_names({name});
        params.push_back(param);
        return param;
    };

    auto query = make_param("query.0", new_token_shape);
    auto past_key = make_param("past_key_values.0.key", past_shape);
    auto past_value = make_param("past_key_values.0.value", Shape{1, 4, value_context - 1, 64});
    auto new_key = make_param("new_key.0", new_token_shape);
    auto new_value = make_param("new_value.0", new_token_shape);
    auto mask = make_param("mask.0", mask_shape);
    auto sink = make_param("sink.0", Shape{1, 4, 1, 1});

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
    key_concat->set_friendly_name("concat_key.0");
    auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 2);
    value_concat->set_friendly_name("concat_value.0");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk, mask);
    add->set_friendly_name("add.0");
    auto sink_broadcast = std::make_shared<op::v1::Broadcast>(
        sink,
        op::v0::Constant::create(element::i64, Shape{4}, std::vector<int64_t>{1, 4, 1, 1}));
    auto scores_with_sink = std::make_shared<op::v0::Concat>(OutputVector{add, sink_broadcast}, -1);
    scores_with_sink->set_friendly_name("scores_with_sink.0");
    auto softmax = std::make_shared<op::v8::Softmax>(scores_with_sink, 3);
    softmax->set_friendly_name("softmax.0");
    Output<Node> probabilities = softmax;
    if (include_slice) {
        auto slice = std::make_shared<op::v8::Slice>(softmax,
                                                     op::v0::Constant::create(element::i64, Shape{1}, {slice_begin}),
                                                     op::v0::Constant::create(element::i64, Shape{1}, {slice_end}),
                                                     op::v0::Constant::create(element::i64, Shape{1}, {slice_step}),
                                                     op::v0::Constant::create(element::i64, Shape{1}, {slice_axis}));
        slice->set_friendly_name("remove_sink_probability.0");
        probabilities = slice;
    }
    auto matmul2 = std::make_shared<op::v0::MatMul>(probabilities, value_concat);
    matmul2->set_friendly_name("matmul2.0");

    ResultVector results;
    auto make_result = [&](const Output<Node>& output, const std::string& name) {
        auto result = std::make_shared<op::v0::Result>(output);
        result->set_friendly_name(name);
        result->output(0).get_tensor().set_names({name});
        results.push_back(result);
    };
    make_result(key_concat, "present.0.key");
    make_result(value_concat, "present.0.value");
    make_result(matmul2, "attn_out.0");

    return std::make_shared<Model>(results, params, "sdpa_attention_sink_model");
}

TEST(SdpaPatternNodesTest, RejectsPostQKScale) {
    auto model = build_sdpa_model_with_attention_sink();
    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
    ASSERT_TRUE(pattern.is_valid());
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.5f});
    auto scaled_scores = std::make_shared<ov::op::v1::Multiply>(pattern.matmul1_node, scale);
    pattern.add_node->input(0).replace_source_output(scaled_scores);
    model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::util::find_sdpa_pattern_nodes(model).is_valid());
}

TEST(SdpaPatternNodesTest, RejectsExplicitKeyTranspose) {
    auto model = build_sdpa_model_with_attention_sink();
    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
    ASSERT_TRUE(pattern.is_valid());
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto key = std::make_shared<ov::op::v1::Transpose>(pattern.matmul1_node->input_value(1), order);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(pattern.matmul1_node->input_value(0), key, false, false);
    pattern.add_node->input(0).replace_source_output(matmul);
    model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::util::find_sdpa_pattern_nodes(model).is_valid());
}

void expect_nodes_equal(const ov::npuw::util::SDPAPatternNodes& actual, const ExpectedNodes& expected) {
    EXPECT_EQ(actual.matmul1_node, expected.matmul1_node);
    EXPECT_EQ(actual.matmul2_node, expected.matmul2_node);
    EXPECT_EQ(actual.softmax_node, expected.softmax_node);
    EXPECT_EQ(actual.add_node, expected.add_node);
    // EXPECT_EQ(actual.past_key_param_node, expected.past_key_param_node);
    // EXPECT_EQ(actual.past_value_param_node, expected.past_value_param_node);
    EXPECT_EQ(actual.past_key_concat_node, expected.past_key_concat_node);
    EXPECT_EQ(actual.past_value_concat_node, expected.past_value_concat_node);
}

std::string sort_key(const ExpectedNodes& nodes) {
    return nodes.matmul1_node->get_friendly_name();
}

struct PoisonBuildResult {
    std::shared_ptr<ov::Node> chain_out;
};

PoisonBuildResult make_poisoned_sdpa(const std::string& idx,
                                     size_t poison_type,
                                     const std::shared_ptr<ov::Node>& query_in,
                                     ov::ParameterVector& params,
                                     ov::ResultVector& results) {
    using namespace ov;

    const Shape q_shape = {1, 4, 1, 64};
    const Shape k_shape = {1, 4, 9, 64};
    const Shape v_shape = {1, 4, 9, 64};
    const Shape score_shape = {1, 4, 1, 9};
    const Shape score_bias_shape = {1, 1, 1, 9};

    auto make_param = [&](const std::string& name, const Shape& shape) {
        auto p = ov::test::utils::make_param(element::f32, shape, name);
        params.push_back(p);
        return p;
    };

    auto q = query_in;
    if (!q) {
        q = make_param("poison_query." + idx, q_shape);
    }

    auto k = make_param("poison_key." + idx, k_shape);
    auto v = make_param("poison_value." + idx, v_shape);

    std::shared_ptr<ov::Node> poison_out;
    std::shared_ptr<ov::Node> chain_out;
    switch (poison_type % 4) {
    case 0: {
        // Missing Add: MatMul -> Softmax -> MatMul
        auto mm1 = std::make_shared<op::v0::MatMul>(q, k, false, true);
        mm1->set_friendly_name("poison_matmul1." + idx);
        auto sm = std::make_shared<op::v8::Softmax>(mm1, 3);
        sm->set_friendly_name("poison_softmax." + idx);
        auto mm2 = std::make_shared<op::v0::MatMul>(sm, v);
        mm2->set_friendly_name("poison_matmul2." + idx);
        poison_out = mm2;
        chain_out = mm2;
        break;
    }
    case 1: {
        // Missing second MatMul: MatMul -> Add -> Softmax
        auto mm1 = std::make_shared<op::v0::MatMul>(q, k, false, true);
        mm1->set_friendly_name("poison_matmul1." + idx);
        auto mask = make_param("poison_mask." + idx, score_bias_shape);
        auto add = std::make_shared<op::v1::Add>(mm1, mask);
        add->set_friendly_name("poison_add." + idx);
        auto sm = std::make_shared<op::v8::Softmax>(add, 3);
        sm->set_friendly_name("poison_softmax." + idx);
        poison_out = sm;
        // Keep the global chain shape stable for next attention block.
        chain_out = q;
        break;
    }
    case 2: {
        // Missing first MatMul: Add -> Softmax -> MatMul
        auto score = make_param("poison_score." + idx, score_shape);
        auto mask = make_param("poison_mask." + idx, score_bias_shape);
        auto add = std::make_shared<op::v1::Add>(score, mask);
        add->set_friendly_name("poison_add." + idx);
        auto sm = std::make_shared<op::v8::Softmax>(add, 3);
        sm->set_friendly_name("poison_softmax." + idx);
        auto mm2 = std::make_shared<op::v0::MatMul>(sm, v);
        mm2->set_friendly_name("poison_matmul2." + idx);
        poison_out = mm2;
        chain_out = mm2;
        break;
    }
    default: {
        // Missing Softmax: MatMul -> Add -> MatMul
        auto mm1 = std::make_shared<op::v0::MatMul>(q, k, false, true);
        mm1->set_friendly_name("poison_matmul1." + idx);
        auto mask = make_param("poison_mask." + idx, score_bias_shape);
        auto add = std::make_shared<op::v1::Add>(mm1, mask);
        add->set_friendly_name("poison_add." + idx);
        auto mm2 = std::make_shared<op::v0::MatMul>(add, v);
        mm2->set_friendly_name("poison_matmul2." + idx);
        poison_out = mm2;
        chain_out = mm2;
        break;
    }
    }

    auto r = std::make_shared<op::v0::Result>(poison_out);
    r->set_friendly_name("poison_out." + idx);
    r->output(0).get_tensor().set_names({"poison_out." + idx});
    results.push_back(r);

    return {chain_out};
}

ModelBuildResult build_noisy_sdpa_model(size_t num_sdpa, size_t broken_idx, size_t poison_count) {
    using namespace ov;

    const Shape past_shape = {1, 4, 8, 64};
    const Shape new_token_shape = {1, 4, 1, 64};
    const Shape context_shape = {1, 4, 9, 64};
    const Shape mask_shape = {1, 1, 1, 9};

    ParameterVector params;
    ResultVector results;
    std::vector<ExpectedNodes> expected;
    expected.reserve(num_sdpa);

    std::shared_ptr<ov::Node> prev_attn_out;
    size_t emitted_poison = 0;

    auto maybe_add_poison = [&]() {
        if (emitted_poison >= poison_count) {
            return;
        }
        const std::string poison_idx = std::to_string(emitted_poison);
        auto poison = make_poisoned_sdpa(poison_idx, emitted_poison, prev_attn_out, params, results);
        prev_attn_out = poison.chain_out;
        emitted_poison++;
    };

    for (size_t n = 0; n < num_sdpa; ++n) {
        const std::string idx = std::to_string(n);
        const bool is_broken = (n == broken_idx);

        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = ov::test::utils::make_param(element::f32, shape, name);
            params.push_back(p);
            return p;
        };

        std::shared_ptr<op::v0::Parameter> past_key;
        std::shared_ptr<op::v0::Parameter> past_value;

        if (!is_broken) {
            past_key = make_param("past_key_values." + idx + ".key", past_shape);
            past_value = make_param("past_key_values." + idx + ".value", past_shape);
        }

        std::shared_ptr<ov::Node> query;
        if (!prev_attn_out) {
            query = make_param("query." + idx, new_token_shape);
        } else {
            query = prev_attn_out;
        }
        auto new_key = make_param("new_key." + idx, new_token_shape);
        auto new_value = make_param("new_value." + idx, new_token_shape);
        auto mask = make_param("mask." + idx, mask_shape);

        std::shared_ptr<ov::Node> key_path;
        std::shared_ptr<ov::Node> value_path;
        std::shared_ptr<ov::Node> key_concat;
        std::shared_ptr<ov::Node> value_concat;

        if (is_broken) {
            // No-concat SDPA: direct cache parameters without KV-cache concat, pattern is invalid.
            key_path = make_param("cache_key." + idx, context_shape);
            value_path = make_param("cache_value." + idx, context_shape);
        } else {
            key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
            key_concat->set_friendly_name("concat_key." + idx);
            key_path = key_concat;

            value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 2);
            value_concat->set_friendly_name("concat_value." + idx);
            value_path = value_concat;
        }

        auto qk = std::make_shared<op::v0::MatMul>(query, key_path, false, true);
        qk->set_friendly_name("matmul1." + idx);
        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add." + idx);
        auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
        softmax->set_friendly_name("softmax." + idx);
        auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), value_path->output(0));
        matmul2->set_friendly_name("matmul2." + idx);

        auto make_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).get_tensor().set_names({name});
            results.push_back(r);
        };

        make_result(key_path->output(0), "present." + idx + ".key");
        make_result(value_path->output(0), "present." + idx + ".value");
        make_result(matmul2->output(0), "attn_out." + idx);

        prev_attn_out = matmul2;

        {
            ExpectedNodes en;
            en.matmul1_node = qk;
            en.matmul2_node = matmul2;
            en.softmax_node = softmax;
            en.add_node = add;
            en.past_key_concat_node = key_concat;
            en.past_value_concat_node = value_concat;
            expected.push_back(std::move(en));
        }

        maybe_add_poison();
    }

    while (emitted_poison < poison_count) {
        maybe_add_poison();
    }

    auto model = std::make_shared<Model>(results, params, "sdpa_pattern_nodes_noisy_test_model");
    model->validate_nodes_and_infer_types();
    return {model, expected};
}

ModelBuildResult build_sdpa_model_with_wrapped_concats(size_t num_sdpa) {
    using namespace ov;

    const Shape past_shape = {1, 4, 8, 64};
    const Shape new_token_shape = {1, 4, 1, 64};
    const Shape cache_shape = {1, 4, 9, 64};
    const Shape mask_shape = {1, 1, 1, 9};

    ParameterVector params;
    ResultVector results;
    std::vector<ExpectedNodes> expected;
    expected.reserve(num_sdpa);

    for (size_t n = 0; n < num_sdpa; ++n) {
        const std::string idx = std::to_string(n);

        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = ov::test::utils::make_param(element::f32, shape, name);
            params.push_back(p);
            return p;
        };

        auto past_key = make_param("past_key_values." + idx + ".key", past_shape);
        auto past_value = make_param("past_key_values." + idx + ".value", past_shape);
        auto query = make_param("query_wrapped." + idx, new_token_shape);
        auto new_key = make_param("new_key_wrapped." + idx, new_token_shape);
        auto new_value = make_param("new_value_wrapped." + idx, new_token_shape);
        auto mask = make_param("mask_wrapped." + idx, mask_shape);

        auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
        key_concat->set_friendly_name("concat_key_wrapped." + idx);
        auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 2);
        value_concat->set_friendly_name("concat_value_wrapped." + idx);

        auto shape_c = op::v0::Constant::create(element::i64,
                                                Shape{4},
                                                {static_cast<int64_t>(cache_shape[0]),
                                                 static_cast<int64_t>(cache_shape[1]),
                                                 static_cast<int64_t>(cache_shape[2]),
                                                 static_cast<int64_t>(cache_shape[3])});

        auto key_reshape = std::make_shared<op::v1::Reshape>(key_concat, shape_c, false);
        key_reshape->set_friendly_name("reshape_key_wrapped." + idx);
        auto value_reshape = std::make_shared<op::v1::Reshape>(value_concat, shape_c, false);
        value_reshape->set_friendly_name("reshape_value_wrapped." + idx);

        auto qk = std::make_shared<op::v0::MatMul>(query, key_reshape, false, true);
        qk->set_friendly_name("matmul1_wrapped." + idx);
        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add_wrapped." + idx);
        auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
        softmax->set_friendly_name("softmax_wrapped." + idx);
        auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), value_reshape->output(0));
        matmul2->set_friendly_name("matmul2_wrapped." + idx);

        auto make_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).get_tensor().set_names({name});
            results.push_back(r);
        };

        make_result(key_reshape->output(0), "present." + idx + ".key");
        make_result(value_reshape->output(0), "present." + idx + ".value");
        make_result(matmul2->output(0), "attn_out_wrapped." + idx);

        {
            ExpectedNodes en;
            en.matmul1_node = qk;
            en.matmul2_node = matmul2;
            en.softmax_node = softmax;
            en.add_node = add;
            en.past_key_concat_node = key_concat;
            en.past_value_concat_node = value_concat;
            expected.push_back(std::move(en));
        }
    }

    auto model = std::make_shared<Model>(results, params, "sdpa_pattern_nodes_wrapped_concat_model");
    model->validate_nodes_and_infer_types();
    return {model, expected};
}

ModelBuildResult build_sdpa_model_without_concats(size_t num_sdpa) {
    using namespace ov;

    const Shape cache_shape = {1, 4, 9, 64};
    const Shape query_shape = {1, 4, 1, 64};
    const Shape mask_shape = {1, 1, 1, 9};

    ParameterVector params;
    ResultVector results;
    std::vector<ExpectedNodes> expected;
    expected.reserve(num_sdpa);

    for (size_t n = 0; n < num_sdpa; ++n) {
        const std::string idx = std::to_string(n);

        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = ov::test::utils::make_param(element::f32, shape, name);
            params.push_back(p);
            return p;
        };

        auto query = make_param("query_noconcat." + idx, query_shape);
        auto key_context = make_param("cache_key_noconcat." + idx, cache_shape);
        auto value_context = make_param("cache_value_noconcat." + idx, cache_shape);
        auto mask = make_param("mask_noconcat." + idx, mask_shape);

        auto qk = std::make_shared<op::v0::MatMul>(query, key_context, false, true);
        qk->set_friendly_name("matmul1_noconcat." + idx);
        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add_noconcat." + idx);
        auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
        softmax->set_friendly_name("softmax_noconcat." + idx);
        auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), value_context->output(0));
        matmul2->set_friendly_name("matmul2_noconcat." + idx);

        auto out = std::make_shared<op::v0::Result>(matmul2);
        out->set_friendly_name("attn_out_noconcat." + idx);
        out->output(0).get_tensor().set_names({"attn_out_noconcat." + idx});
        results.push_back(out);

        {
            ExpectedNodes en;
            en.matmul1_node = qk;
            en.matmul2_node = matmul2;
            en.softmax_node = softmax;
            en.add_node = add;
            // past_key/value_concat_node intentionally nullptr (no-concat model)
            expected.push_back(std::move(en));
        }
    }

    auto model = std::make_shared<Model>(results, params, "sdpa_pattern_nodes_no_concat_model");
    model->validate_nodes_and_infer_types();
    return {model, expected};
}

// Build a model that simulates post-SplitKVCacheIntoBlocks state: each SDPA layer's
// past key/value is split into `num_blocks` block parameters
// (named past_key_values.N.key_block_M / past_key_values.N.value_block_M).
// All block params for one layer are concatenated together with the new token
// through a single multi-input Concat.
ModelBuildResult build_sdpa_model_with_block_kv_cache(size_t num_sdpa, size_t num_blocks) {
    using namespace ov;

    const size_t block_size = 4;                              // tokens per block
    const size_t total_kv_len = num_blocks * block_size + 1;  // +1 for the new token

    const Shape block_shape = {1, 4, block_size, 64};
    const Shape new_token_shape = {1, 4, 1, 64};
    const Shape mask_shape = {1, 1, 1, total_kv_len};

    ParameterVector params;
    ResultVector results;
    std::vector<ExpectedNodes> expected;
    expected.reserve(num_sdpa);

    for (size_t n = 0; n < num_sdpa; ++n) {
        const std::string idx = std::to_string(n);

        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = ov::test::utils::make_param(element::f32, shape, name);
            params.push_back(p);
            return p;
        };

        // Create one key/value block parameter per block.
        OutputVector key_inputs, value_inputs;
        for (size_t b = 0; b < num_blocks; ++b) {
            const std::string bsuf = "_block_" + std::to_string(b);
            key_inputs.push_back(make_param("past_key_values." + idx + ".key" + bsuf, block_shape)->output(0));
            value_inputs.push_back(make_param("past_key_values." + idx + ".value" + bsuf, block_shape)->output(0));
        }

        auto query = make_param("query." + idx, new_token_shape);
        auto new_key = make_param("new_key." + idx, new_token_shape);
        auto new_value = make_param("new_value." + idx, new_token_shape);
        auto mask = make_param("mask." + idx, mask_shape);

        key_inputs.push_back(new_key->output(0));
        value_inputs.push_back(new_value->output(0));

        // Single multi-input Concat merges all blocks + new token.
        auto key_concat = std::make_shared<op::v0::Concat>(key_inputs, 2);
        key_concat->set_friendly_name("concat_key." + idx);
        auto value_concat = std::make_shared<op::v0::Concat>(value_inputs, 2);
        value_concat->set_friendly_name("concat_value." + idx);

        auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
        qk->set_friendly_name("matmul1." + idx);
        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add." + idx);
        auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
        softmax->set_friendly_name("softmax." + idx);
        auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), value_concat->output(0));
        matmul2->set_friendly_name("matmul2." + idx);

        auto make_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).get_tensor().set_names({name});
            results.push_back(r);
        };

        make_result(key_concat->output(0), "present." + idx + ".key");
        make_result(value_concat->output(0), "present." + idx + ".value");
        make_result(matmul2->output(0), "attn_out." + idx);

        {
            ExpectedNodes en;
            en.matmul1_node = qk;
            en.matmul2_node = matmul2;
            en.softmax_node = softmax;
            en.add_node = add;
            en.past_key_concat_node = key_concat;
            en.past_value_concat_node = value_concat;
            expected.push_back(std::move(en));
        }
    }

    auto model = std::make_shared<Model>(results, params, "sdpa_block_kv_cache_model");
    model->validate_nodes_and_infer_types();
    return {model, expected};
}

TEST(SdpaPatternNodesTest, MissingConcatKeepsSearchStableAndReturnsInvalidPattern) {
    const auto built = build_sdpa_model(/*num_sdpa=*/1, /*miss_key_concat=*/true, /*miss_past_key_param=*/false);

    auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(built.model);
    const auto& expected = built.expected.front();

    EXPECT_FALSE(pattern.is_valid());
    EXPECT_EQ(pattern.matmul1_node, expected.matmul1_node);
    EXPECT_EQ(pattern.matmul2_node, expected.matmul2_node);
    EXPECT_EQ(pattern.softmax_node, expected.softmax_node);
    EXPECT_EQ(pattern.add_node, expected.add_node);
    // EXPECT_EQ(pattern.past_key_param_node, expected.past_key_param_node);
    // EXPECT_EQ(pattern.past_value_param_node, expected.past_value_param_node);
    EXPECT_EQ(pattern.past_key_concat_node, nullptr);
    EXPECT_EQ(pattern.past_value_concat_node, expected.past_value_concat_node);
}

TEST(SdpaPatternNodesTest, SingleBrokenSdpaWithoutAnyConcatReturnsInvalidPattern) {
    const auto built = build_noisy_sdpa_model(/*num_sdpa=*/1, /*broken_idx=*/0, /*poison_count=*/0);

    auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(built.model);
    const auto& expected = built.expected.front();

    EXPECT_FALSE(pattern.is_valid());
    EXPECT_EQ(pattern.matmul1_node, expected.matmul1_node);
    EXPECT_EQ(pattern.matmul2_node, expected.matmul2_node);
    EXPECT_EQ(pattern.softmax_node, expected.softmax_node);
    EXPECT_EQ(pattern.add_node, expected.add_node);
    // EXPECT_EQ(pattern.past_key_param_node, expected.past_key_param_node);
    // EXPECT_EQ(pattern.past_value_param_node, expected.past_value_param_node);
    EXPECT_EQ(pattern.past_key_concat_node, nullptr);
    EXPECT_EQ(pattern.past_value_concat_node, nullptr);
}

TEST(SdpaPatternNodesTest, SingleCompletedSdpaReturnsExpectedNodeSet) {
    const auto built = build_sdpa_model(/*num_sdpa=*/1, /*miss_key_concat=*/false, /*miss_past_key_param=*/false);

    auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(built.model);

    ASSERT_TRUE(pattern.is_valid());
    expect_nodes_equal(pattern, built.expected.front());
}

TEST(SdpaPatternNodesTest, AttentionSinkDecompositionReturnsValidPattern) {
    const auto model = build_sdpa_model_with_attention_sink();

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_TRUE(pattern.is_valid());
    ASSERT_NE(pattern.attention_sink_node, nullptr);
    ASSERT_NE(pattern.softmax_slice_node, nullptr);
    EXPECT_EQ(pattern.attention_sink_node->get_friendly_name(), "sink.0");
    EXPECT_EQ(pattern.softmax_slice_node->get_friendly_name(), "remove_sink_probability.0");
}

TEST(SdpaPatternNodesTest, AttentionSinkSliceMustRemoveTrailingElement) {
    const auto model = build_sdpa_model_with_attention_sink(/*slice_begin=*/1, /*slice_end=*/10);

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_FALSE(pattern.is_valid());
}

TEST(SdpaPatternNodesTest, AttentionSinkSliceMustUseSoftmaxAxis) {
    const auto model = build_sdpa_model_with_attention_sink(/*slice_begin=*/0,
                                                            /*slice_end=*/9,
                                                            /*slice_step=*/1,
                                                            /*slice_axis=*/2);

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_FALSE(pattern.is_valid());
}

TEST(SdpaPatternNodesTest, AttentionSinkRejectsMatchingNonLastAxes) {
    using namespace ov;

    auto scores = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 64, 128});
    auto sink = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 1, 64, 128});
    auto concat = std::make_shared<op::v0::Concat>(OutputVector{scores, sink}, 1);
    auto softmax = std::make_shared<op::v8::Softmax>(concat, 1);
    auto slice = std::make_shared<op::v8::Slice>(softmax,
                                                 op::v0::Constant::create(element::i64, Shape{1}, {0}),
                                                 op::v0::Constant::create(element::i64, Shape{1}, {2}),
                                                 op::v0::Constant::create(element::i64, Shape{1}, {1}),
                                                 op::v0::Constant::create(element::i64, Shape{1}, {1}));

    EXPECT_FALSE(ov::npuw::util::is_valid_attention_sink_slice(concat, softmax, slice));
}

TEST(SdpaPatternNodesTest, AttentionSinkSliceMustPreserveAllScoreElements) {
    const auto model = build_sdpa_model_with_attention_sink(/*slice_begin=*/0, /*slice_end=*/8);

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_FALSE(pattern.is_valid());
}

TEST(SdpaPatternNodesTest, AttentionSinkSliceMustUseUnitStride) {
    const auto model = build_sdpa_model_with_attention_sink(/*slice_begin=*/0,
                                                            /*slice_end=*/10,
                                                            /*slice_step=*/2);

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_FALSE(pattern.is_valid());
}

TEST(SdpaPatternNodesTest, AttentionSinkRequiresProbabilitySlice) {
    const auto model = build_sdpa_model_with_attention_sink(/*slice_begin=*/0,
                                                            /*slice_end=*/9,
                                                            /*slice_step=*/1,
                                                            /*slice_axis=*/-1,
                                                            /*include_slice=*/false);

    const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);

    EXPECT_FALSE(pattern.is_valid());
}

TEST(SdpaPatternNodesTest, SingleModeReturnsFirstPatternWhenMultipleSdpasExist) {
    const auto built = build_sdpa_model(/*num_sdpa=*/2, /*miss_key_concat=*/false, /*miss_past_key_param=*/false);

    auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(built.model);

    ASSERT_TRUE(pattern.is_valid());
    expect_nodes_equal(pattern, built.expected.front());
}

TEST(SdpaPatternNodesTest, FindAllReturnsAllSdpaPatternsWithExactNodes) {
    const auto built = build_sdpa_model(/*num_sdpa=*/2, /*miss_key_concat=*/false, /*miss_past_key_param=*/false);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;

    ASSERT_EQ(patterns.size(), built.expected.size());
    ASSERT_EQ(patterns.size(), 2u);

    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_TRUE(patterns[i].is_valid()) << "Pattern at index " << i << " must be valid";
        expect_nodes_equal(patterns[i], expected[i]);
    }
}

TEST(SdpaPatternNodesTest, FindAllIgnoresPoisonSubgraphsInLargePrefillLikeModel) {
    const auto built = build_noisy_sdpa_model(/*num_sdpa=*/10,
                                              /*broken_idx=*/std::numeric_limits<size_t>::max(),
                                              /*poison_count=*/7);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;

    ASSERT_EQ(patterns.size(), expected.size());
    ASSERT_EQ(patterns.size(), 10u);

    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_TRUE(patterns[i].is_valid()) << "Pattern at index " << i << " must be valid";
        expect_nodes_equal(patterns[i], expected[i]);
    }
}

TEST(SdpaPatternNodesTest, FindAllSkipsBrokenSdpaAndFindsRemainingInLargePrefillLikeModel) {
    const auto built = build_noisy_sdpa_model(/*num_sdpa=*/10, /*broken_idx=*/4, /*poison_count=*/7);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;
    expected.erase(std::remove_if(expected.begin(),
                                  expected.end(),
                                  [](const auto& nodes) {
                                      return !nodes.is_valid();
                                  }),
                   expected.end());

    ASSERT_EQ(patterns.size(), 10u);

    auto valid_patterns = patterns;
    valid_patterns.erase(std::remove_if(valid_patterns.begin(),
                                        valid_patterns.end(),
                                        [](const auto& nodes) {
                                            return !nodes.is_valid();
                                        }),
                         valid_patterns.end());

    ASSERT_EQ(valid_patterns.size(), 9u);

    std::sort(valid_patterns.begin(), valid_patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < valid_patterns.size(); ++i) {
        ASSERT_TRUE(valid_patterns[i].is_valid()) << "Pattern at index " << i << " must be valid";
        expect_nodes_equal(valid_patterns[i], expected[i]);
    }
}

TEST(SdpaPatternNodesTest, FindAllHandlesConcatWrappedByReshape) {
    const auto built = build_sdpa_model_with_wrapped_concats(/*num_sdpa=*/3);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;

    ASSERT_EQ(patterns.size(), expected.size());
    ASSERT_EQ(patterns.size(), 3u);

    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_TRUE(patterns[i].is_valid()) << "Pattern at index " << i << " must be valid";
        expect_nodes_equal(patterns[i], expected[i]);
    }
}

TEST(SdpaPatternNodesTest, FindAllReturnsAllSdpaWhenNoConcatIsPresent) {
    const auto built = build_sdpa_model_without_concats(/*num_sdpa=*/4);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;

    ASSERT_EQ(patterns.size(), expected.size());
    ASSERT_EQ(patterns.size(), 4u);

    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_FALSE(patterns[i].is_valid())
            << "Pattern at index " << i << " is expected to be invalid without concats";
        expect_nodes_equal(patterns[i], expected[i]);
    }
}

TEST(SdpaPatternNodesTest, FindAllPopulatesBlockKvParamNodesAcrossAllLayers) {
    // Simulate post-SplitKVCacheIntoBlocks state: each SDPA layer has num_blocks
    // block parameters (e.g. past_key_values.0.key_block_0, key_block_1, ...).
    // find_all_sdpa_pattern_nodes must collect ALL block params from ALL layers
    // into past_key_param_nodes / past_value_param_nodes on every returned pattern.
    const size_t num_sdpa = 2;
    const size_t num_blocks = 3;
    const auto built = build_sdpa_model_with_block_kv_cache(num_sdpa, num_blocks);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    ASSERT_EQ(patterns.size(), num_sdpa);

    const size_t expected_param_count = num_sdpa * num_blocks;

    // Sort both by matmul1 name so the per-index comparison is stable.
    auto expected_sorted = built.expected;
    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected_sorted.begin(), expected_sorted.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_TRUE(patterns[i].is_valid()) << "Pattern " << i << " must be valid";
        expect_nodes_equal(patterns[i], expected_sorted[i]);

        // All patterns share the model-level KV param lists.
        EXPECT_EQ(patterns[i].past_key_param_nodes.size(), expected_param_count)
            << "Pattern " << i << " must collect all key block params across all layers (" << expected_param_count
            << " total)";
        EXPECT_EQ(patterns[i].past_value_param_nodes.size(), expected_param_count)
            << "Pattern " << i << " must collect all value block params across all layers (" << expected_param_count
            << " total)";

        // Each collected param must satisfy isPastKeyParam / isPastValueParam.
        for (const auto& node : patterns[i].past_key_param_nodes) {
            EXPECT_TRUE(ov::npuw::util::isPastKeyParam(node->get_friendly_name()))
                << "Collected key param '" << node->get_friendly_name() << "' must match isPastKeyParam (pattern " << i
                << ")";
        }
        for (const auto& node : patterns[i].past_value_param_nodes) {
            EXPECT_TRUE(ov::npuw::util::isPastValueParam(node->get_friendly_name()))
                << "Collected value param '" << node->get_friendly_name() << "' must match isPastValueParam (pattern "
                << i << ")";
        }
    }
}

TEST(SdpaPatternNodesTest, FindAllBlockKvCachePatternStructureIsValid) {
    // Verify that the Concat and SDPA nodes found by find_all_sdpa_pattern_nodes
    // match the expected graph structure in a block-based KV cache model.
    const size_t num_sdpa = 3;
    const size_t num_blocks = 4;
    const auto built = build_sdpa_model_with_block_kv_cache(num_sdpa, num_blocks);

    auto patterns = ov::npuw::util::find_all_sdpa_pattern_nodes(built.model);
    auto expected = built.expected;

    ASSERT_EQ(patterns.size(), num_sdpa);

    std::sort(patterns.begin(), patterns.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });
    std::sort(expected.begin(), expected.end(), [](const auto& lhs, const auto& rhs) {
        return sort_key(lhs) < sort_key(rhs);
    });

    for (size_t i = 0; i < patterns.size(); ++i) {
        ASSERT_TRUE(patterns[i].is_valid()) << "Pattern " << i << " must be valid";
        expect_nodes_equal(patterns[i], expected[i]);

        // The key Concat must have num_blocks+1 inputs (blocks + new token).
        const auto& kc = patterns[i].past_key_concat_node;
        ASSERT_NE(kc, nullptr);
        EXPECT_EQ(kc->get_input_size(), num_blocks + 1)
            << "Key Concat for pattern " << i << " must have " << (num_blocks + 1) << " inputs";

        const auto& vc = patterns[i].past_value_concat_node;
        ASSERT_NE(vc, nullptr);
        EXPECT_EQ(vc->get_input_size(), num_blocks + 1)
            << "Value Concat for pattern " << i << " must have " << (num_blocks + 1) << " inputs";
    }
}

}  // namespace

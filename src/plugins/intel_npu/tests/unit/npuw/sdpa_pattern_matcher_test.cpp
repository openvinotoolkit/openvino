// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/ops.hpp"
#include "partitioning/online/compiler.hpp"
#include "partitioning/patterns/sdpa.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

namespace {

::intel_npu::Config make_cfg(const ::intel_npu::Config::ConfigMap& cfg_map) {
    auto opt_desc = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*opt_desc);
    auto cfg = ::intel_npu::Config(opt_desc);
    cfg.update(cfg_map);
    return cfg;
}

// Counts how many groups have a specific isolation tag in the partitioning result.
size_t count_groups_with_tag(const ov::npuw::Ensemble& ens, const std::string& tag) {
    return std::count_if(ens.groups.begin(), ens.groups.end(), [&tag](const ov::npuw::Group& group) {
        return group.gettag() == tag;
    });
}

// Build a minimal model with decomposed SDPA pattern (no ScaledDotProductAttention op).
// Graph structure per layer:
//   past_key(f16) → Convert(f32) → Concat(new_key) → [opt:Unsqueeze→Broadcast→Reshape] → MatMul(query) → Add(mask) →
//   Softmax → MatMul(value_concat) → Transpose → Reshape → Result past_value(f16) → Convert(f32) → Concat(new_value) →
//   [opt:Unsqueeze→Broadcast→Reshape] →                                                          ↑
//
// Parameters:
//   num_layers: number of repeated attention layers
//   with_gqa: if true, add Unsqueeze → Broadcast → Reshape for GQA expansion
//   with_attention_sink: append sink scores before Softmax and remove them before V MatMul
//   transpose_key: explicitly transpose K before QK MatMul
//   scale_scores: apply scale after QK MatMul
std::shared_ptr<ov::Model> build_decomposed_sdpa_model(size_t num_layers = 1,
                                                       bool with_gqa = false,
                                                       size_t num_heads = 4,
                                                       size_t num_kv_heads = 4,
                                                       size_t head_dim = 16,
                                                       size_t query_len = 8,
                                                       size_t past_len = 8,
                                                       bool with_attention_sink = false,
                                                       bool transpose_key = false,
                                                       bool scale_scores = false,
                                                       int64_t sink_slice_begin = 0,
                                                       int64_t sink_slice_end = -1,
                                                       int64_t sink_slice_step = 1,
                                                       int64_t sink_slice_axis = -1,
                                                       bool include_sink_slice = true,
                                                       std::vector<int64_t> key_transpose_order = {0, 1, 3, 2},
                                                       std::optional<bool> matmul_transpose_b_override = std::nullopt) {
    using namespace ov;

    const size_t context_len = past_len + query_len;
    const Shape query_shape = {1, num_heads, query_len, head_dim};
    const Shape past_shape = {1, num_kv_heads, past_len, head_dim};
    const Shape new_token_shape = {1, num_kv_heads, query_len, head_dim};
    const Shape mask_shape = {1, 1, query_len, context_len};

    ParameterVector params;
    ResultVector results;

    for (size_t n = 0; n < num_layers; ++n) {
        const std::string idx = std::to_string(n);
        auto make_param = [&](const std::string& name, const Shape& shape, element::Type et = element::f16) {
            auto p = std::make_shared<op::v0::Parameter>(et, shape);
            p->set_friendly_name(name);
            p->output(0).get_tensor().set_names({name});
            params.push_back(p);
            return p;
        };

        auto query = make_param("query." + idx, query_shape, element::f32);
        auto past_key = make_param("past_key_values." + idx + ".key", past_shape);
        auto past_value = make_param("past_key_values." + idx + ".value", past_shape);
        auto new_key = make_param("new_key." + idx, new_token_shape, element::f32);
        auto new_value = make_param("new_value." + idx, new_token_shape, element::f32);
        auto mask = make_param("mask." + idx, mask_shape, element::f32);
        std::shared_ptr<op::v0::Parameter> attention_sink;
        if (with_attention_sink) {
            attention_sink = make_param("attention_sink." + idx, Shape{1, num_heads, 1, 1}, element::f32);
        }

        // Convert(f16 → f32) before Concat — this is what PPP inserts and the pattern matches
        auto cvt_key = std::make_shared<op::v0::Convert>(past_key, element::f32);
        cvt_key->set_friendly_name("convert_key." + idx);
        auto cvt_value = std::make_shared<op::v0::Convert>(past_value, element::f32);
        cvt_value->set_friendly_name("convert_value." + idx);

        auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{cvt_key, new_key}, 2);
        key_concat->set_friendly_name("concat_key." + idx);
        OutputVector value_inputs{cvt_value, new_value};
        if (with_attention_sink && !include_sink_slice) {
            value_inputs.push_back(make_param("sink_value." + idx, Shape{1, num_kv_heads, 1, head_dim}, element::f32));
        }
        auto value_concat = std::make_shared<op::v0::Concat>(value_inputs, 2);
        value_concat->set_friendly_name("concat_value." + idx);

        Output<Node> key_for_matmul = key_concat->output(0);
        Output<Node> value_for_matmul = value_concat->output(0);

        // GQA expansion: Unsqueeze → Broadcast → Reshape
        if (with_gqa && num_kv_heads < num_heads) {
            const size_t groups = num_heads / num_kv_heads;
            auto expand_gqa = [&](Output<Node> input, const std::string& kv) -> Output<Node> {
                auto unsq =
                    std::make_shared<op::v0::Unsqueeze>(input, op::v0::Constant::create(element::i64, Shape{1}, {2}));
                unsq->set_friendly_name("unsqueeze_" + kv + "." + idx);

                auto bcast = std::make_shared<op::v3::Broadcast>(
                    unsq,
                    op::v0::Constant::create(element::i64,
                                             Shape{5},
                                             std::vector<int64_t>{1,
                                                                  static_cast<int64_t>(num_kv_heads),
                                                                  static_cast<int64_t>(groups),
                                                                  static_cast<int64_t>(context_len),
                                                                  static_cast<int64_t>(head_dim)}));
                bcast->set_friendly_name("broadcast_" + kv + "." + idx);

                auto rshp = std::make_shared<op::v1::Reshape>(
                    bcast,
                    op::v0::Constant::create(element::i64,
                                             Shape{4},
                                             std::vector<int64_t>{1,
                                                                  static_cast<int64_t>(num_heads),
                                                                  static_cast<int64_t>(context_len),
                                                                  static_cast<int64_t>(head_dim)}),
                    false);
                rshp->set_friendly_name("reshape_" + kv + "." + idx);
                return rshp->output(0);
            };
            key_for_matmul = expand_gqa(key_concat->output(0), "key");
            value_for_matmul = expand_gqa(value_concat->output(0), "value");
        }

        if (transpose_key) {
            auto key_transpose = std::make_shared<op::v1::Transpose>(
                key_for_matmul,
                op::v0::Constant::create(element::i64, Shape{4}, key_transpose_order));
            key_transpose->set_friendly_name("transpose_key." + idx);
            key_for_matmul = key_transpose;
        }

        // Q @ K^T → Add(mask) → Softmax → @ V → Transpose → Reshape
        const auto transpose_b = matmul_transpose_b_override.value_or(!transpose_key);
        auto qk = std::make_shared<op::v0::MatMul>(query, key_for_matmul, false, transpose_b);
        qk->set_friendly_name("matmul_qk." + idx);

        Output<Node> scores = qk;
        if (scale_scores) {
            auto scale = op::v0::Constant::create(element::f32, Shape{}, {0.125f});
            scores = std::make_shared<op::v1::Multiply>(scores, scale);
        }

        auto add = std::make_shared<op::v1::Add>(scores, mask);
        add->set_friendly_name("add_mask." + idx);

        Output<Node> softmax_input = add;
        if (attention_sink) {
            auto sink_shape = op::v0::Constant::create(
                element::i64,
                Shape{4},
                std::vector<int64_t>{1, static_cast<int64_t>(num_heads), static_cast<int64_t>(query_len), 1});
            auto sink_broadcast = std::make_shared<op::v1::Broadcast>(attention_sink, sink_shape);
            softmax_input = std::make_shared<op::v0::Concat>(OutputVector{add, sink_broadcast}, -1);
        }

        auto softmax = std::make_shared<op::v8::Softmax>(softmax_input, -1);
        softmax->set_friendly_name("softmax." + idx);

        Output<Node> probabilities = softmax;
        if (attention_sink && include_sink_slice) {
            const auto slice_end = sink_slice_end < 0 ? static_cast<int64_t>(context_len) : sink_slice_end;
            probabilities =
                std::make_shared<op::v8::Slice>(softmax,
                                                op::v0::Constant::create(element::i64, Shape{1}, {sink_slice_begin}),
                                                op::v0::Constant::create(element::i64, Shape{1}, {slice_end}),
                                                op::v0::Constant::create(element::i64, Shape{1}, {sink_slice_step}),
                                                op::v0::Constant::create(element::i64, Shape{1}, {sink_slice_axis}));
        }

        auto sv = std::make_shared<op::v0::MatMul>(probabilities, value_for_matmul);
        sv->set_friendly_name("matmul_sv." + idx);

        auto transpose = std::make_shared<op::v1::Transpose>(
            sv,
            op::v0::Constant::create(element::i64, Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));
        transpose->set_friendly_name("transpose." + idx);

        auto reshape = std::make_shared<op::v1::Reshape>(
            transpose,
            op::v0::Constant::create(
                element::i64,
                Shape{3},
                std::vector<int64_t>{1, static_cast<int64_t>(query_len), static_cast<int64_t>(num_heads * head_dim)}),
            false);
        reshape->set_friendly_name("reshape." + idx);

        auto make_result = [&](const Output<Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            results.push_back(r);
        };
        make_result(key_concat->output(0), "present." + idx + ".key");
        make_result(value_concat->output(0), "present." + idx + ".value");
        make_result(reshape->output(0), "attn_out." + idx);
    }

    auto model = std::make_shared<Model>(results, params, "decomposed_sdpa_model");
    model->validate_nodes_and_infer_types();
    return model;
}

// Build a model with decomposed SDPA pattern where past KV inputs have dynamic
// dequantization nodes (Subtract + Multiply) between Convert and Concat.
// This is what ConvertKVCacheToPrecision(i8) produces:
//   past_key(i8) → Convert(f32) → Subtract(Convert(zp_param)) → Multiply(scale_param) → Concat → ...
std::shared_ptr<ov::Model> build_decomposed_sdpa_dq_model(size_t num_layers = 1,
                                                          size_t num_heads = 4,
                                                          size_t head_dim = 16,
                                                          size_t query_len = 8,
                                                          size_t past_len = 8) {
    using namespace ov;

    const size_t context_len = past_len + query_len;
    const Shape query_shape = {1, num_heads, query_len, head_dim};
    const Shape past_shape = {1, num_heads, past_len, head_dim};
    const Shape new_token_shape = {1, num_heads, query_len, head_dim};
    const Shape mask_shape = {1, 1, query_len, context_len};
    // Scale/zp shapes: head_dim axis set to 1 (per-token quantization)
    const Shape key_scale_shape = {1, num_heads, past_len, 1};
    const Shape value_scale_shape = {1, num_heads, 1, head_dim};  // value reduces along dim 2

    ParameterVector params;
    ResultVector results;

    for (size_t n = 0; n < num_layers; ++n) {
        const std::string idx = std::to_string(n);
        auto query = ov::test::utils::make_param(element::f32, query_shape, "query." + idx);
        auto past_key = ov::test::utils::make_param(element::i8, past_shape, "past_key_values." + idx + ".key");
        auto past_value = ov::test::utils::make_param(element::i8, past_shape, "past_key_values." + idx + ".value");
        auto new_key = ov::test::utils::make_param(element::f32, new_token_shape, "new_key." + idx);
        auto new_value = ov::test::utils::make_param(element::f32, new_token_shape, "new_value." + idx);
        auto mask = ov::test::utils::make_param(element::f32, mask_shape, "mask." + idx);

        // DQ scale and zp parameters
        auto key_scale = ov::test::utils::make_param(element::f32, key_scale_shape,
                                                       "DynamicQuantize/" + idx + "/past_key_values/key/scale");
        auto key_zp =
            ov::test::utils::make_param(element::i8, key_scale_shape, "DynamicQuantize/" + idx + "/past_key_values/key/zp");
        auto value_scale = ov::test::utils::make_param(element::f32, value_scale_shape,
                                                         "DynamicQuantize/" + idx + "/past_key_values/value/scale");
        params.insert(params.end(), {query, past_key, past_value, new_key, new_value, mask, key_scale, key_zp, value_scale});

        // Past key path: Convert(i8→f32) → Subtract(Convert(zp)) → Multiply(scale) → Concat
        auto cvt_key = std::make_shared<op::v0::Convert>(past_key, element::f32);
        cvt_key->set_friendly_name("convert_key." + idx);

        auto cvt_key_zp = std::make_shared<op::v0::Convert>(key_zp, element::f32);
        cvt_key_zp->set_friendly_name("convert_key_zp." + idx);

        auto key_sub = std::make_shared<op::v1::Subtract>(cvt_key, cvt_key_zp);
        key_sub->set_friendly_name("subtract_key." + idx);

        auto key_mul = std::make_shared<op::v1::Multiply>(key_sub, key_scale);
        key_mul->set_friendly_name("multiply_key." + idx);

        auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{key_mul, new_key}, 2);
        key_concat->set_friendly_name("concat_key." + idx);

        // Past value path: Convert(i8→f32) → Multiply(scale) → Concat (symmetric, no zp)
        auto cvt_value = std::make_shared<op::v0::Convert>(past_value, element::f32);
        cvt_value->set_friendly_name("convert_value." + idx);

        auto value_mul = std::make_shared<op::v1::Multiply>(cvt_value, value_scale);
        value_mul->set_friendly_name("multiply_value." + idx);

        auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{value_mul, new_value}, 2);
        value_concat->set_friendly_name("concat_value." + idx);

        // Q @ K^T → Add(mask) → Softmax → @ V → Transpose → Reshape
        auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
        qk->set_friendly_name("matmul_qk." + idx);

        auto add = std::make_shared<op::v1::Add>(qk, mask);
        add->set_friendly_name("add_mask." + idx);

        auto softmax = std::make_shared<op::v8::Softmax>(add, -1);
        softmax->set_friendly_name("softmax." + idx);

        auto sv = std::make_shared<op::v0::MatMul>(softmax, value_concat);
        sv->set_friendly_name("matmul_sv." + idx);

        auto transpose = std::make_shared<op::v1::Transpose>(
            sv, op::v0::Constant::create(element::i64, Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));
        transpose->set_friendly_name("transpose." + idx);

        auto reshape = std::make_shared<op::v1::Reshape>(
            transpose,
            op::v0::Constant::create(element::i64, Shape{3},
                                     std::vector<int64_t>{1, static_cast<int64_t>(query_len),
                                                          static_cast<int64_t>(num_heads * head_dim)}),
            false);
        reshape->set_friendly_name("reshape." + idx);

        auto make_result = [&](const Output<Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            results.push_back(r);
        };
        make_result(key_concat->output(0), "present." + idx + ".key");
        make_result(value_concat->output(0), "present." + idx + ".value");
        make_result(reshape->output(0), "attn_out." + idx);
    }

    auto model = std::make_shared<Model>(results, params, "decomposed_sdpa_dq_model");
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace

// --- SDPADecomposed matcher tests ---

TEST(SDPAPatternMatcherTest, SDPADecomposedMatchesSingleLayerModel) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_GE(count_groups_with_tag(ens, "attn"), 1u)
        << "SDPADecomposed pattern should match the decomposed attention subgraph";
}

TEST(SDPAPatternMatcherTest, SDPADecomposedMatchesPretransposedRegularKeyCache) {
    auto model = build_decomposed_sdpa_model(1, false, 4, 4, 32, 8, 8);
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name == "past_key_values.0.key" || name == "new_key.0") {
            auto shape = parameter->get_shape();
            std::swap(shape[2], shape[3]);
            parameter->set_partial_shape(shape);
        }
    }
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "concat_key.0") {
            ov::as_type_ptr<ov::op::v0::Concat>(node)->set_axis(3);
        } else if (node->get_friendly_name() == "matmul_qk.0") {
            ov::as_type_ptr<ov::op::v0::MatMul>(node)->set_transpose_b(false);
        }
    }
    model->validate_nodes_and_infer_types();

    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_GE(count_groups_with_tag(ensemble, "attn"), 1u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedMatchesMultiLayerModel) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/4);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    const auto attn_count = count_groups_with_tag(ens, "attn");
    EXPECT_GE(attn_count, 4u) << "SDPADecomposed should match all 4 attention layers, got " << attn_count;
}

TEST(SDPAPatternMatcherTest, SDPADecomposedMatchesAttentionSinkModel) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1,
                                             /*with_gqa=*/true,
                                             /*num_heads=*/4,
                                             /*num_kv_heads=*/2,
                                             /*head_dim=*/16,
                                             /*query_len=*/8,
                                             /*past_len=*/8,
                                             /*with_attention_sink=*/true);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_GE(count_groups_with_tag(ens, "attn"), 1u) << "SDPADecomposed should match the attention-sink subgraph";
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsCoreAttentionSinkDecomposition) {
    auto model = build_decomposed_sdpa_model(1, true, 4, 2, 16, 8, 8, true);
    std::shared_ptr<ov::op::v0::MatMul> query_key;
    std::shared_ptr<ov::op::v0::MatMul> probabilities_value;
    std::shared_ptr<ov::op::v1::Add> masked_scores;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "matmul_qk.0") {
            query_key = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        } else if (node->get_friendly_name() == "matmul_sv.0") {
            probabilities_value = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        } else if (node->get_friendly_name() == "add_mask.0") {
            masked_scores = ov::as_type_ptr<ov::op::v1::Add>(node);
        }
    }
    ASSERT_NE(query_key, nullptr);
    ASSERT_NE(probabilities_value, nullptr);
    ASSERT_NE(masked_scores, nullptr);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.25f});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query_key->input_value(0),
                                                                         query_key->input_value(1),
                                                                         probabilities_value->input_value(1),
                                                                         masked_scores->input_value(1),
                                                                         scale,
                                                                         model->get_parameters().back(),
                                                                         false);
    {
        ov::pass::ScaledDotProductAttentionDecomposition decomposition;
        ov::replace_node(probabilities_value, decomposition.decompose(sdpa));
    }
    query_key.reset();
    probabilities_value.reset();
    masked_scores.reset();
    sdpa.reset();
    model->validate_nodes_and_infer_types();
    const auto nodes = model->get_ops();
    ASSERT_TRUE(std::any_of(nodes.begin(), nodes.end(), [](const auto& node) {
        return ov::is_type<ov::op::v1::Transpose>(node) &&
               !ov::is_type<ov::op::v0::Constant>(node->get_input_node_shared_ptr(1));
    }));

    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_EQ(count_groups_with_tag(ensemble, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsPostQKScale) {
    auto model = build_decomposed_sdpa_model(1, true, 4, 2, 16, 8, 8, true, false, true);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_EQ(count_groups_with_tag(ensemble, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsExplicitKeyTranspose) {
    auto model = build_decomposed_sdpa_model(1, true, 4, 2, 16, 8, 8, true, true, false);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_EQ(count_groups_with_tag(ensemble, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsSharedKeyExpansion) {
    auto model = build_decomposed_sdpa_model(1, true, 4, 2);
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "reshape_key.0") {
            auto shared_key = std::make_shared<ov::op::v0::Relu>(node);
            model->add_results({std::make_shared<ov::op::v0::Result>(shared_key)});
            break;
        }
    }
    model->validate_nodes_and_infer_types();
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_EQ(count_groups_with_tag(ensemble, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsAttentionSinkWithoutSlice) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1,
                                             /*with_gqa=*/false,
                                             /*num_heads=*/4,
                                             /*num_kv_heads=*/4,
                                             /*head_dim=*/16,
                                             /*query_len=*/8,
                                             /*past_len=*/8,
                                             /*with_attention_sink=*/true,
                                             /*transpose_key=*/false,
                                             /*scale_scores=*/false,
                                             /*sink_slice_begin=*/0,
                                             /*sink_slice_end=*/-1,
                                             /*sink_slice_step=*/1,
                                             /*sink_slice_axis=*/-1,
                                             /*include_sink_slice=*/false);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u)
        << "SDPADecomposed should reject an attention sink without probability removal";
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsSinkOnNonLastAxis) {
    auto model = build_decomposed_sdpa_model(1, false, 2, 2, 16, 64, 64, true);
    std::shared_ptr<ov::Node> softmax;
    std::shared_ptr<ov::Node> value_matmul;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "softmax.0") {
            softmax = node;
        } else if (node->get_friendly_name() == "matmul_sv.0") {
            value_matmul = node;
        }
    }
    ASSERT_TRUE(softmax);
    ASSERT_TRUE(value_matmul);
    auto scores = softmax->get_input_node_shared_ptr(0)->input_value(0);
    auto old_sink = model->get_parameters().back();
    auto sink = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 64, 128});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{scores, sink}, 1);
    auto head_softmax = std::make_shared<ov::op::v8::Softmax>(concat, 1);
    auto slice = std::make_shared<ov::op::v8::Slice>(head_softmax,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    value_matmul->input(0).replace_source_output(slice);
    model->remove_parameter(old_sink);
    model->add_parameters({sink});
    softmax.reset();
    old_sink.reset();
    model->validate_nodes_and_infer_types();

    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ensemble = ov::npuw::online::buildPartitioning(model, cfg);
    EXPECT_EQ(count_groups_with_tag(ensemble, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsNonCanonicalKeyTranspose) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1,
                                             /*with_gqa=*/false,
                                             /*num_heads=*/4,
                                             /*num_kv_heads=*/4,
                                             /*head_dim=*/16,
                                             /*query_len=*/8,
                                             /*past_len=*/8,
                                             /*with_attention_sink=*/false,
                                             /*transpose_key=*/true,
                                             /*scale_scores=*/false,
                                             /*sink_slice_begin=*/0,
                                             /*sink_slice_end=*/-1,
                                             /*sink_slice_step=*/1,
                                             /*sink_slice_axis=*/-1,
                                             /*include_sink_slice=*/true,
                                             /*key_transpose_order=*/{0, 1, 2, 3});
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsUnexpectedMatMulTransposeB) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1,
                                             /*with_gqa=*/false,
                                             /*num_heads=*/4,
                                             /*num_kv_heads=*/4,
                                             /*head_dim=*/16,
                                             /*query_len=*/8,
                                             /*past_len=*/8,
                                             /*with_attention_sink=*/false,
                                             /*transpose_key=*/true,
                                             /*scale_scores=*/false,
                                             /*sink_slice_begin=*/0,
                                             /*sink_slice_end=*/-1,
                                             /*sink_slice_step=*/1,
                                             /*sink_slice_axis=*/-1,
                                             /*include_sink_slice=*/true,
                                             /*key_transpose_order=*/{0, 1, 3, 2},
                                             /*matmul_transpose_b_override=*/true);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedRejectsSinkWithMissingKeyTranspose) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1,
                                             /*with_gqa=*/false,
                                             /*num_heads=*/4,
                                             /*num_kv_heads=*/4,
                                             /*head_dim=*/16,
                                             /*query_len=*/8,
                                             /*past_len=*/8,
                                             /*with_attention_sink=*/true,
                                             /*transpose_key=*/false,
                                             /*scale_scores=*/false,
                                             /*sink_slice_begin=*/0,
                                             /*sink_slice_end=*/-1,
                                             /*sink_slice_step=*/1,
                                             /*sink_slice_axis=*/-1,
                                             /*include_sink_slice=*/true,
                                             /*key_transpose_order=*/{0, 1, 3, 2},
                                             /*matmul_transpose_b_override=*/false);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u);
}

TEST(SDPAPatternMatcherTest, SDPADecomposedDoesNotMatchDQModel) {
    // The existing SDPADecomposed pattern expects Convert → Concat.
    // After i8 DQ, the chain is Convert → Subtract → Multiply → Concat — no match expected.
    auto model = build_decomposed_sdpa_dq_model(/*num_layers=*/1);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPADecomposed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u)
        << "SDPADecomposed should NOT match i8 DQ model (Convert → Subtract → Multiply → Concat)";
}

// --- SDPACompressed matcher tests ---

TEST(SDPAPatternMatcherTest, SDPACompressedMatchesSingleLayerDQModel) {
    auto model = build_decomposed_sdpa_dq_model(/*num_layers=*/1);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPACompressed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_GE(count_groups_with_tag(ens, "attn"), 1u)
        << "SDPACompressed pattern should match the i8 DQ attention subgraph";
}

TEST(SDPAPatternMatcherTest, SDPACompressedMatchesMultiLayerDQModel) {
    auto model = build_decomposed_sdpa_dq_model(/*num_layers=*/4);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPACompressed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    const auto attn_count = count_groups_with_tag(ens, "attn");
    EXPECT_GE(attn_count, 4u) << "SDPACompressed should match all 4 DQ attention layers, got " << attn_count;
}

TEST(SDPAPatternMatcherTest, SDPACompressedDoesNotMatchNonDQModel) {
    // SDPACompressed should not match a non-DQ model (Convert → Concat without Subtract/Multiply)
    auto model = build_decomposed_sdpa_model(/*num_layers=*/1);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPACompressed/attn"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_EQ(count_groups_with_tag(ens, "attn"), 0u)
        << "SDPACompressed should NOT match non-DQ model";
}

// --- ATTN preset test (boxed: runs all SDPA matchers via the ATTN preset) ---

TEST(SDPAPatternMatcherTest, ATTNPresetMatchesDecomposedModel) {
    auto model = build_decomposed_sdpa_model(/*num_layers=*/2);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "ATTN"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_GE(count_groups_with_tag(ens, "attn"), 2u)
        << "ATTN preset should match decomposed SDPA model via SDPADecomposed pattern";
}

TEST(SDPAPatternMatcherTest, ATTNPresetMatchesDQModel) {
    auto model = build_decomposed_sdpa_dq_model(/*num_layers=*/2);
    auto cfg = make_cfg({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "ATTN"}});
    auto ens = ov::npuw::online::buildPartitioning(model, cfg);

    EXPECT_GE(count_groups_with_tag(ens, "attn"), 2u)
        << "ATTN preset should match DQ SDPA model via SDPACompressed pattern";
}

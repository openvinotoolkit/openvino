// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/group_query_attention_decomposition.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/stateless_kv.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

namespace ov::test::intel_gpu {
namespace {

using QuantType = ov::op::internal::GroupQueryAttentionQuantType;
using QKOutput = ov::op::internal::GroupQueryAttentionQKOutput;

constexpr int64_t num_heads = 2;
constexpr int64_t kv_num_heads = 1;
constexpr int64_t head_size = 16;

// Positional order of the trailing ctor arguments, confirmed empirically:
// passing true into slot 10 raised
//     "sliding_window_cache requires local_window_size >= 1, got -1"
// which pins slot 10 to sliding_window_cache, and therefore slot 11 to
// smooth_softmax. Slot 12 is causal (exercised by the control test).
struct GQAConfig {
    float scale = 0.0f;   // 0.0f == "use 1/sqrt(head_size)"
    bool flag_a = false;  // do_rotary
    bool flag_b = false;  // rotary_interleaved
    int64_t kv_cache_bit_width = 0;
    QuantType kv_quant = QuantType::NONE;
    QuantType out_quant = QuantType::NONE;
    ov::element::Type cache_type = ov::element::i8;
    int64_t local_window_size = -1;  // >= 1 enables sliding window attention
    bool static_past_cache = false;
    bool transpose_v = false;
    bool supports_immad = true;
    bool sliding_window_cache = false;
    bool smooth_softmax = false;  // adds an extra logit -> sink branch
    bool attention_bias = false;
    bool head_sink = false;
    bool causal = true;
    float softcap = 0.0f;  // > 0 enables logit soft-capping
    QKOutput qk_output = QKOutput::NONE;
    ov::PartialShape key_scale_shape{1};
    ov::PartialShape value_scale_shape{1};
    ov::element::Type scale_type = ov::element::f32;
    std::optional<float> const_scale_value = std::nullopt;
    // Right-padded query chunk (ONNX query_seqlens, input 16): when set, query/key/value get sequence_length
    // rows (S > 1) and a query_seqlens Parameter is wired in, exercising the StatelessKV cur_len path.
    bool query_seqlens = false;
    int64_t sequence_length = 1;
    bool present_key_slice = false;                    // routes present key through a Slice before its Result
    bool present_value_nonzero_consumer_port = false;  // present_value feeds its consumer's input port 1, not 0
};

std::shared_ptr<ov::Model> make_gqa_model(const GQAConfig& cfg) {
    const auto f32 = ov::element::f32;
    const auto past_len = cfg.static_past_cache ? ov::Dimension{128} : ov::Dimension::dynamic();

    auto query = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, num_heads, cfg.sequence_length, head_size});
    auto key = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, kv_num_heads, cfg.sequence_length, head_size});
    auto value = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, kv_num_heads, cfg.sequence_length, head_size});
    const auto cache_type = cfg.kv_cache_bit_width ? cfg.cache_type : f32;
    const auto cache_head_size = cfg.kv_cache_bit_width == 4 ? head_size / 2 : head_size;
    auto past_key = std::make_shared<ov::op::v0::Parameter>(cache_type, ov::PartialShape{1, kv_num_heads, past_len, cache_head_size});
    const auto past_value_shape =
        cfg.transpose_v ? ov::PartialShape{1, kv_num_heads, cache_head_size, past_len} : ov::PartialShape{1, kv_num_heads, past_len, cache_head_size};
    auto past_value = std::make_shared<ov::op::v0::Parameter>(cache_type, past_value_shape);
    ov::Output<ov::Node> gqa_past_value = past_value->output(0);
    if (cfg.transpose_v) {
        const auto value_transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
        gqa_past_value = std::make_shared<ov::op::v1::Transpose>(gqa_past_value, value_transpose_order);
    }
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});

    // query_seqlens (input 16) is appended only when wired, matching the ONNX FE: models without it keep a
    // 16-input op instead of a 17-input op with an empty placeholder at 16.
    ov::OutputVector inputs(cfg.query_seqlens ? 17 : 16);
    inputs[0] = query;
    inputs[1] = key;
    inputs[2] = value;
    inputs[3] = past_key;
    inputs[4] = gqa_past_value;
    inputs[5] = seqlens_k;
    inputs[6] = total_sequence_length;
    for (size_t i = 7; i <= 15; ++i) {
        inputs[i] = ov::op::v0::Constant::create(f32, ov::Shape{0}, {});
    }
    ov::ParameterVector parameters{query, key, value, past_key, past_value, seqlens_k, total_sequence_length};

    if (cfg.query_seqlens) {
        auto query_seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        inputs[16] = query_seqlens;
        parameters.push_back(query_seqlens);
    }

    if (cfg.attention_bias) {
        auto attention_bias = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, 1, 1, past_len});
        inputs[10] = attention_bias;
        parameters.push_back(attention_bias);
    }
    if (cfg.head_sink) {
        auto head_sink = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{num_heads});
        inputs[11] = head_sink;
        parameters.push_back(head_sink);
    }
    if (cfg.kv_cache_bit_width) {
        if (cfg.const_scale_value) {
            inputs[12] = ov::op::v0::Constant::create(cfg.scale_type, cfg.key_scale_shape.to_shape(), {*cfg.const_scale_value});
            inputs[13] = ov::op::v0::Constant::create(cfg.scale_type, cfg.value_scale_shape.to_shape(), {*cfg.const_scale_value});
        } else {
            auto key_scale = std::make_shared<ov::op::v0::Parameter>(cfg.scale_type, cfg.key_scale_shape);
            auto value_scale = std::make_shared<ov::op::v0::Parameter>(cfg.scale_type, cfg.value_scale_shape);
            inputs[12] = key_scale;
            inputs[13] = value_scale;
            parameters.push_back(key_scale);
            parameters.push_back(value_scale);
        }
    }

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                       num_heads,
                                                                       kv_num_heads,
                                                                       cfg.scale,
                                                                       cfg.flag_a,
                                                                       cfg.flag_b,
                                                                       cfg.kv_cache_bit_width,
                                                                       cfg.kv_quant,
                                                                       cfg.out_quant,
                                                                       cfg.local_window_size,
                                                                       cfg.sliding_window_cache,
                                                                       cfg.smooth_softmax,
                                                                       cfg.causal,
                                                                       cfg.softcap,
                                                                       1e-6f,
                                                                       cfg.qk_output);

    ov::ResultVector results;
    for (size_t output_idx = 0; output_idx < gqa->get_output_size(); ++output_idx) {
        auto output = gqa->output(output_idx);
        if (cfg.transpose_v && output_idx == 2) {
            const auto value_transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
            output = std::make_shared<ov::op::v1::Transpose>(output, value_transpose_order);
        }
        if (cfg.present_value_nonzero_consumer_port && output_idx == 2) {
            const auto zero = ov::op::v0::Constant::create(output.get_element_type(), ov::Shape{1}, {0});
            output = std::make_shared<ov::op::v1::Add>(zero, output);  // present_value lands at input port 1
        }
        if (cfg.present_key_slice && output_idx == 1) {
            const auto starts = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
            const auto stops = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
            const auto steps = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
            const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
            output = std::make_shared<ov::op::v8::Slice>(output, starts, stops, steps, axes);
        }
        results.push_back(std::make_shared<ov::op::v0::Result>(output));
    }
    return std::make_shared<ov::Model>(results, parameters);
}

std::shared_ptr<ov::Model> decompose_gqa_model(const GQAConfig& cfg) {
    auto model = make_gqa_model(cfg);
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::GroupQueryAttentionDecomposition>(cfg.supports_immad);
    manager.run_passes(model);
    return model;
}

std::shared_ptr<ov::intel_gpu::op::SDPA> get_decomposed_sdpa(const std::shared_ptr<ov::Model>& model) {
    EXPECT_EQ(count_ops_of_type<ov::op::internal::GroupQueryAttention>(model), 0u);
    EXPECT_EQ(count_ops_of_type<ov::intel_gpu::op::SDPA>(model), 1u);
    const auto output_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(model->output(0).get_node()->input_value(0).get_node_shared_ptr());
    if (!output_reshape) {
        ADD_FAILURE() << "output(0) does not come from Reshape";
        return nullptr;
    }
    const auto output_transpose = ov::as_type_ptr<ov::op::v1::Transpose>(output_reshape->input_value(0).get_node_shared_ptr());
    if (!output_transpose) {
        ADD_FAILURE() << "output(0) Reshape does not come from Transpose";
        return nullptr;
    }
    auto sdpa_source = output_transpose->input_value(0).get_node_shared_ptr();
    if (const auto zero_guard = ov::as_type_ptr<ov::op::v1::Select>(sdpa_source)) {
        sdpa_source = zero_guard->input_value(1).get_node_shared_ptr();
    }
    const auto result = ov::as_type_ptr<ov::intel_gpu::op::SDPA>(sdpa_source);
    if (!result) {
        ADD_FAILURE() << "output(0) Transpose does not come from SDPA";
        return nullptr;
    }
    for (size_t input_index = 1; input_index <= 2; ++input_index) {
        const auto& kv_shape = result->input_value(input_index).get_partial_shape();
        if (kv_shape.rank().is_dynamic() || kv_shape.rank().get_length() < 2) {
            ADD_FAILURE() << "SDPA input " << input_index << " does not have a static rank >= 2";
            continue;
        }
        EXPECT_EQ(kv_shape[1], ov::Dimension(kv_num_heads)) << "SDPA input " << input_index << " has broadcasted KV heads";
    }
    return result;
}

std::shared_ptr<ov::intel_gpu::op::SDPA> decompose_and_get_sdpa(const GQAConfig& cfg) {
    return get_decomposed_sdpa(decompose_gqa_model(cfg));
}

// A causal SDPA with a scale holds a scalar zero in the positional mask slot instead of a mask subgraph.
void expect_scalar_zero_mask(const ov::Output<ov::Node>& slot) {
    const auto mask = ov::as_type_ptr<ov::op::v0::Constant>(slot.get_node_shared_ptr());
    ASSERT_NE(mask, nullptr) << "mask slot holds " << slot.get_node()->get_type_name() << ", not a scalar constant";
    EXPECT_EQ(mask->get_shape(), ov::Shape{});
    EXPECT_EQ(mask->cast_vector<float>(), std::vector<float>{0.0f});
}

void expect_stateless_kv_cache_connections(const GQAConfig& cfg, const std::shared_ptr<ov::Model>& model, bool expect_restored_v_layout = false) {
    const auto parameters = model->get_parameters();
    const bool need_qk_output = cfg.qk_output != QKOutput::NONE;
    EXPECT_EQ(parameters[3]->get_partial_shape().is_static(), cfg.static_past_cache);

    EXPECT_EQ(count_ops_of_type<ov::op::internal::GroupQueryAttention>(model), 0u);
    ASSERT_EQ(count_ops_of_type<ov::intel_gpu::op::StatelessKV>(model), 2u);

    std::shared_ptr<ov::intel_gpu::op::SDPA> sdpa;
    if (need_qk_output) {
        EXPECT_EQ(count_ops_of_type<ov::intel_gpu::op::SDPA>(model), 0u);
        ASSERT_EQ(model->get_output_size(), 4u);
    } else {
        sdpa = get_decomposed_sdpa(model);
        ASSERT_NE(sdpa, nullptr);
    }

    const auto present_key_source = model->output(1).get_node()->input_value(0);
    const auto key = ov::as_type_ptr<ov::intel_gpu::op::StatelessKV>(present_key_source.get_node_shared_ptr());
    ASSERT_NE(key, nullptr);
    ASSERT_EQ(present_key_source, key->output(0));

    const bool fused_transpose_v = cfg.transpose_v && !need_qk_output;
    auto present_value_source = model->output(2).get_node()->input_value(0);
    if (cfg.transpose_v && !fused_transpose_v) {
        // Unfused: the output Transpose is kept, so the cache feeds it.
        const auto output_transpose = ov::as_type_ptr<ov::op::v1::Transpose>(present_value_source.get_node_shared_ptr());
        ASSERT_NE(output_transpose, nullptr);
        const auto output_transpose_order = ov::as_type_ptr<ov::op::v0::Constant>(output_transpose->input_value(1).get_node_shared_ptr());
        ASSERT_NE(output_transpose_order, nullptr);
        EXPECT_THAT(output_transpose_order->cast_vector<int64_t>(), ::testing::ElementsAre(0, 1, 3, 2));
        present_value_source = output_transpose->input_value(0);
    }
    const auto value = ov::as_type_ptr<ov::intel_gpu::op::StatelessKV>(present_value_source.get_node_shared_ptr());
    ASSERT_NE(value, nullptr);
    ASSERT_EQ(present_value_source, value->output(0));
    ASSERT_NE(key, value);

    const bool fixed_capacity = cfg.static_past_cache && !cfg.query_seqlens && !cfg.sliding_window_cache;
    const auto expected_growth = fixed_capacity ? ov::intel_gpu::op::StatelessKV::GrowthBehavior::FIXED : ov::intel_gpu::op::StatelessKV::GrowthBehavior::ONNX;
    for (const auto& stateless_kv : {key, value}) {
        EXPECT_EQ(stateless_kv->get_growth_behavior(), expected_growth);
        EXPECT_EQ(stateless_kv->get_sliding_window_cache(), cfg.sliding_window_cache);
        EXPECT_EQ(stateless_kv->get_window_size(), cfg.local_window_size);
    }
    if (fixed_capacity) {
        EXPECT_EQ(key->output(0).get_partial_shape()[2], ov::Dimension(128));
    }

    const auto expected_cache_type = cfg.kv_cache_bit_width ? cfg.cache_type : ov::element::f32;
    EXPECT_EQ(key->output(0).get_element_type(), expected_cache_type);
    EXPECT_EQ(key->output(1).get_element_type(), expected_cache_type);
    EXPECT_EQ(value->output(0).get_element_type(), expected_cache_type);
    EXPECT_EQ(value->output(1).get_element_type(), expected_cache_type);

    EXPECT_TRUE(key->output(1).get_partial_shape().is_dynamic());
    EXPECT_TRUE(value->output(1).get_partial_shape().is_dynamic());

    EXPECT_EQ(key->get_concat_axis(), 2);
    EXPECT_EQ(value->get_concat_axis(), fused_transpose_v ? 3 : 2);
    EXPECT_EQ(key->input_value(0).get_node_shared_ptr(), parameters[3]);
    const auto expect_current_kv = [&](const ov::Output<ov::Node>& current, const std::shared_ptr<ov::Node>& original) {
        if (cfg.kv_cache_bit_width) {
            EXPECT_EQ(current.get_element_type(), cfg.cache_type);
        } else if (cfg.query_seqlens) {
            // Padded rows beyond query_seqlens are zeroed: Select(mask, current, 0).
            const auto select = ov::as_type_ptr<ov::op::v1::Select>(current.get_node_shared_ptr());
            ASSERT_NE(select, nullptr);
            EXPECT_EQ(select->input_value(1).get_node_shared_ptr(), original);
        } else {
            EXPECT_EQ(current.get_node_shared_ptr(), original);
        }
    };
    expect_current_kv(key->input_value(1), parameters[1]);
    if (fused_transpose_v) {
        EXPECT_EQ(value->input_value(0).get_node_shared_ptr(), parameters[4]);
        const auto value_transpose = ov::as_type_ptr<ov::op::v1::Transpose>(value->input_value(1).get_node_shared_ptr());
        ASSERT_NE(value_transpose, nullptr);
        const auto value_transpose_order = ov::as_type_ptr<ov::op::v0::Constant>(value_transpose->input_value(1).get_node_shared_ptr());
        ASSERT_NE(value_transpose_order, nullptr);
        EXPECT_THAT(value_transpose_order->cast_vector<int64_t>(), ::testing::ElementsAre(0, 1, 3, 2));
        expect_current_kv(value_transpose->input_value(0), parameters[2]);
    } else if (cfg.transpose_v) {
        // Unfused: the past value Transpose is kept and feeds the cache directly.
        const auto past_value_transpose = ov::as_type_ptr<ov::op::v1::Transpose>(value->input_value(0).get_node_shared_ptr());
        ASSERT_NE(past_value_transpose, nullptr);
        EXPECT_EQ(past_value_transpose->input_value(0).get_node_shared_ptr(), parameters[4]);
        expect_current_kv(value->input_value(1), parameters[2]);
    } else {
        EXPECT_EQ(value->input_value(0).get_node_shared_ptr(), parameters[4]);
        expect_current_kv(value->input_value(1), parameters[2]);
    }
    EXPECT_EQ(key->input_value(2).get_node_shared_ptr(), value->input_value(2).get_node_shared_ptr());

    if (expect_restored_v_layout) {
        ASSERT_TRUE(fused_transpose_v);
        const auto attention_targets = value->output(1).get_target_inputs();
        ASSERT_EQ(attention_targets.size(), 1u);
        const auto restore_layout = ov::as_type<ov::op::v1::Transpose>(attention_targets.begin()->get_node());
        ASSERT_NE(restore_layout, nullptr);
        EXPECT_EQ(restore_layout->input_value(0), value->output(1));
        const auto restore_order = ov::as_type_ptr<ov::op::v0::Constant>(restore_layout->input_value(1).get_node_shared_ptr());
        ASSERT_NE(restore_order, nullptr);
        EXPECT_THAT(restore_order->cast_vector<int64_t>(), ::testing::ElementsAre(0, 1, 3, 2));
        const auto unpack_targets = restore_layout->output(0).get_target_inputs();
        EXPECT_TRUE(std::any_of(unpack_targets.begin(), unpack_targets.end(), [](const auto& target) {
            return target.get_index() == 0 && ov::is_type<ov::op::v13::BitwiseAnd>(target.get_node());
        }));
        EXPECT_TRUE(std::any_of(unpack_targets.begin(), unpack_targets.end(), [](const auto& target) {
            return target.get_index() == 0 && ov::is_type<ov::op::v15::BitwiseRightShift>(target.get_node());
        }));
    }

    if (need_qk_output) {
        // Returns the transpose_b of the attention MatMul that consumes the cache as its second input, or -1 if none.
        const auto find_matmul_transpose_b = [](const ov::Output<ov::Node>& cache_output) {
            const auto search = [](const std::set<ov::Input<ov::Node>>& targets, const auto& self) -> int {
                for (const auto& target : targets) {
                    if (ov::is_type<ov::op::v0::ShapeOf>(target.get_node())) {
                        continue;
                    }
                    if (target.get_index() == 1) {
                        if (const auto matmul = ov::as_type<ov::op::v0::MatMul>(target.get_node())) {
                            return matmul->get_transpose_b() ? 1 : 0;
                        }
                    }
                    for (size_t i = 0; i < target.get_node()->get_output_size(); ++i) {
                        const int found = self(target.get_node()->get_output_target_inputs(i), self);
                        if (found >= 0) {
                            return found;
                        }
                    }
                }
                return -1;
            };
            return search(cache_output.get_target_inputs(), search);
        };
        EXPECT_EQ(find_matmul_transpose_b(key->output(1)), 1) << "key cache does not feed the QK MatMul";
        EXPECT_EQ(find_matmul_transpose_b(value->output(1)), 0) << "value cache does not feed the QK*V MatMul";
    }

    if (sdpa) {
        if (!expect_restored_v_layout) {
            EXPECT_EQ(sdpa->input_value(1), key->output(1));
            EXPECT_EQ(sdpa->input_value(2), value->output(1));
        }
        if (fused_transpose_v && !expect_restored_v_layout) {
            EXPECT_THAT(sdpa->get_input2_transpose_order(), ::testing::ElementsAre(0, 1, 3, 2));
        } else {
            EXPECT_EQ(sdpa->get_input2_transpose_order(), ov::intel_gpu::op::SDPA::default_order(4));
        }
    }

    if (cfg.local_window_size > 0) {
        ASSERT_NE(sdpa, nullptr);
        // SDPA applies the window natively, so no explicit mask input.
        EXPECT_EQ(sdpa->get_input_size(), 3u);
        EXPECT_TRUE(sdpa->get_causal());
        EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
        EXPECT_EQ(sdpa->get_sliding_window_size(), cfg.local_window_size);
    }
}

void expect_stateless_kv_cache_connections(const GQAConfig& cfg) {
    expect_stateless_kv_cache_connections(cfg, decompose_gqa_model(cfg));
}

std::shared_ptr<ov::Model> expect_no_stateless_kv(const GQAConfig& cfg) {
    const auto model = decompose_gqa_model(cfg);
    const bool need_qk_output = cfg.qk_output != QKOutput::NONE;
    const bool use_explicit_attention = cfg.softcap > 0.0f || need_qk_output;
    const bool sdpa_kv_dynamic = !cfg.static_past_cache || (cfg.causal && !cfg.sliding_window_cache && !use_explicit_attention);

    EXPECT_EQ(count_ops_of_type<ov::intel_gpu::op::StatelessKV>(model), 0u) << "StatelessKV must not appear for this config";

    std::shared_ptr<ov::intel_gpu::op::SDPA> sdpa;
    if (use_explicit_attention) {
        // Explicit attention replaces SDPA, so no SDPA op may remain.
        EXPECT_EQ(count_ops_of_type<ov::intel_gpu::op::SDPA>(model), 0u);
        if (need_qk_output) {
            EXPECT_EQ(model->get_output_size(), 4u);
        }
    } else {
        sdpa = get_decomposed_sdpa(model);
        if (sdpa) {
            const auto num_data_inputs = sdpa->get_input_size() - sdpa->get_compression_inputs_num();
            if (sdpa->get_causal()) {
                if (cfg.scale != 0.0f) {
                    EXPECT_EQ(num_data_inputs, 5u) << "causal SDPA with a scale carries Q, K, V, a scalar zero mask and the scale";
                    expect_scalar_zero_mask(sdpa->input_value(3));
                } else {
                    EXPECT_EQ(num_data_inputs, 3u) << "causal SDPA must not carry an explicit mask";
                }
            } else {
                EXPECT_GT(num_data_inputs, 3u) << "non-causal SDPA must carry an explicit mask";
                if (sdpa_kv_dynamic) {
                    EXPECT_TRUE(sdpa->input_value(3).get_partial_shape().is_dynamic()) << "explicit mask must follow the dynamic K/V length";
                }
            }
            for (size_t input_index = 1; input_index <= 2; ++input_index) {
                const auto& kv_shape = sdpa->input_value(input_index).get_partial_shape();
                EXPECT_EQ(kv_shape[2].is_dynamic(), sdpa_kv_dynamic) << "SDPA input " << input_index << " seqlen dim dynamic mismatch";
            }
        }
    }

    if (cfg.transpose_v) {
        const auto present_value_source = model->output(2).get_node()->input_value(0);
        const auto output_transpose = ov::as_type_ptr<ov::op::v1::Transpose>(present_value_source.get_node_shared_ptr());
        EXPECT_NE(output_transpose, nullptr);
        if (output_transpose) {
            const auto output_transpose_order = ov::as_type_ptr<ov::op::v0::Constant>(output_transpose->input_value(1).get_node_shared_ptr());
            EXPECT_NE(output_transpose_order, nullptr);
            if (output_transpose_order) {
                EXPECT_THAT(output_transpose_order->cast_vector<int64_t>(), ::testing::ElementsAre(0, 1, 3, 2));
            }
        }
    }

    if (cfg.sliding_window_cache && sdpa) {
        EXPECT_EQ(sdpa->get_input_size(), 3u);
        EXPECT_TRUE(sdpa->get_causal());
        EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
        EXPECT_EQ(sdpa->get_sliding_window_size(), cfg.local_window_size);
    }

    return model;
}

TEST(GQADecompositionTest, static_input_uses_stateless_kv) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, qk_output_uses_full_stateless_kv) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    for (const auto qk_output : {QKOutput::BEFORE_SOFTMAX, QKOutput::AFTER_SOFTMAX}) {
        cfg.qk_output = qk_output;
        expect_stateless_kv_cache_connections(cfg);
    }
}

TEST(GQADecompositionTest, dynamic_input_uses_stateless_kv) {
    GQAConfig cfg;

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, padded_query_uses_stateless_kv_present_length) {
    GQAConfig cfg;
    cfg.query_seqlens = true;
    cfg.sequence_length = 4;

    const auto model = decompose_gqa_model(cfg);
    const auto parameters = model->get_parameters();
    expect_stateless_kv_cache_connections(cfg, model);

    const auto sdpa = get_decomposed_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);

    ASSERT_EQ(count_ops_of_type<ov::intel_gpu::op::StatelessKV>(model), 2u);
    for (size_t out_idx : {1u, 2u}) {
        const auto stateless_kv = ov::as_type_ptr<ov::intel_gpu::op::StatelessKV>(model->output(out_idx).get_node()->input_value(0).get_node_shared_ptr());
        ASSERT_NE(stateless_kv, nullptr);
        ASSERT_EQ(stateless_kv->get_input_size(), 5u);
        EXPECT_TRUE(ov::is_type<ov::op::v1::Reshape>(stateless_kv->input_value(2).get_node())) << "StatelessKV present length is not the total seqlens_1d";
        EXPECT_EQ(stateless_kv->input_value(3).get_node_shared_ptr(), parameters.at(6)) << "StatelessKV total_seq_len is not total_sequence_length";
        EXPECT_EQ(stateless_kv->input_value(4).get_node_shared_ptr(), parameters.back()) << "StatelessKV cur_len is not query_seqlens";
    }
}

TEST(GQADecompositionTest, padded_query_fixed_capacity_uses_stateless_kv_present_length) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    cfg.query_seqlens = true;
    cfg.sequence_length = 4;

    const auto model = decompose_gqa_model(cfg);
    expect_stateless_kv_cache_connections(cfg, model);

    const auto sdpa = get_decomposed_sdpa(model);
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
}

TEST(GQADecompositionTest, indirect_present_skips_stateless_kv) {
    GQAConfig cfg;
    cfg.present_key_slice = true;

    const auto model = expect_no_stateless_kv(cfg);

    const auto present_key_source = model->output(1).get_node()->input_value(0);
    ASSERT_TRUE(ov::is_type<ov::op::v8::Slice>(present_key_source.get_node()));
}

TEST(GQADecompositionTest, static_indirect_present_skips_stateless_kv) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    cfg.present_key_slice = true;

    expect_no_stateless_kv(cfg);
}

// An explicit scale keeps native causal masking on the common-cache fallback (present_key_slice avoids StatelessKV).
TEST(GQADecompositionTest, explicit_scale_fallback_uses_native_causal) {
    GQAConfig cfg;
    cfg.present_key_slice = true;
    cfg.scale = 0.125f;

    const auto sdpa = get_decomposed_sdpa(expect_no_stateless_kv(cfg));
    ASSERT_NE(sdpa, nullptr);
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
    expect_scalar_zero_mask(sdpa->input_value(3));
}

// A sink with an explicit scale still keeps the explicit causal mask, whose shape follows the dynamic K/V length.
TEST(GQADecompositionTest, explicit_scale_mask_has_dynamic_shapes) {
    GQAConfig cfg;
    cfg.present_key_slice = true;
    cfg.scale = 0.125f;
    cfg.smooth_softmax = true;

    expect_no_stateless_kv(cfg);
}

// Non-causal attention with an explicit scale keeps the explicit mask, which follows the dynamic K/V length.
TEST(GQADecompositionTest, explicit_scale_non_causal_mask_has_dynamic_shapes) {
    GQAConfig cfg;
    cfg.present_key_slice = true;
    cfg.scale = 0.125f;
    cfg.causal = false;

    expect_no_stateless_kv(cfg);
}

TEST(GQADecompositionTest, static_causal_sdpa_kv_is_trimmed) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    cfg.present_key_slice = true;  // forces the common-decompose fallback
    expect_no_stateless_kv(cfg);
}

TEST(GQADecompositionTest, static_non_causal_sdpa_kv_keeps_static_shape) {
    GQAConfig cfg;
    cfg.static_past_cache = true;
    cfg.causal = false;
    cfg.present_key_slice = true;  // forces the common-decompose fallback
    expect_no_stateless_kv(cfg);
}

TEST(GQADecompositionTest, transpose_v_fused) {
    GQAConfig cfg;
    cfg.transpose_v = true;

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, multi_token_sdpa_reads_valid_stateless_views_without_copy) {
    for (int64_t seq : {-1, 4}) {
        GQAConfig cfg;
        cfg.sequence_length = seq;
        cfg.transpose_v = true;
        const auto sdpa = decompose_and_get_sdpa(cfg);
        ASSERT_NE(sdpa, nullptr);
        for (auto i : {1, 2}) {
            const auto view = sdpa->input_value(i);
            EXPECT_TRUE(ov::is_type<ov::intel_gpu::op::StatelessKV>(view.get_node()));
            EXPECT_EQ(view.get_index(), 1u);
        }
    }
}

TEST(GQADecompositionTest, transpose_v_fused_without_immad) {
    GQAConfig cfg;
    cfg.transpose_v = true;
    cfg.supports_immad = false;

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, softcap_transpose_v_skips_stateless_kv) {
    GQAConfig cfg;
    cfg.transpose_v = true;
    cfg.softcap = 30.0f;

    expect_no_stateless_kv(cfg);
}

void expect_int4_transposed_cache_with_decompressed_sdpa(const GQAConfig& cfg) {
    const auto model = decompose_gqa_model(cfg);
    expect_stateless_kv_cache_connections(cfg, model, true);
    const auto sdpa = get_decomposed_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    EXPECT_FALSE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 3u);
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::f32);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::f32);
}

TEST(GQADecompositionTest, int4_per_tensor_kv_fuses_transpose_v_and_decompresses_for_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 4;
    cfg.kv_quant = QuantType::PER_TENSOR;
    cfg.out_quant = QuantType::PER_TENSOR;
    cfg.transpose_v = true;

    expect_int4_transposed_cache_with_decompressed_sdpa(cfg);
}

TEST(GQADecompositionTest, int4_per_channel_kv_fuses_transpose_v_and_decompresses_for_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 4;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.transpose_v = true;

    expect_int4_transposed_cache_with_decompressed_sdpa(cfg);
}

TEST(GQADecompositionTest, int4_per_channel_kv_keeps_compression_on_common_cache_fallback) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 4;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;
    cfg.transpose_v = true;
    cfg.present_key_slice = true;

    const auto model = expect_no_stateless_kv(cfg);
    const auto sdpa = get_decomposed_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    EXPECT_EQ(sdpa->get_input_size(), 7u);
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, ov::element::u4);
    EXPECT_EQ(sdpa->get_input2_transpose_order(), ov::intel_gpu::op::SDPA::default_order(4));
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), cfg.cache_type);
    EXPECT_EQ(sdpa->input_value(2).get_partial_shape()[3], ov::Dimension(head_size / 2));
}

TEST(GQADecompositionTest, int8_per_channel_kv_fuses_transpose_v_and_keeps_compression) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;
    cfg.transpose_v = true;

    const auto model = decompose_gqa_model(cfg);
    expect_stateless_kv_cache_connections(cfg, model);
    const auto sdpa = get_decomposed_sdpa(model);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 5u);
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, ov::element::i8);
    EXPECT_EQ(sdpa->input_value(4).get_element_type(), ov::element::f16);
    EXPECT_EQ(sdpa->input_value(4).get_partial_shape(), ov::PartialShape({1, kv_num_heads, 1, head_size}));
}

// A mask produced by make_attention_mask() is a rank-4 broadcastable tensor.
// A rank-0 value in that slot means the optional inputs have shifted and the
// scale scalar landed there instead.
::testing::AssertionResult slot_holds_a_mask(const ov::Output<ov::Node>& slot) {
    const auto& ps = slot.get_partial_shape();
    if (ps.rank().is_static() && ps.rank().get_length() == 0) {
        return ::testing::AssertionFailure() << "attn_mask slot holds a rank-0 (scalar) value, produced by " << slot.get_node()->get_type_name() << " '"
                                             << slot.get_node()->get_friendly_name() << "' -- this is the scale scalar, not an attention mask";
    }
    return ::testing::AssertionSuccess();
}

void expect_fixed_int4_zero_point(const ov::Output<ov::Node>& zero_point) {
    EXPECT_EQ(zero_point.get_element_type(), ov::element::f16);
    EXPECT_EQ(zero_point.get_partial_shape(), ov::PartialShape({1, kv_num_heads, 1, head_size}));
    const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(zero_point.get_node_shared_ptr());
    ASSERT_NE(broadcast, nullptr);
    const auto value = ov::as_type_ptr<ov::op::v0::Constant>(broadcast->input_value(0).get_node_shared_ptr());
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(value->cast_vector<float>(), std::vector<float>{8.0f});
}

// Verify that GQAConfig maps sliding_window_cache and smooth_softmax
// to the intended constructor arguments. Re-checks this at runtime so a future ctor change
// cannot silently invalidate the rest of the suite.
TEST(GQADecompositionTest, maps_control_fields) {
    {
        GQAConfig cfg;
        cfg.sliding_window_cache = true;
        cfg.local_window_size = -1;
        EXPECT_ANY_THROW(make_gqa_model(cfg)) << "slot 10 is not sliding_window_cache -- GQAConfig field order is wrong";
    }
    {
        GQAConfig cfg;
        cfg.smooth_softmax = true;
        cfg.local_window_size = -1;
        EXPECT_NO_THROW(make_gqa_model(cfg)) << "slot 11 rejected local_window_size=-1, so it is not smooth_softmax "
                                                "-- GQAConfig field order is wrong";
    }
}

// Causal attention with an explicit scale keeps native causal masking: a scalar zero fills the mask slot.
TEST(GQADecompositionTest, explicit_scale_causal_uses_lower_right_without_mask) {
    GQAConfig cfg;
    cfg.scale = 0.125f;
    const auto model = decompose_gqa_model(cfg);
    const auto sdpa = get_decomposed_sdpa(model);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_EQ(sdpa->get_input_size(), 5u) << "Q, K, V, scalar zero mask, scale";
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
    expect_scalar_zero_mask(sdpa->input_value(3));
    const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->input_value(4).get_node_shared_ptr());
    ASSERT_NE(scale, nullptr);
    EXPECT_EQ(scale->cast_vector<float>(), std::vector<float>{0.125f});
    EXPECT_EQ(count_ops_of_type<ov::op::v1::Select>(model), 0u) << "explicit mask subgraph left in the model";
}

// A local window with an explicit scale is applied natively too.
TEST(GQADecompositionTest, explicit_scale_local_window_uses_native_window) {
    GQAConfig cfg;
    cfg.scale = 0.125f;
    cfg.local_window_size = 128;

    const auto sdpa = decompose_and_get_sdpa(cfg);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_EQ(sdpa->get_input_size(), 5u) << "Q, K, V, scalar zero mask, scale";
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_sliding_window_size(), cfg.local_window_size);
    expect_scalar_zero_mask(sdpa->input_value(3));
}

// An attention bias with an explicit scale keeps the explicit mask.
TEST(GQADecompositionTest, explicit_scale_with_bias_keeps_mask) {
    GQAConfig cfg;
    cfg.scale = 0.125f;
    cfg.attention_bias = true;

    const auto sdpa = decompose_and_get_sdpa(cfg);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_EQ(sdpa->get_input_size(), 5u) << "Q, K, V, mask, scale";
    EXPECT_FALSE(sdpa->get_causal());
    EXPECT_TRUE(slot_holds_a_mask(sdpa->input_value(3)));
}

// Plain causal attention uses lower-right masking without an explicit mask.
TEST(GQADecompositionTest, causal_uses_lower_right_without_mask) {
    GQAConfig cfg;
    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    EXPECT_EQ(sdpa->get_input_size(), 3u) << "Q, K, V only -- the mask is elided here by design";
    EXPECT_TRUE(sdpa->get_causal());
    EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
}

TEST(GQADecompositionTest, f16_sliding_window_keeps_native_gpu_sdpa) {
    for (const bool half_model : {false, true}) {
        for (const int64_t seq_len : {int64_t{4}, int64_t{-1}}) {
            GQAConfig cfg;
            cfg.sequence_length = seq_len;
            cfg.local_window_size = 2;
            auto model = make_gqa_model(cfg);
            if (half_model) {
                for (const auto& p : model->get_parameters()) {
                    if (p->get_element_type() == ov::element::f32) {
                        p->set_element_type(ov::element::f16);
                    }
                }
                model->validate_nodes_and_infer_types();
            }
            ov::pass::Manager manager;
            manager.register_pass<ov::pass::ConvertPrecision>(ov::element::f32, ov::element::f16);
            manager.register_pass<ov::intel_gpu::GroupQueryAttentionDecomposition>(true);
            manager.run_passes(model);
            const auto sdpa = get_decomposed_sdpa(model);
            ASSERT_NE(sdpa, nullptr);
            EXPECT_EQ(sdpa->get_input_element_type(0), ov::element::f16);
            EXPECT_TRUE(sdpa->get_causal()) << "half_model=" << half_model << ", seq_len=" << seq_len;
            EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
            EXPECT_EQ(sdpa->get_input_size(), 3u) << "half_model=" << half_model << ", seq_len=" << seq_len;
            EXPECT_EQ(sdpa->get_sliding_window_size(), 2) << "half_model=" << half_model << ", seq_len=" << seq_len;
        }
    }

    // Features that genuinely require an explicit mask (external bias, sink) still emit one on f16 sliding-window models.
    for (const bool use_bias : {true, false}) {
        GQAConfig cfg;
        cfg.sequence_length = -1;
        cfg.local_window_size = 2;
        cfg.attention_bias = use_bias;
        cfg.smooth_softmax = !use_bias;
        auto model = make_gqa_model(cfg);
        for (const auto& p : model->get_parameters()) {
            if (p->get_element_type() == ov::element::f32) {
                p->set_element_type(ov::element::f16);
            }
        }
        model->validate_nodes_and_infer_types();
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::GroupQueryAttentionDecomposition>(true);
        manager.run_passes(model);
        const auto sdpa = get_decomposed_sdpa(model);
        ASSERT_NE(sdpa, nullptr);
        EXPECT_FALSE(sdpa->get_causal());
        EXPECT_EQ(sdpa->get_sliding_window_size(), 0);
        ASSERT_GE(sdpa->get_input_size(), 4u);
        EXPECT_TRUE(slot_holds_a_mask(sdpa->input_value(3)));
    }
}

TEST(GQADecompositionTest, per_tensor_kv_uses_decompressed_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_TENSOR;
    cfg.out_quant = QuantType::PER_TENSOR;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    EXPECT_FALSE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 3u) << "Q, dequantized K, dequantized V";
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::f32);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::f32);
}

TEST(GQADecompositionTest, per_channel_kv_uses_compressed_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 5u) << "Q, K, V, K scale, V scale";
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, ov::element::i8);
    EXPECT_EQ(sdpa->get_quantization_attrs().scale_dt, ov::element::f16);
    EXPECT_EQ(sdpa->get_quantization_attrs().group_sizes, (std::vector<uint64_t>{1, 1, std::numeric_limits<uint64_t>::max(), 1}));
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::i8);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::i8);
    EXPECT_TRUE(ov::is_type<ov::intel_gpu::op::StatelessKV>(sdpa->input_value(1).get_node_shared_ptr()));
    EXPECT_TRUE(ov::is_type<ov::intel_gpu::op::StatelessKV>(sdpa->input_value(2).get_node_shared_ptr()));
    const size_t num_data_inputs = sdpa->get_input_size() - sdpa->get_compression_inputs_num();
    EXPECT_EQ(sdpa->input_value(num_data_inputs).get_element_type(), ov::element::f16);
    EXPECT_EQ(sdpa->input_value(num_data_inputs + 1).get_element_type(), ov::element::f16);
    EXPECT_EQ(sdpa->input_value(num_data_inputs).get_partial_shape(), ov::PartialShape({1, kv_num_heads, 1, head_size}));
    EXPECT_EQ(sdpa->input_value(num_data_inputs + 1).get_partial_shape(), ov::PartialShape({1, kv_num_heads, 1, head_size}));
}

// The scalar zero mask keeps the K/V scales after the data inputs of a compressed SDPA.
TEST(GQADecompositionTest, per_channel_kv_with_explicit_scale_uses_causal_compressed_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;
    cfg.scale = 0.125f;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 7u) << "Q, K, V, scalar zero mask, scale, K scale, V scale";
    EXPECT_TRUE(sdpa->get_causal());
    expect_scalar_zero_mask(sdpa->input_value(3));
    EXPECT_EQ(sdpa->input_value(5).get_element_type(), ov::element::f16);
    EXPECT_EQ(sdpa->input_value(6).get_element_type(), ov::element::f16);
}

TEST(GQADecompositionTest, per_channel_kv_without_immad_uses_decompressed_sdpa) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.supports_immad = false;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    EXPECT_FALSE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 3u) << "Q, dequantized K, dequantized V";
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::f32);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::f32);
}

TEST(GQADecompositionTest, compressed_kv_preserves_optional_inputs) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 8;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;
    cfg.scale = 0.125f;
    cfg.attention_bias = true;
    cfg.head_sink = true;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 8u) << "Q, K, V, mask, scale, sink, K scale, V scale";
    EXPECT_TRUE(slot_holds_a_mask(sdpa->input_value(3)));
    EXPECT_EQ(sdpa->input_value(4).get_element_type(), ov::element::f32);
    EXPECT_EQ(sdpa->input_value(5).get_element_type(), ov::element::f32);
    EXPECT_EQ(sdpa->input_value(6).get_element_type(), ov::element::f16);
    EXPECT_EQ(sdpa->input_value(7).get_element_type(), ov::element::f16);
}

TEST(GQADecompositionTest, int4_i8_cache_uses_u4_zp8) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 4;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 7u) << "Q, K, V, K scale, V scale, K zero point, V zero point";
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_type, ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric);
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, ov::element::u4);
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::i8);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::i8);
    expect_fixed_int4_zero_point(sdpa->input_value(5));
    expect_fixed_int4_zero_point(sdpa->input_value(6));
}

TEST(GQADecompositionTest, int4_u8_cache_uses_u4_zp8) {
    GQAConfig cfg;
    cfg.kv_cache_bit_width = 4;
    cfg.kv_quant = QuantType::PER_CHANNEL;
    cfg.out_quant = QuantType::PER_CHANNEL;
    cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
    cfg.scale_type = ov::element::f16;
    cfg.cache_type = ov::element::u8;

    const auto sdpa = decompose_and_get_sdpa(cfg);

    ASSERT_NE(sdpa, nullptr);
    ASSERT_TRUE(sdpa->get_kv_compressed());
    ASSERT_EQ(sdpa->get_input_size(), 7u) << "Q, K, V, K scale, V scale, K zero point, V zero point";
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_type, ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric);
    EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, ov::element::u4);
    EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::u8);
    EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::u8);
    expect_fixed_int4_zero_point(sdpa->input_value(5));
    expect_fixed_int4_zero_point(sdpa->input_value(6));
}

TEST(GQADecompositionTest, sliding_window_cache_uses_stateless_kv) {
    GQAConfig cfg;
    cfg.local_window_size = 128;
    cfg.sliding_window_cache = true;

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, sliding_window_cache_static_uses_stateless_kv) {
    GQAConfig cfg;
    cfg.local_window_size = 64;
    cfg.sliding_window_cache = true;
    cfg.static_past_cache = true;

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, sliding_window_cache_transpose_v_fused) {
    GQAConfig cfg;
    cfg.local_window_size = 128;
    cfg.sliding_window_cache = true;
    cfg.transpose_v = true;

    expect_stateless_kv_cache_connections(cfg);
}

// present_value's single consumer may take it at any input port; the transpose_v-fusion probe must not
// mistake that port index for one of the consumer's own output indices.
TEST(GQADecompositionTest, present_value_nonzero_consumer_port_does_not_crash) {
    GQAConfig cfg;
    cfg.supports_immad = true;
    cfg.present_value_nonzero_consumer_port = true;

    EXPECT_NO_THROW(decompose_gqa_model(cfg));
}

// Causal smooth softmax retains the explicit mask.
TEST(GQADecompositionTest, smooth_softmax_keeps_mask) {
    GQAConfig cfg;
    cfg.smooth_softmax = true;
    cfg.causal = true;
    cfg.scale = 0.0f;

    const auto sdpa = decompose_and_get_sdpa(cfg);
    ASSERT_NE(sdpa, nullptr);

    // v13::SDPA slots are positional: 3=attn_mask, 4=scale, 5=sink.
    ASSERT_EQ(sdpa->get_input_size(), 6u) << "expected Q,K,V,mask,scale,sink. Got " << sdpa->get_input_size()
                                          << " inputs -- the attn_mask slot was skipped while scale and sink were still "
                                             "appended, so each optional input moved down one position and the sink fell "
                                             "off the end.";

    EXPECT_TRUE(slot_holds_a_mask(sdpa->input_value(3)));

    const bool has_real_mask = sdpa->get_input_size() > 3 && slot_holds_a_mask(sdpa->input_value(3));
    EXPECT_TRUE(sdpa->get_causal() || has_real_mask) << "SDPA is neither is_causal nor masked: full bidirectional attention, "
                                                        "every query position can see future tokens.";
}

// An explicit scale and smooth_softmax retains the explicit mask.
TEST(GQADecompositionTest, smooth_softmax_with_scale_keeps_mask) {
    GQAConfig cfg;
    cfg.smooth_softmax = true;
    cfg.causal = true;
    cfg.scale = 0.125f;

    const auto sdpa = decompose_and_get_sdpa(cfg);
    ASSERT_NE(sdpa, nullptr);
    EXPECT_EQ(sdpa->get_input_size(), 6u);
    EXPECT_TRUE(slot_holds_a_mask(sdpa->input_value(3)));
}

// A local window with a plain KV cache still uses StatelessKV and SDPA's native window, without an explicit mask.
TEST(GQADecompositionTest, local_window_uses_stateless_kv) {
    GQAConfig cfg;
    cfg.causal = true;
    cfg.local_window_size = 128;
    cfg.sliding_window_cache = false;  // plain past/present cache, not rotating

    expect_stateless_kv_cache_connections(cfg);
}

TEST(GQADecompositionTest, local_window_static_uses_stateless_kv) {
    GQAConfig cfg;
    cfg.causal = true;
    cfg.local_window_size = 64;
    cfg.sliding_window_cache = false;
    cfg.static_past_cache = true;

    expect_stateless_kv_cache_connections(cfg);
}

// Combining a local window and sink retains the explicit mask.
TEST(GQADecompositionTest, local_window_with_sink_keeps_mask) {
    GQAConfig cfg;
    cfg.causal = true;
    cfg.smooth_softmax = true;
    cfg.local_window_size = 128;
    cfg.sliding_window_cache = false;

    const auto sdpa = decompose_and_get_sdpa(cfg);
    ASSERT_NE(sdpa, nullptr);

    const bool has_real_mask = sdpa->get_input_size() > 3 && slot_holds_a_mask(sdpa->input_value(3));
    EXPECT_TRUE(has_real_mask) << "windowed + sink layer ended up with no attention mask at all";
    EXPECT_EQ(sdpa->get_input_size(), 6u);
}

TEST(GQADecompositionTest, disabled_sdpa_optimization_broadcasts_kv_keeps_mask_and_decomposes) {
    const auto f32 = ov::element::f32;
    constexpr int64_t gqa_heads = 4;
    constexpr int64_t gqa_kv_heads = 2;
    constexpr int64_t gqa_head_size = 16;

    auto query = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, gqa_heads, -1, gqa_head_size});
    auto key = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, gqa_kv_heads, -1, gqa_head_size});
    auto value = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{1, gqa_kv_heads, -1, gqa_head_size});
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::PartialShape{1, gqa_kv_heads, -1, gqa_head_size});
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::PartialShape{1, gqa_kv_heads, gqa_head_size, -1});
    const auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto past_value_t = std::make_shared<ov::op::v1::Transpose>(past_value, transpose_order);
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    auto key_scale = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{gqa_kv_heads * gqa_head_size});
    auto value_scale = std::make_shared<ov::op::v0::Parameter>(f32, ov::PartialShape{gqa_kv_heads * gqa_head_size});

    ov::OutputVector inputs(16);
    inputs[0] = query;
    inputs[1] = key;
    inputs[2] = value;
    inputs[3] = past_key;
    inputs[4] = past_value_t;
    inputs[5] = seqlens_k;
    inputs[6] = total_sequence_length;
    for (size_t i = 7; i <= 15; ++i) {
        inputs[i] = ov::op::v0::Constant::create(f32, ov::Shape{0}, {});
    }
    inputs[12] = key_scale;
    inputs[13] = value_scale;

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                       gqa_heads,
                                                                       gqa_kv_heads,
                                                                       0.0f,
                                                                       false,
                                                                       false,
                                                                       8,
                                                                       QuantType::PER_CHANNEL,
                                                                       QuantType::PER_CHANNEL,
                                                                       64,
                                                                       false,
                                                                       false,
                                                                       true,
                                                                       0.0f,
                                                                       1e-6f,
                                                                       QKOutput::NONE);

    ov::ResultVector results;
    results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(0)));
    results.push_back(std::make_shared<ov::op::v0::Result>(gqa->output(1)));
    results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Transpose>(gqa->output(2), transpose_order)));
    auto model =
        std::make_shared<ov::Model>(results,
                                    ov::ParameterVector{query, key, value, past_key, past_value, seqlens_k, total_sequence_length, key_scale, value_scale});

    {
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::GroupQueryAttentionDecomposition>(true, /*enable_sdpa_optimization=*/false);
        manager.run_passes(model);
    }

    std::shared_ptr<ov::op::v13::ScaledDotProductAttention> common_sdpa;
    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<ov::op::internal::GroupQueryAttention>(node));
        EXPECT_FALSE(ov::is_type<ov::intel_gpu::op::SDPA>(node));
        if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
            common_sdpa = sdpa;
        }
    }
    ASSERT_NE(common_sdpa, nullptr);
    EXPECT_FALSE(common_sdpa->get_causal());
    ASSERT_GE(common_sdpa->get_input_size(), 4u);
    EXPECT_TRUE(slot_holds_a_mask(common_sdpa->input_value(3)));
    EXPECT_EQ(common_sdpa->input_value(1).get_partial_shape()[1], ov::Dimension(gqa_heads));
    EXPECT_EQ(common_sdpa->input_value(2).get_partial_shape()[1], ov::Dimension(gqa_heads));
    EXPECT_EQ(common_sdpa->input_value(2).get_partial_shape()[3], ov::Dimension(gqa_head_size));

    {
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
        manager.run_passes(model);
    }
    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<ov::op::v13::ScaledDotProductAttention>(node));
        EXPECT_FALSE(ov::is_type<ov::intel_gpu::op::SDPA>(node));
    }
}

TEST(GQADecompositionTest, explicit_scale_causal_uses_lower_right_with_zero_mask_placeholder) {
    for (const int64_t window : {int64_t{-1}, int64_t{64}}) {
        GQAConfig cfg;
        cfg.causal = true;
        cfg.scale = 0.125f;
        cfg.local_window_size = window;

        const auto sdpa = decompose_and_get_sdpa(cfg);
        ASSERT_NE(sdpa, nullptr);
        EXPECT_TRUE(sdpa->get_causal());
        EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
        EXPECT_EQ(sdpa->get_sliding_window_size(), window > 0 ? window : 0);
        ASSERT_EQ(sdpa->get_input_size(), 5u);

        const auto mask_placeholder = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->input_value(3).get_node_shared_ptr());
        ASSERT_NE(mask_placeholder, nullptr);
        EXPECT_EQ(mask_placeholder->get_shape(), ov::Shape{});
        EXPECT_THAT(mask_placeholder->cast_vector<float>(), ::testing::ElementsAre(0.0f));

        const auto scale_node = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->input_value(4).get_node_shared_ptr());
        ASSERT_NE(scale_node, nullptr);
        EXPECT_EQ(scale_node->get_shape(), ov::Shape{});
        EXPECT_THAT(scale_node->cast_vector<float>(), ::testing::ElementsAre(0.125f));
    }
}

TEST(GQADecompositionTest, runtime_f32_kv_scale_keeps_compressed_sdpa) {
    for (const int64_t bits : {4, 8}) {
        GQAConfig cfg;
        cfg.kv_cache_bit_width = bits;
        cfg.kv_quant = QuantType::PER_CHANNEL;
        cfg.out_quant = QuantType::PER_CHANNEL;
        cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
        cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
        cfg.scale_type = ov::element::f32;

        const auto sdpa = decompose_and_get_sdpa(cfg);
        ASSERT_NE(sdpa, nullptr);
        ASSERT_TRUE(sdpa->get_kv_compressed()) << "bits=" << bits;
        EXPECT_EQ(sdpa->get_quantization_attrs().scale_dt, ov::element::f32);
        EXPECT_EQ(sdpa->get_quantization_attrs().quantization_dt, bits == 4 ? ov::element::u4 : ov::element::i8);
        const size_t expected_inputs = bits == 4 ? 7u : 5u;
        ASSERT_EQ(sdpa->get_input_size(), expected_inputs);
        EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::i8);
        EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::i8);
        EXPECT_EQ(sdpa->input_value(3).get_element_type(), ov::element::f32);
        EXPECT_EQ(sdpa->input_value(4).get_element_type(), ov::element::f32);
        if (bits == 4) {
            expect_fixed_int4_zero_point(sdpa->input_value(5));
            expect_fixed_int4_zero_point(sdpa->input_value(6));
        }
    }
}

TEST(GQADecompositionTest, ordinary_nonexact_f32_constant_kv_scale_keeps_compressed_sdpa) {
    for (const int64_t bits : {4, 8}) {
        for (const float scale_val : {0.5f, 0.06868f}) {
            GQAConfig cfg;
            cfg.kv_cache_bit_width = bits;
            cfg.kv_quant = QuantType::PER_CHANNEL;
            cfg.out_quant = QuantType::PER_CHANNEL;
            cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
            cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
            cfg.scale_type = ov::element::f32;
            cfg.const_scale_value = scale_val;

            const auto model = decompose_gqa_model(cfg);
            const auto sdpa = get_decomposed_sdpa(model);
            ASSERT_NE(sdpa, nullptr);
            ASSERT_TRUE(sdpa->get_kv_compressed()) << "bits=" << bits << ", scale_val=" << scale_val;
            EXPECT_EQ(sdpa->get_quantization_attrs().scale_dt, ov::element::f32);
            EXPECT_EQ(sdpa->input_value(1).get_element_type(), ov::element::i8);
            EXPECT_EQ(sdpa->input_value(2).get_element_type(), ov::element::i8);
            EXPECT_EQ(sdpa->input_value(3).get_element_type(), ov::element::f32);
            EXPECT_EQ(sdpa->input_value(4).get_element_type(), ov::element::f32);

            bool found_exact_f32_scale = false;
            for (const auto& node : model->get_ordered_ops()) {
                if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
                    if (c->get_element_type() == ov::element::f32 && ov::shape_size(c->get_shape()) == kv_num_heads * head_size) {
                        const auto vals = c->cast_vector<float>();
                        if (!vals.empty() && vals[0] == scale_val) {
                            found_exact_f32_scale = true;
                        }
                    }
                }
            }
            EXPECT_TRUE(found_exact_f32_scale) << "exact f32 scale " << scale_val << " must not be narrowed to f16";
        }
    }
}

TEST(GQADecompositionTest, compressed_kv_explicit_scale_causal_preserves_f32_scales_and_placeholder) {
    for (const int64_t bits : {4, 8}) {
        GQAConfig cfg;
        cfg.causal = true;
        cfg.scale = 0.125f;
        cfg.local_window_size = 64;
        cfg.kv_cache_bit_width = bits;
        cfg.kv_quant = QuantType::PER_CHANNEL;
        cfg.out_quant = QuantType::PER_CHANNEL;
        cfg.key_scale_shape = ov::PartialShape{kv_num_heads * head_size};
        cfg.value_scale_shape = ov::PartialShape{kv_num_heads * head_size};
        cfg.scale_type = ov::element::f32;
        cfg.const_scale_value = 0.06868f;

        const auto sdpa = decompose_and_get_sdpa(cfg);
        ASSERT_NE(sdpa, nullptr);
        ASSERT_TRUE(sdpa->get_kv_compressed());
        EXPECT_TRUE(sdpa->get_causal());
        EXPECT_EQ(sdpa->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
        EXPECT_EQ(sdpa->get_sliding_window_size(), 64);
        EXPECT_EQ(sdpa->get_quantization_attrs().scale_dt, ov::element::f32);
        ASSERT_EQ(sdpa->get_input_size(), bits == 4 ? 9u : 7u);

        const auto mask_placeholder = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->input_value(3).get_node_shared_ptr());
        ASSERT_NE(mask_placeholder, nullptr);
        EXPECT_THAT(mask_placeholder->cast_vector<float>(), ::testing::ElementsAre(0.0f));
        const auto scale_node = ov::as_type_ptr<ov::op::v0::Constant>(sdpa->input_value(4).get_node_shared_ptr());
        ASSERT_NE(scale_node, nullptr);
        EXPECT_THAT(scale_node->cast_vector<float>(), ::testing::ElementsAre(0.125f));
        EXPECT_EQ(sdpa->input_value(5).get_element_type(), ov::element::f32);
        EXPECT_EQ(sdpa->input_value(6).get_element_type(), ov::element::f32);
        if (bits == 4) {
            expect_fixed_int4_zero_point(sdpa->input_value(7));
            expect_fixed_int4_zero_point(sdpa->input_value(8));
        }
    }
}

}  // namespace
}  // namespace ov::test::intel_gpu

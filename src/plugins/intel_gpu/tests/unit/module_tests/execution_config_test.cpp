// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/execution_config.hpp"

#include <filesystem>
#include <fstream>
#include <variant>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/string_serializer.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ov::intel_gpu;
using namespace ::tests;

namespace {
struct PreMixedSwiGLUConfig : ExecutionConfig {
    void save(ov::AttributeVisitor& visitor) {
        auto properties = m_user_properties;
        properties.erase(ov::intel_gpu::export_hsm_format.name());
        properties.erase(ov::intel_gpu::enable_experimental_mixed_swiglu.name());
        visitor.on_attribute("m_user_properties", properties);
        for (auto& [name, option] : m_options_map) {
            if (name != ov::intel_gpu::export_hsm_format.name() && name != ov::intel_gpu::enable_experimental_mixed_swiglu.name()) {
                visitor.on_attribute(name + "__internal", option);
            }
        }
    }
};

struct HostConfigValues {
    std::vector<std::variant<bool, size_t, std::string>> values;
    size_t read_index = 0;

    template <typename T>
    HostConfigValues& operator<<(const T& value) {
        values.emplace_back(value);
        return *this;
    }

    template <typename T>
    HostConfigValues& operator>>(T& value) {
        value = std::get<T>(values.at(read_index++));
        return *this;
    }
};
}  // namespace

TEST(execution_config, mixed_swiglu_option_roundtrip_without_device) {
    PreMixedSwiGLUConfig legacy;
    HostConfigValues legacy_values;
    ov::OstreamAttributeVisitor<HostConfigValues> legacy_writer(legacy_values);
    legacy.save(legacy_writer);

    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        ExecutionConfig source;
        source.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
        HostConfigValues values;
        ov::OstreamAttributeVisitor<HostConfigValues> writer(values);
        source.visit_attributes(writer);
        if (!enabled) {
            EXPECT_EQ(values.values, legacy_values.values);
        }

        ExecutionConfig restored;
        restored.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(!enabled));
        ov::IstreamAttributeVisitor<HostConfigValues> reader(values);
        restored.visit_attributes(reader);
        EXPECT_EQ(restored.get_enable_experimental_mixed_swiglu(), enabled);
        EXPECT_EQ(values.read_index, values.values.size());
    }
}

TEST(execution_config, mixed_swiglu_preserves_legacy_option_layout) {
    auto& engine = get_test_engine();
    PreMixedSwiGLUConfig legacy;
    std::stringstream legacy_storage;
    BinaryOutputBuffer legacy_output(legacy_storage);
    ov::OstreamAttributeVisitor<BinaryOutputBuffer> legacy_writer(legacy_output);
    legacy.save(legacy_writer);

    ExecutionConfig candidate;
    candidate.set_user_property({ov::intel_gpu::enable_experimental_mixed_swiglu(false)});
    std::stringstream candidate_storage;
    BinaryOutputBuffer candidate_output(candidate_storage);
    ov::OstreamAttributeVisitor<BinaryOutputBuffer> candidate_writer(candidate_output);
    candidate.visit_attributes(candidate_writer);
    EXPECT_EQ(candidate_storage.str(), legacy_storage.str());

    ExecutionConfig restored;
    restored.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(true));
    BinaryInputBuffer input(legacy_storage, engine);
    ov::IstreamAttributeVisitor<BinaryInputBuffer> reader(input);
    restored.visit_attributes(reader);
    EXPECT_FALSE(restored.get_enable_experimental_mixed_swiglu());
    EXPECT_EQ(input.get_offset(), legacy_storage.str().size());
}

TEST(execution_config, mixed_swiglu_named_option_roundtrip) {
    auto& engine = get_test_engine();
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        ExecutionConfig source;
        source.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
        source.finalize(engine);
        std::stringstream storage;
        BinaryOutputBuffer output(storage);
        ov::OstreamAttributeVisitor<BinaryOutputBuffer> writer(output);
        source.visit_attributes(writer);
        constexpr uint32_t sentinel = 0x1234ABCD;
        output << sentinel;

        ExecutionConfig restored;
        restored.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(!enabled));
        BinaryInputBuffer input(storage, engine);
        ov::IstreamAttributeVisitor<BinaryInputBuffer> reader(input);
        restored.visit_attributes(reader);
        restored.finalize(engine);
        EXPECT_EQ(restored.get_enable_experimental_mixed_swiglu(), enabled);
        uint32_t actual = 0;
        input >> actual;
        EXPECT_EQ(actual, sentinel);
    }
}

// Build a model with MatMul (compressed weights) + PagedAttention stub.
// PA node triggers is_paged_attention_model detection in apply_model_specific_options.
// PagedAttentionExtension expects exactly 28 inputs (see paged_attention.cpp::validate_and_infer_types):
//  0: query          [rank 2]           f32
//  1: key            [rank 2]           f32
//  2: value          [rank 2]           f32
//  3: key_cache      [rank 2,3,4,5]     f32
//  4: value_cache    [rank 2,3,4,5]     f32
//  5: past_lens      [rank 1]           i32
//  6: subsequence_begins [rank 1]       i32
//  7: block_indices  [rank 1]           i32
//  8: block_indices_begins [rank 1]     i32
//  9: scale          [rank 0]           real
// 10: sliding_window [rank 0]           i32
// 11: alibi_slopes   [rank 1]           real
// 12: max_context_len [rank 0]          i32
// 13: score_aggregation_window [rank 0,1] i32
// 14: rotated_block_indices [rank 1]    i32
// 15: rotation_deltas [rank 1,2]        i32
// 16: rotation_trig_lut [rank 1,2]      f16/f32
// 17: xattention_threshold [rank 1]     f16/f32
// 18: xattention_block_size [rank 0]    i32
// 19: xattention_stride [rank 0]        i32
// 20: sinks          [rank 1,4]         any
// 21: adaptive_rkv_start_size [rank 0]  i32
// 22: adaptive_rkv_evictable_sizes [rank 1] i32
// 23: adaptive_rkv_diversity_block_set_indices [rank 1] i32
// 24: adaptive_rkv_diversity_block_set_indices_begins [rank 1] i32
// 25: token_type_ids [rank 1,2]         i32
// 26: qq_bias        [rank 1]           u8
// 27: qq_bias_begins [rank 1]           i32
static std::shared_ptr<ov::Model> make_pa_matmul_model(ov::element::Type weight_type) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});

    auto weight_const = ov::op::v0::Constant::create(weight_type, ov::Shape{32, 16}, {1});

    std::shared_ptr<ov::Node> weight_node;
    if (weight_type == ov::element::u4 || weight_type == ov::element::i4 || weight_type == ov::element::u8) {
        auto convert  = std::make_shared<ov::op::v0::Convert>(weight_const, ov::element::f32);
        auto zp_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {0});
        auto subtract = std::make_shared<ov::op::v1::Subtract>(convert, zp_const);
        auto sc_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(subtract, sc_const);
        weight_node = multiply;
    } else {
        weight_node = weight_const;
    }

    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weight_node, false, true);

    const size_t hs = 64;
    //  0: query
    auto pa_query = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, hs});
    //  1: key
    auto pa_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, hs});
    //  2: value
    auto pa_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, hs});
    //  3: key_cache
    auto pa_key_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, 16, hs});
    //  4: value_cache
    auto pa_value_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, 16, hs});
    //  5: past_lens
    auto pa_past_lens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    //  6: subsequence_begins
    auto pa_subseq_begins = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    //  7: block_indices
    auto pa_block_indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    //  8: block_indices_begins
    auto pa_block_indices_begins = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    //  9: scale
    auto pa_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    // 10: sliding_window
    auto pa_sliding_window = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    // 11: alibi_slopes
    auto pa_alibi_slopes = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {});
    // 12: max_context_len
    auto pa_max_context_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    // 13: score_aggregation_window
    auto pa_score_agg_window = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    // 14: rotated_block_indices  (Constant with Shape{0} = no rotation)
    auto pa_rotated_block_indices = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, {});
    // 15: rotation_deltas        (Constant with Shape{0} = no rotation)
    auto pa_rotation_deltas = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, {});
    // 16: rotation_trig_lut      (Constant with Shape{0} = no rotation)
    auto pa_rotation_trig_lut = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {});
    // 17: xattention_threshold
    auto pa_xattn_threshold = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    // 18: xattention_block_size
    auto pa_xattn_block_size = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    // 19: xattention_stride
    auto pa_xattn_stride = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    // 20: sinks
    auto pa_sinks = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 1}, {0});
    // 21: adaptive_rkv_start_size
    auto pa_arkv_start = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    // 22: adaptive_rkv_evictable_sizes
    auto pa_arkv_evict = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    // 23: adaptive_rkv_diversity_block_set_indices
    auto pa_arkv_div_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    // 24: adaptive_rkv_diversity_block_set_indices_begins
    auto pa_arkv_div_begins = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    // 25: token_type_ids
    auto pa_token_type_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{0});
    // 26: qq_bias
    auto pa_qq_bias = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::PartialShape{-1});
    // 27: qq_bias_begins
    auto pa_qq_bias_begins = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});

    ov::OutputVector pa_args = {
        pa_query, pa_key, pa_value, pa_key_cache, pa_value_cache,       // 0-4
        pa_past_lens, pa_subseq_begins, pa_block_indices,               // 5-7
        pa_block_indices_begins, pa_scale, pa_sliding_window,           // 8-10
        pa_alibi_slopes, pa_max_context_len, pa_score_agg_window,       // 11-13
        pa_rotated_block_indices, pa_rotation_deltas, pa_rotation_trig_lut, // 14-16
        pa_xattn_threshold, pa_xattn_block_size, pa_xattn_stride,      // 17-19
        pa_sinks, pa_arkv_start, pa_arkv_evict,                        // 20-22
        pa_arkv_div_idx, pa_arkv_div_begins, pa_token_type_ids,        // 23-25
        pa_qq_bias, pa_qq_bias_begins                                   // 26-27
    };
    auto pa_node = std::make_shared<ov::op::PagedAttentionExtension>(pa_args);

    return std::make_shared<ov::Model>(
        ov::OutputVector{matmul, pa_node->output(0)},
        ov::ParameterVector{input,
                            pa_query, pa_key, pa_value, pa_key_cache, pa_value_cache,
                            pa_past_lens, pa_subseq_begins, pa_block_indices,
                            pa_block_indices_begins, pa_max_context_len, pa_score_agg_window,
                            pa_xattn_threshold, pa_xattn_block_size, pa_xattn_stride,
                            pa_arkv_evict, pa_arkv_div_idx, pa_arkv_div_begins,
                            pa_token_type_ids, pa_qq_bias, pa_qq_bias_begins});
}

// Build a minimal model containing an internal MOECompressed operation.
static std::shared_ptr<ov::Model> make_moe_model() {
    const size_t num_experts = 4;
    const size_t hidden_size = 128;
    const size_t inter_size = 256;
    const size_t group_size = 128;
    const size_t top_k = 2;

    ov::op::internal::MOECompressed::Config config{};
    config.hidden_size = hidden_size;
    config.inter_size = inter_size;
    config.num_expert = num_experts;
    config.num_shared_expert = 1;
    config.top_k = top_k;
    config.group_size = group_size;
    config.has_zp = true;
    config.out_type = ov::element::f16;

    size_t group_num = hidden_size / group_size;
    size_t group_num2 = inter_size / group_size;

    ov::OutputVector inputs;

    // 0: hidden_states [1, 1, hidden_size]
    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, hidden_size});
    inputs.push_back(hidden->output(0));

    // 1: routing_weights [1, 1, top_k]
    auto routing = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, top_k});
    inputs.push_back(routing->output(0));

    // 2: topk_indices [1, 1, top_k]
    auto topk_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 1, top_k});
    inputs.push_back(topk_idx->output(0));

    auto make_const = [](ov::element::Type type, const ov::Shape& shape) {
        return std::make_shared<ov::op::v0::Constant>(type, shape, 0);
    };

    // Routed experts (9 constants: gate/up/down x weight/scale/zp)
    inputs.push_back(make_const(ov::element::u8, {num_experts, inter_size, group_size, group_num}));    // 3: w0_weight
    inputs.push_back(make_const(ov::element::f16, {num_experts, inter_size, group_num, 1}));            // 4: w0_scale
    inputs.push_back(make_const(ov::element::u8, {num_experts, inter_size, group_num, 1}));             // 5: w0_zp
    inputs.push_back(make_const(ov::element::u8, {num_experts, inter_size, group_size, group_num}));    // 6: w1_weight
    inputs.push_back(make_const(ov::element::f16, {num_experts, inter_size, group_num, 1}));            // 7: w1_scale
    inputs.push_back(make_const(ov::element::u8, {num_experts, inter_size, group_num, 1}));             // 8: w1_zp
    inputs.push_back(make_const(ov::element::u8, {num_experts, hidden_size, group_size, group_num2}));  // 9: w2_weight
    inputs.push_back(make_const(ov::element::f16, {num_experts, hidden_size, group_num2, 1}));          // 10: w2_scale
    inputs.push_back(make_const(ov::element::u8, {num_experts, hidden_size, group_num2, 1}));           // 11: w2_zp

    // Shared experts (10 constants)
    inputs.push_back(make_const(ov::element::u8, {1, inter_size, group_size, group_num}));              // 12: shared_gate_weight
    inputs.push_back(make_const(ov::element::f16, {1, inter_size, group_num, 1}));                      // 13: shared_gate_scale
    inputs.push_back(make_const(ov::element::u8, {1, inter_size, group_num, 1}));                       // 14: shared_gate_zp
    inputs.push_back(make_const(ov::element::u8, {1, inter_size, group_size, group_num}));              // 15: shared_up_weight
    inputs.push_back(make_const(ov::element::f16, {1, inter_size, group_num, 1}));                      // 16: shared_up_scale
    inputs.push_back(make_const(ov::element::u8, {1, inter_size, group_num, 1}));                       // 17: shared_up_zp
    inputs.push_back(make_const(ov::element::u8, {1, hidden_size, group_size, group_num2}));            // 18: shared_down_weight
    inputs.push_back(make_const(ov::element::f16, {1, hidden_size, group_num2, 1}));                    // 19: shared_down_scale
    inputs.push_back(make_const(ov::element::u8, {1, hidden_size, group_num2, 1}));                     // 20: shared_down_zp
    inputs.push_back(make_const(ov::element::f16, {1, hidden_size}));                                   // 21: shared_gate_gate_weight

    auto moe_node = std::make_shared<ov::op::internal::MOECompressed>(inputs, config);

    return std::make_shared<ov::Model>(ov::OutputVector{moe_node->output(0)},
                                      ov::ParameterVector{hidden, routing, topk_idx});
}

TEST(execution_config, kv_cache_u4_weights_auto_detect_u4) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);

    ExecutionConfig config;
    config.finalize(ctx.get(), model.get());

    // 4-bit weights detected → auto-enable u4 KV-cache compression
    ASSERT_EQ(config.get_kv_cache_precision(), ov::element::u4);
}

TEST(execution_config, kv_cache_i4_weights_auto_detect_u4) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::i4);

    ExecutionConfig config;
    config.finalize(ctx.get(), model.get());

    // 4-bit weights detected → auto-enable u4 KV-cache compression
    ASSERT_EQ(config.get_kv_cache_precision(), ov::element::u4);
}

TEST(execution_config, kv_cache_u8_weights_no_u4) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u8);

    ExecutionConfig config;
    config.finalize(ctx.get(), model.get());

    ASSERT_NE(config.get_kv_cache_precision(), ov::element::u4);
}

TEST(execution_config, kv_cache_f32_weights_no_u4) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::f32);

    ExecutionConfig config;
    config.finalize(ctx.get(), model.get());

    ASSERT_NE(config.get_kv_cache_precision(), ov::element::u4);
}

TEST(execution_config, kv_cache_user_override_wins) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);

    ExecutionConfig config;
    config.set_user_property(ov::hint::kv_cache_precision(ov::element::i8));
    config.finalize(ctx.get(), model.get());

    ASSERT_EQ(config.get_kv_cache_precision(), ov::element::i8);
}

TEST(execution_config, dq_group_size_accuracy_mode_disables_default) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);

    ExecutionConfig perf_config;
    perf_config.finalize(ctx.get(), model.get());
    ASSERT_NE(perf_config.get_dynamic_quantization_group_size(), 0u);  // control: the device default enables DQ

    ExecutionConfig config;
    config.set_user_property(ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY));
    config.finalize(ctx.get(), model.get());
    ASSERT_EQ(config.get_dynamic_quantization_group_size(), 0u);
}

TEST(execution_config, dq_group_size_accuracy_mode_explicit_value_wins) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);

    ExecutionConfig config;
    config.set_user_property({ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY), ov::hint::dynamic_quantization_group_size(32)});
    config.finalize(ctx.get(), model.get());
    ASSERT_EQ(config.get_dynamic_quantization_group_size(), 32u);
}

TEST(execution_config, dq_group_size_accuracy_mode_ignores_rt_info) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);
    model->set_rt_info("32", "runtime_options", ov::hint::dynamic_quantization_group_size.name());

    ExecutionConfig config;
    config.set_user_property(ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY));
    config.finalize(ctx.get(), model.get());
    ASSERT_EQ(config.get_dynamic_quantization_group_size(), 0u);
}

TEST(execution_config, kv_cache_i4_normalized_to_u4) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::f32);

    ExecutionConfig config;
    config.set_user_property(ov::hint::kv_cache_precision(ov::element::i4));
    config.finalize(ctx.get(), model.get());

    ASSERT_EQ(config.get_kv_cache_precision(), ov::element::u4);
}

TEST(execution_config, kv_cache_u8_normalized_to_i8) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::f32);

    ExecutionConfig config;
    config.set_user_property(ov::hint::kv_cache_precision(ov::element::u8));
    config.finalize(ctx.get(), model.get());

    ASSERT_EQ(config.get_kv_cache_precision(), ov::element::i8);
}

TEST(execution_config, kv_cache_4bit_by_token_throws) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_pa_matmul_model(ov::element::u4);

    ExecutionConfig config;
    config.set_user_property(ov::hint::kv_cache_precision(ov::element::u4));
    config.set_user_property(ov::internal::key_cache_quant_mode(ov::internal::CacheQuantMode::BY_TOKEN));

    ASSERT_ANY_THROW(config.finalize(ctx.get(), model.get()));
}

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>

// RAII wrapper to restore the OneDNN verbose level after each test.
struct ScopedDnnlVerbose {
    explicit ScopedDnnlVerbose(int level) { dnnl::set_verbose(level); }
    ~ScopedDnnlVerbose() { dnnl::set_verbose(0); }
};

TEST(execution_config, profiling_auto_enabled_when_onednn_verbose_profiling_active) {
    ScopedDnnlVerbose verbose_guard(1);  // level1 includes exec_profile

    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN not supported on this device; skipping test";

    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    ExecutionConfig config;
    config.finalize(ctx.get(), nullptr);

    ASSERT_TRUE(config.get_enable_profiling());
}

TEST(execution_config, profiling_not_auto_enabled_without_onednn_verbose) {
    // Explicitly disable verbose to avoid interference from environment variables.
    ScopedDnnlVerbose verbose_guard(0);

    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN not supported on this device; skipping test";

    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    ExecutionConfig config;
    config.finalize(ctx.get(), nullptr);

    ASSERT_FALSE(config.get_enable_profiling());
}
#endif  // ENABLE_ONEDNN_FOR_GPU

// Sets an environment variable for the lifetime of the guard and restores the previous state on destruction.
class ScopedEnvVar {
public:
    ScopedEnvVar(std::string name, const std::string& value) : m_name(std::move(name)) {
        if (const char* prev = std::getenv(m_name.c_str())) {
            m_had_prev = true;
            m_prev = prev;
        }
        set(value);
    }

    ~ScopedEnvVar() {
        if (m_had_prev)
            set(m_prev);
        else
            unset();
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    void set(const std::string& value) {
#    ifdef _WIN32
        _putenv_s(m_name.c_str(), value.c_str());
#    else
        ::setenv(m_name.c_str(), value.c_str(), 1);
#    endif
    }

    void unset() {
#    ifdef _WIN32
        _putenv_s(m_name.c_str(), "");
#    else
        ::unsetenv(m_name.c_str());
#    endif
    }

    std::string m_name;
    std::string m_prev;
    bool m_had_prev = false;
};

TEST(execution_config, mixed_swiglu_environment_does_not_override_property) {
    auto& engine = get_test_engine();
    for (const char* value : {"0", "false", "off", "no", "1", "true", "on", "yes", "invalid"}) {
        SCOPED_TRACE(value);
        ScopedEnvVar env("OV_GPU_ENABLE_EXPERIMENTAL_MIXED_SWIGLU", value);
        for (bool enabled : {false, true}) {
            ExecutionConfig config;
            config.set_user_property(ov::intel_gpu::enable_experimental_mixed_swiglu(enabled));
            config.finalize(engine);
            EXPECT_EQ(config.get_enable_experimental_mixed_swiglu(), enabled);
        }
    }
}

TEST(execution_config, mixed_swiglu_config_file_does_not_override_property) {
    struct TestConfig : ExecutionConfig {
        using ExecutionConfig::apply_config_options;
    };
    const auto path = ov::test::utils::generateTestFilePrefix() + "_swiglu_config.json";
    struct FileCleanup {
        std::string path;
        ~FileCleanup() {
            std::filesystem::remove(path);
        }
    } cleanup{path};
    {
        std::ofstream file(path);
        ASSERT_TRUE(file.is_open());
        file << R"({"GPU": {"GPU_ENABLE_EXPERIMENTAL_MIXED_SWIGLU": "true", "GPU_USE_ONEDNN": "false"}})";
        ASSERT_TRUE(file.good());
    }
    TestConfig config;
    config.set_property(ov::intel_gpu::enable_experimental_mixed_swiglu(false), ov::intel_gpu::use_onednn(true));
    config.apply_config_options("GPU", path);
    EXPECT_FALSE(config.get_enable_experimental_mixed_swiglu());
    EXPECT_FALSE(config.get_use_onednn());
}

#ifdef ENABLE_DEBUG_CAPS
// The profiling dump options turn on queue profiling. PluginConfig::finalize() applies environment variables after
// finalize_impl(), so an option that comes from the environment has to be detected as well.
TEST(execution_config, profiling_auto_enabled_by_profiling_dump_env_options) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    for (const char* env_name : {"OV_GPU_DUMP_PROFILING_DATA_PATH", "OV_GPU_AVERAGE_COUNTERS"}) {
        ScopedEnvVar env(env_name, "profiling_dump");

        ExecutionConfig config;
        config.finalize(ctx.get(), nullptr);

        ASSERT_TRUE(config.get_enable_profiling()) << env_name;
    }
}
#endif  // ENABLE_DEBUG_CAPS

// finish_after_enqueue only works in debug builds and is turned on by an env var.
// Check that it is set up and stays OFF by default so normal runs are not affected.
TEST(execution_config, finish_after_enqueue_default_off) {
    GPU_DEBUG_IF(ov::intel_gpu::ExecutionConfig::get_finish_after_enqueue()) {
        GTEST_FAIL() << "finish_after_enqueue must default to OFF when OV_GPU_FINISH_AFTER_ENQUEUE is unset";
    }
}

TEST(execution_config, moe_offload_enables_weightless_by_default) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_moe_model();

    ExecutionConfig config;
    config.set_user_property(ov::intel_gpu::offload_ratio(20));
    config.finalize(ctx.get(), model.get());

    ASSERT_TRUE(config.get_enable_weightless());
}

TEST(execution_config, moe_offload_rejects_explicitly_disabled_weightless) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_moe_model();

    ExecutionConfig config;
    config.set_user_property(ov::intel_gpu::offload_ratio(20));
    config.set_user_property(ov::enable_weightless(false));

    ASSERT_ANY_THROW(config.finalize(ctx.get(), model.get()));
}

TEST(execution_config, moe_offload_rejects_optimize_speed_cache_mode) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_moe_model();

    ExecutionConfig config;
    config.set_user_property(ov::intel_gpu::offload_ratio(20));
    config.set_user_property(ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED));

    ASSERT_ANY_THROW(config.finalize(ctx.get(), model.get()));
}

TEST(execution_config, moe_offload_accepts_optimize_size_cache_mode) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = make_moe_model();

    ExecutionConfig config;
    config.set_user_property(ov::intel_gpu::offload_ratio(20));
    config.set_user_property(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
    config.finalize(ctx.get(), model.get());

    ASSERT_TRUE(config.get_enable_weightless());
}

TEST(execution_config, moe_offload_model_less_config_defaults_to_optimize_size) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    ExecutionConfig config;
    config.set_user_property(ov::intel_gpu::offload_ratio(20));
    config.finalize(ctx.get(), nullptr);

    EXPECT_TRUE(config.get_enable_weightless());
    EXPECT_EQ(config.get_cache_mode(), ov::CacheMode::OPTIMIZE_SIZE);
}

TEST(execution_config, moe_offload_model_less_config_rejects_incompatible_properties) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    const std::vector<ov::AnyMap> incompatible_properties = {
        {ov::enable_weightless(false)},
        {ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED)},
        {ov::enable_weightless(true), ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED)},
        {ov::enable_weightless(false), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)},
    };
    for (size_t i = 0; i < incompatible_properties.size(); ++i) {
        SCOPED_TRACE(i);
        ExecutionConfig config;
        config.set_user_property(ov::intel_gpu::offload_ratio(20));
        config.set_user_property(incompatible_properties[i]);
        EXPECT_THROW(config.finalize(ctx.get(), nullptr), ov::AssertFailure);
    }
}

TEST(execution_config, moe_offload_zero_preserves_default_cache_options) {
    auto& engine = get_test_engine();
    auto ctx = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    ExecutionConfig config;
    config.set_user_property({ov::intel_gpu::offload_ratio(0),
                              ov::enable_weightless(false),
                              ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED)});
    config.finalize(ctx.get(), nullptr);

    EXPECT_FALSE(config.get_enable_weightless());
    EXPECT_EQ(config.get_cache_mode(), ov::CacheMode::OPTIMIZE_SPEED);
}

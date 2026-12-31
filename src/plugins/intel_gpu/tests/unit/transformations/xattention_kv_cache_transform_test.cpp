// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/transformations_pipeline.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "test_utils.h"
#include "transformations/rt_info/keep_const_precision.hpp"

#include "../../../src/plugin/transformations_pipeline.cpp"

using namespace tests;

namespace ov::test::intel_gpu {

namespace v0 = ov::op::v0;

namespace {

std::shared_ptr<ov::Model> create_xattention_paged_attention_model() {
    constexpr int64_t num_heads = 2;
    constexpr int64_t head_size = 64;

    auto query = std::make_shared<v0::Parameter>(element::f16, PartialShape{-1, num_heads * head_size});
    auto key = std::make_shared<v0::Parameter>(element::f16, PartialShape{-1, num_heads * head_size});
    auto value = std::make_shared<v0::Parameter>(element::f16, PartialShape{-1, num_heads * head_size});
    // TransformationsPipeline materializes XAttention KV cache as a 4D tensor:
    // [num_blocks, num_kv_heads, block_size, adjusted_head_size].
    auto key_cache = std::make_shared<v0::Parameter>(element::dynamic, PartialShape::dynamic(4));
    auto value_cache = std::make_shared<v0::Parameter>(element::dynamic, PartialShape::dynamic(4));
    auto past_lens = v0::Constant::create(element::i32, Shape{1}, {0});
    auto subsequence_begins = v0::Constant::create(element::i32, Shape{2}, {0, 1});
    auto block_indices = v0::Constant::create(element::i32, Shape{4}, {0, 1, 2, 3});
    auto block_indices_begins = v0::Constant::create(element::i32, Shape{2}, {0, 4});
    auto scale = v0::Constant::create(element::f32, Shape{}, {1.0f});
    auto sliding_window = v0::Constant::create(element::i32, Shape{}, {0});
    auto alibi_slopes = v0::Constant::create(element::f16, Shape{0}, {});
    auto max_context_len = v0::Constant::create(element::i32, Shape{}, {256});
    auto score_aggregation_window = v0::Constant::create(element::i32, Shape{1}, {1});
    auto rotated_block_indices = v0::Constant::create(element::i32, Shape{0}, {});
    auto rotation_deltas = v0::Constant::create(element::i32, Shape{0, 1}, {});
    auto rotation_trig_lut = std::make_shared<v0::Parameter>(element::f16, PartialShape{-1, head_size});
    auto xattention_threshold = v0::Constant::create(element::f32, Shape{1}, {0.0f});
    auto xattention_block_size = std::make_shared<v0::Parameter>(element::i32, Shape{});
    auto xattention_stride = v0::Constant::create(element::i32, Shape{}, {16});
    auto sinks = v0::Constant::create(element::f16, Shape{0, 0, 0, 0}, {});
    auto adaptive_rkv_start_size = v0::Constant::create(element::i32, Shape{}, {0});
    auto adaptive_rkv_evictable_sizes = v0::Constant::create(element::i32, Shape{1}, {0});
    auto adaptive_rkv_diversity_block_set_indices = v0::Constant::create(element::i32, Shape{0}, {});
    auto adaptive_rkv_diversity_block_set_indices_begins = v0::Constant::create(element::i32, Shape{2}, {0, 0});
    auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
    auto qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
    auto qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});

    key_cache->set_friendly_name("key_cache");
    value_cache->set_friendly_name("value_cache");
    xattention_block_size->set_friendly_name("xattention_block_size");

    auto pa = std::make_shared<op::PagedAttentionExtension>(OutputVector{query,
                                                                         key,
                                                                         value,
                                                                         key_cache,
                                                                         value_cache,
                                                                         past_lens,
                                                                         subsequence_begins,
                                                                         block_indices,
                                                                         block_indices_begins,
                                                                         scale,
                                                                         sliding_window,
                                                                         alibi_slopes,
                                                                         max_context_len,
                                                                         score_aggregation_window,
                                                                         rotated_block_indices,
                                                                         rotation_deltas,
                                                                         rotation_trig_lut,
                                                                         xattention_threshold,
                                                                         xattention_block_size,
                                                                         xattention_stride,
                                                                         sinks,
                                                                         adaptive_rkv_start_size,
                                                                         adaptive_rkv_evictable_sizes,
                                                                         adaptive_rkv_diversity_block_set_indices,
                                                                         adaptive_rkv_diversity_block_set_indices_begins,
                                                                         token_type_ids,
                                                                         qq_bias,
                                                                         qq_bias_begins});
    pa->get_rt_info()["num_k_heads"] = num_heads;
    pa->get_rt_info()["k_head_size"] = head_size;
    pa->get_rt_info()["num_v_heads"] = num_heads;
    pa->get_rt_info()["v_head_size"] = head_size;

    auto model =
        std::make_shared<Model>(OutputVector{pa}, ParameterVector{query, key, value, key_cache, value_cache, rotation_trig_lut, xattention_block_size});
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    return model;
}

// A plain (non-XAttention) PagedAttention model: 2 query heads over 2 KV heads, head size 64.
// with_alibi / with_qq_bias add the inputs (the K cache layout does not depend on them).
std::shared_ptr<ov::Model> create_paged_attention_model(bool with_alibi, bool with_qq_bias, ov::element::Type activation_type = element::f16) {
    constexpr int64_t num_heads = 2;
    constexpr int64_t head_size = 64;

    auto query = std::make_shared<v0::Parameter>(activation_type, PartialShape{-1, num_heads * head_size});
    auto key = std::make_shared<v0::Parameter>(activation_type, PartialShape{-1, num_heads * head_size});
    auto value = std::make_shared<v0::Parameter>(activation_type, PartialShape{-1, num_heads * head_size});
    auto key_cache = std::make_shared<v0::Parameter>(element::dynamic, PartialShape::dynamic(4));
    auto value_cache = std::make_shared<v0::Parameter>(element::dynamic, PartialShape::dynamic(4));
    auto past_lens = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
    auto subsequence_begins = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
    auto block_indices = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
    auto block_indices_begins = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
    auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
    auto sliding_window = v0::Constant::create(element::i32, Shape{}, {0});
    auto alibi_slopes = with_alibi ? v0::Constant::create(element::f32, Shape{num_heads}, {-0.5f, -0.25f})
                                   : v0::Constant::create(element::f32, Shape{0}, {});
    auto max_context_len = std::make_shared<v0::Parameter>(element::i32, PartialShape{});
    auto score_aggregation_window = v0::Constant::create(element::i32, Shape{}, {0});
    auto rotated_block_indices = v0::Constant::create(element::i32, Shape{0}, {});
    auto rotation_deltas = v0::Constant::create(element::i32, Shape{0}, {});
    auto rotation_trig_lut = v0::Constant::create(element::f32, Shape{0}, {});
    auto xattention_threshold = v0::Constant::create(element::f32, Shape{0}, {});
    auto xattention_block_size = v0::Constant::create(element::i32, Shape{}, {64});
    auto xattention_stride = v0::Constant::create(element::i32, Shape{}, {8});
    auto sinks = v0::Constant::create(element::f16, Shape{0}, {});
    auto adaptive_rkv_start_size = v0::Constant::create(element::i32, Shape{}, {0});
    auto adaptive_rkv_evictable_sizes = v0::Constant::create(element::i32, Shape{0}, {});
    auto adaptive_rkv_diversity_block_set_indices = v0::Constant::create(element::i32, Shape{0}, {});
    auto adaptive_rkv_diversity_block_set_indices_begins = v0::Constant::create(element::i32, Shape{0}, {});
    auto token_type_ids = v0::Constant::create(element::i32, Shape{0}, {});
    ParameterVector parameters{query, key, value, key_cache, value_cache, past_lens, subsequence_begins, block_indices, block_indices_begins, max_context_len};
    // qq_bias is recognised the way ops/paged_attention.cpp does: a dynamically shaped Parameter.
    Output<Node> qq_bias = v0::Constant::create(element::u8, Shape{0}, {});
    Output<Node> qq_bias_begins = v0::Constant::create(element::i32, Shape{0}, {});
    if (with_qq_bias) {
        auto qq_bias_param = std::make_shared<v0::Parameter>(element::u8, PartialShape{-1});
        auto qq_bias_begins_param = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
        parameters.push_back(qq_bias_param);
        parameters.push_back(qq_bias_begins_param);
        qq_bias = qq_bias_param;
        qq_bias_begins = qq_bias_begins_param;
    }

    key_cache->set_friendly_name("key_cache");
    value_cache->set_friendly_name("value_cache");

    auto pa = std::make_shared<op::PagedAttentionExtension>(OutputVector{query,
                                                                         key,
                                                                         value,
                                                                         key_cache,
                                                                         value_cache,
                                                                         past_lens,
                                                                         subsequence_begins,
                                                                         block_indices,
                                                                         block_indices_begins,
                                                                         scale,
                                                                         sliding_window,
                                                                         alibi_slopes,
                                                                         max_context_len,
                                                                         score_aggregation_window,
                                                                         rotated_block_indices,
                                                                         rotation_deltas,
                                                                         rotation_trig_lut,
                                                                         xattention_threshold,
                                                                         xattention_block_size,
                                                                         xattention_stride,
                                                                         sinks,
                                                                         adaptive_rkv_start_size,
                                                                         adaptive_rkv_evictable_sizes,
                                                                         adaptive_rkv_diversity_block_set_indices,
                                                                         adaptive_rkv_diversity_block_set_indices_begins,
                                                                         token_type_ids,
                                                                         qq_bias,
                                                                         qq_bias_begins});
    pa->get_rt_info()["num_k_heads"] = num_heads;
    pa->get_rt_info()["k_head_size"] = head_size;
    pa->get_rt_info()["num_v_heads"] = num_heads;
    pa->get_rt_info()["v_head_size"] = head_size;

    return std::make_shared<Model>(OutputVector{pa->output(0)}, parameters);
}

std::shared_ptr<v0::Parameter> find_parameter_by_name(const std::shared_ptr<const ov::Model>& model,
                                                      const std::string& friendly_name) {
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == friendly_name) {
            return parameter;
        }
    }
    return nullptr;
}

enum class StateOp { CONV, GDN, SSM };

// A model with a single paged state op (the conv/GDN/SSM state table is the Parameter with an undefined type that
// ConvertPagedAttnInputs types by the inference precision), returned together with that state table.
std::shared_ptr<ov::Model> create_state_op_model(StateOp op, ov::element::Type activation_type, std::shared_ptr<v0::Parameter>& state_table) {
    auto param = [](ov::element::Type type, const PartialShape& shape) {
        return std::make_shared<v0::Parameter>(type, shape);
    };
    const auto i32 = element::i32;
    auto subsequence_begins = param(i32, PartialShape{-1});
    auto block_indices = param(i32, PartialShape{-1});
    auto block_indices_begins = param(i32, PartialShape{-1});
    auto processed_tokens = param(i32, PartialShape{-1});
    auto cache_interval = param(i32, PartialShape{-1});
    ParameterVector parameters;
    std::shared_ptr<ov::Node> state_op;
    if (op == StateOp::CONV) {
        auto input_embeds = param(activation_type, PartialShape{-1, 256});
        state_table = param(element::dynamic, PartialShape{-1, 256, 4});
        auto conv_weight = param(activation_type, PartialShape{256, 1, 4});
        auto conv_bias = param(activation_type, PartialShape{256});
        state_op = std::make_shared<ov::op::internal::PagedCausalConv1D>(input_embeds,
                                                                         state_table,
                                                                         conv_weight,
                                                                         conv_bias,
                                                                         subsequence_begins,
                                                                         block_indices,
                                                                         block_indices_begins,
                                                                         processed_tokens,
                                                                         cache_interval);
        parameters = {input_embeds, state_table, conv_weight, conv_bias};
    } else if (op == StateOp::GDN) {
        auto query = param(activation_type, PartialShape{-1, 2, 64});
        auto key = param(activation_type, PartialShape{-1, 2, 64});
        auto value = param(activation_type, PartialShape{-1, 2, 64});
        state_table = param(element::dynamic, PartialShape{-1, 2, 64, 64});
        auto gate = param(activation_type, PartialShape{-1, 2});
        auto beta = param(activation_type, PartialShape{-1, 2});
        state_op = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(query,
                                                                          key,
                                                                          value,
                                                                          state_table,
                                                                          gate,
                                                                          beta,
                                                                          subsequence_begins,
                                                                          block_indices,
                                                                          block_indices_begins,
                                                                          processed_tokens,
                                                                          cache_interval);
        parameters = {query, key, value, state_table, gate, beta};
    } else {
        auto A = param(activation_type, PartialShape{4});
        auto dt = param(activation_type, PartialShape{-1, 4});
        auto B = param(activation_type, PartialShape{-1, 2, 16});
        auto x = param(activation_type, PartialShape{-1, 4, 8});
        auto C = param(activation_type, PartialShape{-1, 2, 16});
        state_table = param(element::dynamic, PartialShape{-1, 4, 8, 16});
        state_op = std::make_shared<ov::op::internal::PagedSelectiveSSM>(A,
                                                                         dt,
                                                                         B,
                                                                         x,
                                                                         C,
                                                                         state_table,
                                                                         subsequence_begins,
                                                                         block_indices,
                                                                         block_indices_begins,
                                                                         processed_tokens,
                                                                         cache_interval);
        parameters = {A, dt, B, x, C, state_table};
    }
    ov::enable_keep_const_precision(state_table);
    state_table->set_friendly_name("state_table.0");
    for (const auto& p : {subsequence_begins, block_indices, block_indices_begins, processed_tokens, cache_interval}) {
        parameters.push_back(p);
    }
    return std::make_shared<Model>(OutputVector{state_op}, parameters);
}

std::shared_ptr<ov::Model> create_compressed_fc_model(bool dynamic_data,
                                                      bool transpose_b,
                                                      size_t output_features) {
    constexpr size_t input_features = 128;
    constexpr size_t group_size = 64;
    auto data_shape = dynamic_data ? PartialShape{-1, -1, input_features} : PartialShape{1, 4, input_features};
    auto weight_shape = transpose_b ? Shape{output_features, input_features}
                                    : Shape{input_features, output_features};
    auto scale_shape = transpose_b ? Shape{output_features, input_features / group_size}
                                   : Shape{input_features / group_size, output_features};

    auto data = std::make_shared<v0::Parameter>(element::f16, data_shape);
    auto weights = std::make_shared<v0::Constant>(element::u4, weight_shape);
    auto scale = std::make_shared<v0::Constant>(element::f16, scale_shape);
    auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(data,
                                                                            weights,
                                                                            bias,
                                                                            scale,
                                                                            element::f16,
                                                                            transpose_b);
    return std::make_shared<ov::Model>(OutputVector{fc}, ParameterVector{data});
}

bool has_node_type(const std::shared_ptr<const ov::Model>& model, const std::string& type_name) {
    const auto ordered_ops = model->get_ordered_ops();
    return std::any_of(ordered_ops.begin(), ordered_ops.end(), [&type_name](const auto& node) {
        return std::string(node->get_type_name()) == type_name;
    });
}

}  // namespace

using DynamicQuantizeParams = std::tuple<bool, bool, size_t, bool>;

class DynamicQuantizeTransformPipelineTest : public testing::TestWithParam<DynamicQuantizeParams> {};

TEST_P(DynamicQuantizeTransformPipelineTest, HandlesWeightLayout) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Dynamic quantization requires IMMAD support";
    }

    const auto& [dynamic_data, transpose_b, output_features, expected_dynamic_quantize] = GetParam();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(64));

    auto model = create_compressed_fc_model(dynamic_data, transpose_b, output_features);
    config.finalize(context.get(), model.get());

    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);

    EXPECT_TRUE(has_node_type(model, "FullyConnectedCompressed"));
    EXPECT_EQ(has_node_type(model, "DynamicQuantize"), expected_dynamic_quantize);
}

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantization,
                         DynamicQuantizeTransformPipelineTest,
                         testing::Values(DynamicQuantizeParams{false, true, 1, false},
                                         DynamicQuantizeParams{false, false, 1, false},
                                         DynamicQuantizeParams{true, true, 1, false},
                                         DynamicQuantizeParams{true, false, 1, false},
                                         DynamicQuantizeParams{true, true, 16, true},
                                         DynamicQuantizeParams{true, false, 16, true}));

TEST(XAttentionTransformPipelineTest, NormalizesByTokenFp16RtInfoToCompressedCacheLayout) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = create_xattention_paged_attention_model();

    auto config = get_test_default_config(engine);
    config.set_user_property({ov::internal::key_cache_quant_mode(ov::internal::CacheQuantMode::BY_TOKEN)});
    EXPECT_EQ(config.get_key_cache_quant_mode(), ov::internal::CacheQuantMode::BY_TOKEN);
    config.finalize(context.get(), model.get());
    EXPECT_EQ(config.get_key_cache_quant_mode(), ov::internal::CacheQuantMode::BY_TOKEN);

    try {
        ov::intel_gpu::TransformationsPipeline pipeline(config, context);
        pipeline.apply(model);
    } catch (const std::exception& e) {
        const std::string message = e.what();
        if (message.find("XAttention is not supported by your current GPU architecture or IGC version") != std::string::npos) {
            GTEST_SKIP() << message;
        }
        throw;
    }

    auto key_cache = find_parameter_by_name(model, "key_cache");
    auto value_cache = find_parameter_by_name(model, "value_cache");

    ASSERT_NE(key_cache, nullptr);
    ASSERT_NE(value_cache, nullptr);

    EXPECT_EQ(key_cache->get_element_type(), ov::element::i8);
    EXPECT_EQ(value_cache->get_element_type(), ov::element::i8);

    const auto key_shape = key_cache->get_partial_shape();
    const auto value_shape = value_cache->get_partial_shape();
    ASSERT_TRUE(key_shape.rank().is_static());
    ASSERT_TRUE(value_shape.rank().is_static());
    // 4 means the XAttention cache layout stays 4D after conversion:
    // [num_blocks, num_kv_heads, block_size, adjusted_head_size].
    ASSERT_EQ(key_shape.rank().get_length(), 4);
    ASSERT_EQ(value_shape.rank().get_length(), 4);

    EXPECT_TRUE(key_shape[0].is_dynamic());
    EXPECT_TRUE(value_shape[0].is_dynamic());
    // 2 is the number of KV heads propagated from rt_info in this synthetic model.
    EXPECT_EQ(key_shape[1].get_length(), 2);
    EXPECT_EQ(value_shape[1].get_length(), 2);
    // 256 is the dedicated XAttention cache block size on GPU.
    EXPECT_EQ(key_shape[2].get_length(), 256);
    EXPECT_EQ(value_shape[2].get_length(), 256);
    // 68 = 64 head elements + 4 extra i8 BY_TOKEN quantization bytes.
    // Those 4 bytes store per-token scale and zero-point as two fp16 values.
    EXPECT_EQ(key_shape[3].get_length(), 68);
    EXPECT_EQ(value_shape[3].get_length(), 68);
}

// In ACCURACY mode inference_precision is dynamic (element size 0), but a compressed KV cache still needs room for the
// per-token scale/zp that the kernels expect, sized by the type of their key input.
struct AccuracyKvCacheParams {
    ov::element::Type kv_precision;
    ov::element::Type activation_type;
    // Both caches are token-major [blocks, heads, block_size, head_size]: the key cache is BY_CHANNEL (the scale/zp rows grow block_size, dim 2), the value
    // cache BY_TOKEN (they grow head_size, dim 3).
    int64_t key_block_size;
    int64_t value_head_size;
};

class PagedAttentionAccuracyKvCacheTest : public testing::TestWithParam<AccuracyKvCacheParams> {};

TEST_P(PagedAttentionAccuracyKvCacheTest, CompressedCacheReservesScaleZp) {
    const auto& [kv_precision, activation_type, key_block_size, value_head_size] = GetParam();
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = create_paged_attention_model(false, false, activation_type);

    auto config = get_test_default_config(engine);
    config.set_user_property({ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY), ov::hint::kv_cache_precision(kv_precision)});
    config.finalize(context.get(), model.get());
    ASSERT_EQ(config.get_inference_precision(), ov::element::dynamic);

    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);

    auto key_cache = find_parameter_by_name(model, "key_cache");
    auto value_cache = find_parameter_by_name(model, "value_cache");
    ASSERT_NE(key_cache, nullptr);
    ASSERT_NE(value_cache, nullptr);
    ASSERT_EQ(key_cache->get_partial_shape().rank().get_length(), 4);
    ASSERT_EQ(value_cache->get_partial_shape().rank().get_length(), 4);
    EXPECT_EQ(key_cache->get_partial_shape()[2].get_length(), key_block_size);
    EXPECT_EQ(value_cache->get_partial_shape()[3].get_length(), value_head_size);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         PagedAttentionAccuracyKvCacheTest,
                         testing::Values(
                             // u8: key block 16 + one fp16 scale/zp pair (4 bytes) per 16 tokens; value head 64 + 4 bytes of per-token scale/zp.
                             AccuracyKvCacheParams{ov::element::u8, ov::element::f16, 20, 68},
                             // u4: key block 16 / 2 packed + 4 bytes; value head 64 / 2 aligned to 16 + 4 bytes.
                             AccuracyKvCacheParams{ov::element::u4, ov::element::f16, 12, 36},
                             // The scale/zp size follows the key type the kernel sees after ConvertPrecision. An f64 key is converted to f32
                             // by a Convert in front of the PagedAttention op, so the pass has to read it when it runs, not when it is registered:
                             // key block 16 + 8 bytes (f32 scale/zp pair), value head 64 + 8 bytes.
                             AccuracyKvCacheParams{ov::element::u8, ov::element::f64, 24, 72}));

// The conv/GDN/SSM state tables are typed by the inference precision too: in ACCURACY mode they have to follow the model's
// activation type instead of staying undefined.
using AccuracyStateTableParams = std::tuple<StateOp, ov::element::Type>;

class PagedStateTableAccuracyTest : public testing::TestWithParam<AccuracyStateTableParams> {};

TEST_P(PagedStateTableAccuracyTest, StateTableFollowsActivationType) {
    const auto& [op, activation_type] = GetParam();
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    std::shared_ptr<v0::Parameter> state_table;
    auto model = create_state_op_model(op, activation_type, state_table);

    auto config = get_test_default_config(engine);
    config.set_user_property(ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY));
    config.finalize(context.get(), model.get());
    ASSERT_EQ(config.get_inference_precision(), ov::element::dynamic);

    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);

    ASSERT_NE(state_table, nullptr);
    EXPECT_EQ(state_table->get_element_type(), activation_type);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         PagedStateTableAccuracyTest,
                         testing::Combine(testing::Values(StateOp::CONV, StateOp::GDN, StateOp::SSM), testing::Values(ov::element::f16, ov::element::f32)));

// The ConvertPagedAttnInputs callbacks take the activation type of a model from its paged ops.
TEST(PagedOpsActivationTypeTest, FollowsTheActivationInputOfThePagedOp) {
    for (const auto type : {ov::element::f16, ov::element::f32, ov::element::bf16}) {
        EXPECT_EQ(ov::intel_gpu::get_paged_ops_activation_type(*create_paged_attention_model(false, false, type)), type);
        for (const auto op : {StateOp::CONV, StateOp::GDN, StateOp::SSM}) {
            std::shared_ptr<v0::Parameter> state_table;
            const auto model = create_state_op_model(op, type, state_table);
            EXPECT_EQ(ov::intel_gpu::get_paged_ops_activation_type(*model), type);
        }
    }
}

TEST(PagedOpsActivationTypeTest, RejectsPagedOpsWithDifferentActivationTypes) {
    std::shared_ptr<v0::Parameter> state_table;
    const auto pa_model = create_paged_attention_model(false, false, ov::element::f16);
    const auto state_model = create_state_op_model(StateOp::SSM, ov::element::f32, state_table);
    ParameterVector parameters = pa_model->get_parameters();
    const auto state_parameters = state_model->get_parameters();
    parameters.insert(parameters.end(), state_parameters.begin(), state_parameters.end());
    const auto mixed =
        std::make_shared<Model>(OutputVector{pa_model->get_results()[0]->input_value(0), state_model->get_results()[0]->input_value(0)}, parameters);
    OV_EXPECT_THROW(ov::intel_gpu::get_paged_ops_activation_type(*mixed), ov::Exception, testing::HasSubstr("must share one activation type"));
}

TEST(PagedOpsActivationTypeTest, IsDynamicWithoutPagedOps) {
    const auto input = std::make_shared<v0::Parameter>(element::f16, PartialShape{-1, 8});
    const auto model = std::make_shared<Model>(OutputVector{input}, ParameterVector{input});
    EXPECT_EQ(ov::intel_gpu::get_paged_ops_activation_type(*model), ov::element::dynamic);
}

static std::optional<ov::Shape> infer_reshape(const ov::Shape& data_shape, const std::vector<int64_t>& target, bool special_zero) {
    try {
        const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, data_shape);
        const auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{target.size()}, target);
        return std::make_shared<ov::op::v1::Reshape>(data, pattern, special_zero)->get_output_shape(0);
    } catch (const ov::Exception&) {
        return std::nullopt;
    }
}

class NormalizeMoEOutputReshapeTest : public testing::TestWithParam<std::tuple<bool, bool, int>> {};

TEST_P(NormalizeMoEOutputReshapeTest, ResolvesAxisCopies) {
    const auto [compressed, swapped, target_kind] = GetParam();
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8});
    const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 2});
    const auto weights = ov::op::v0::Constant::create(compressed ? ov::element::u8 : ov::element::f16, ov::Shape{3, 8, 8}, {1});
    std::shared_ptr<ov::Node> gemm;
    if (compressed) {
        gemm = std::make_shared<ov::op::internal::GatherMatmulCompressed>(input,
                                                                          weights,
                                                                          indices,
                                                                          ov::op::v0::Constant::create(ov::element::f16, ov::Shape{0}, std::vector<float>{}),
                                                                          ov::op::v0::Constant::create(ov::element::f16, ov::Shape{3, 8, 1}, {1}),
                                                                          ov::op::v0::Constant::create(ov::element::u8, ov::Shape{3, 8, 1}, {0}));
    } else {
        gemm = std::make_shared<ov::op::internal::GatherMatmul>(input, weights, indices);
    }
    const auto routing = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 1});
    auto product = std::make_shared<ov::op::v1::Multiply>(swapped ? routing : gemm, swapped ? gemm : routing);
    if (target_kind == 7) {
        product = std::make_shared<ov::op::v1::Multiply>(routing, input);
    } else if (target_kind == 10) {
        product = std::make_shared<ov::op::v1::Multiply>(gemm, gemm);
    }
    const auto reduction = std::make_shared<ov::op::v1::ReduceSum>(product, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}), false);
    ov::ParameterVector parameters{input, indices, routing};
    ov::Output<ov::Node> target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 8});
    if (target_kind == 1) {
        target = std::make_shared<ov::op::v8::Slice>(ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {3, 0, 8}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3}),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    } else if (target_kind == 2) {
        const auto shape_parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2});
        target = shape_parameter;
        parameters.push_back(shape_parameter);
    } else if (target_kind >= 3 && target_kind <= 5) {
        const int64_t second = target_kind == 3 ? -1 : target_kind == 4 ? 0 : 4;
        target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, second});
    } else if (target_kind == 8) {
        target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 0});
    } else if (target_kind == 9) {
        target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 8});
    }
    const auto reshape = std::make_shared<ov::op::v1::Reshape>(reduction, target, target_kind != 6);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{reshape}, parameters);
    const auto original_shape = reshape->get_output_partial_shape(0);
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::NormalizeMoEOutputReshape>();
    manager.run_passes(model);
    const bool normalized = target_kind <= 5 || target_kind == 8;
    EXPECT_EQ(reshape->get_special_zero(), normalized ? false : target_kind != 6);
    if (target_kind == 0 || target_kind == 1 || target_kind == 3 || target_kind == 4 || target_kind == 8) {
        const auto value = ov::as_type_ptr<ov::op::v0::Constant>(reshape->get_input_node_shared_ptr(1));
        ASSERT_NE(value, nullptr);
        EXPECT_EQ(value->cast_vector<int64_t>(), (std::vector<int64_t>{-1, 8}));
        EXPECT_EQ(reshape->get_output_partial_shape(0), original_shape);
    } else if (normalized) {
        const auto select = ov::as_type_ptr<ov::op::v1::Select>(reshape->get_input_node_shared_ptr(1));
        ASSERT_NE(select, nullptr);
        EXPECT_EQ(select->input_value(2), target);
        ov::ParameterVector shape_parameters{indices, routing};
        ov::TensorVector inputs{ov::Tensor(ov::element::i32, {4, 2}), ov::Tensor(ov::element::f16, {2, 4, 1})};
        if (target_kind == 2) {
            shape_parameters.push_back(parameters.back());
            inputs.emplace_back(ov::element::i64, ov::Shape{2});
            inputs.back().data<int64_t>()[0] = 0;
            inputs.back().data<int64_t>()[1] = 8;
        }
        const auto shape_model = std::make_shared<ov::Model>(ov::OutputVector{select}, shape_parameters);
        for (const auto& node : shape_model->get_ordered_ops()) {
            EXPECT_FALSE(ov::is_type<ov::op::internal::GatherMatmul>(node));
            EXPECT_FALSE(ov::is_type<ov::op::internal::GatherMatmulCompressed>(node));
        }
        ov::TensorVector outputs{ov::Tensor(ov::element::i64, {2})};
        ASSERT_TRUE(shape_model->evaluate(outputs, inputs));
        EXPECT_EQ(outputs[0].data<int64_t>()[0], 4);
        EXPECT_EQ(outputs[0].data<int64_t>()[1], target_kind == 5 ? 4 : 8);
    } else {
        EXPECT_EQ(reshape->input_value(1), target);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, NormalizeMoEOutputReshapeTest, testing::Combine(testing::Bool(), testing::Bool(), testing::Range(0, 11)));

TEST(NormalizeMoEOutputReshapeTest, ResolvesDynamicHiddenSizeAndTarget) {
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8});
    const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 2});
    const auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{3, -1, 8});
    const auto gemm = std::make_shared<ov::op::internal::GatherMatmul>(input, weights, indices);
    const auto routing = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 1});
    const auto product = std::make_shared<ov::op::v1::Multiply>(gemm, routing);
    const auto reduction = std::make_shared<ov::op::v1::ReduceSum>(product, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}), false);
    const auto target = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2});
    const auto reshape = std::make_shared<ov::op::v1::Reshape>(reduction, target, true);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{reshape}, ov::ParameterVector{input, weights, indices, routing, target});
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::NormalizeMoEOutputReshape>();
    manager.run_passes(model);
    EXPECT_FALSE(reshape->get_special_zero());
    const auto shape_model = std::make_shared<ov::Model>(ov::OutputVector{reshape->input_value(1)}, ov::ParameterVector{weights, indices, routing, target});
    for (const auto& node : shape_model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<ov::op::internal::GatherMatmul>(node));
    }
    for (const auto& [tokens, routing_tokens, hidden] : std::vector<std::tuple<size_t, size_t, size_t>>{{4, 4, 8}, {1, 4, 8}, {4, 1, 8}, {0, 1, 8}, {1, 0, 8}, {4, 4, 0}}) {
        for (const auto& values : std::vector<std::vector<int32_t>>{{0, 0}, {-1, 0}, {0, -1}, {2, 16}}) {
            ov::TensorVector inputs{ov::Tensor(ov::element::f16, {3, hidden, 8}),
                                    ov::Tensor(ov::element::i32, {tokens, 2}),
                                    ov::Tensor(ov::element::f16, {2, routing_tokens, 1}),
                                    ov::Tensor(ov::element::i32, {2})};
            std::copy(values.begin(), values.end(), inputs.back().data<int32_t>());
            ov::TensorVector outputs{ov::Tensor(shape_model->get_output_element_type(0), {2})};
            ASSERT_TRUE(shape_model->evaluate(outputs, inputs));
            const ov::Shape original_shape{tokens == 1 ? routing_tokens : tokens, hidden};
            const auto resolved = ov::op::v0::Constant(outputs[0]).cast_vector<int64_t>();
            EXPECT_EQ(infer_reshape(original_shape, resolved, false),
                      infer_reshape(original_shape, {values[0], values[1]}, true));
        }
    }
}

class NormalizeMoEOutputReshapeTargetTypeTest : public testing::TestWithParam<ov::element::Type> {};

TEST_P(NormalizeMoEOutputReshapeTargetTypeTest, SupportsIntegralTargetTypes) {
    const auto type = GetParam();
    for (const bool constant_target : {true, false}) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8});
        const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 2});
        const auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{3, 8, 8}, {1});
        const auto gemm = std::make_shared<ov::op::internal::GatherMatmul>(input, weights, indices);
        const auto routing = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 1});
        const auto product = std::make_shared<ov::op::v1::Multiply>(gemm, routing);
        const auto reduction = std::make_shared<ov::op::v1::ReduceSum>(product, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}), false);
        ov::ParameterVector parameters{input, indices, routing};
        ov::Output<ov::Node> target = ov::op::v0::Constant::create(type, ov::Shape{2}, {0, 8});
        if (!constant_target) {
            const auto shape_parameter = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{2});
            target = shape_parameter;
            parameters.push_back(shape_parameter);
        }
        const auto reshape = std::make_shared<ov::op::v1::Reshape>(reduction, target, true);
        const auto original_shape = reshape->get_output_partial_shape(0);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{reshape}, parameters);
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::NormalizeMoEOutputReshape>();
        ASSERT_NO_THROW(manager.run_passes(model));
        EXPECT_FALSE(reshape->get_special_zero());
        EXPECT_EQ(reshape->get_output_partial_shape(0), original_shape);
        ov::ParameterVector shape_parameters{indices, routing};
        ov::TensorVector inputs{ov::Tensor(ov::element::i32, {4, 2}), ov::Tensor(ov::element::f16, {2, 4, 1})};
        const auto target_value = ov::op::v0::Constant::create(type, ov::Shape{2}, {0, 8});
        if (!constant_target) {
            shape_parameters.push_back(parameters.back());
            inputs.push_back(target_value->get_tensor_view());
        }
        const auto shape_model = std::make_shared<ov::Model>(ov::OutputVector{reshape->input_value(1)}, shape_parameters);
        ov::TensorVector outputs{ov::Tensor(shape_model->get_output_element_type(0), {2})};
        ASSERT_TRUE(shape_model->evaluate(outputs, inputs));
        const auto resolved = ov::op::v0::Constant(outputs[0]).cast_vector<int64_t>();
        EXPECT_EQ(infer_reshape(ov::Shape{4, 8}, resolved, false), (std::optional<ov::Shape>{ov::Shape{4, 8}}));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         NormalizeMoEOutputReshapeTargetTypeTest,
                         testing::Values(ov::element::i8, ov::element::i16, ov::element::i32, ov::element::i64, ov::element::u8, ov::element::u32));

// The K page is token-major on every device, for every kind of page and inference precision (paged_attention.hpp):
// the key_cache shape ConvertPagedAttnInputs gives a synthetic PA model through the real pipeline on the test device.
// Run with --device_suffix for each GPU.
struct KCacheLayoutParams {
    ov::element::Type kv_cache_precision;
    ov::internal::CacheQuantMode key_cache_quant_mode;
    bool with_alibi;
    bool with_qq_bias;
    ov::element::Type inference_precision = ov::element::f16;
};

class PagedAttentionKCacheLayoutPipelineTest : public testing::TestWithParam<KCacheLayoutParams> {};

TEST_P(PagedAttentionKCacheLayoutPipelineTest, PageIsTokenMajor) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = create_paged_attention_model(p.with_alibi, p.with_qq_bias);

    auto config = get_test_default_config(engine);
    config.set_user_property(ov::hint::kv_cache_precision(p.kv_cache_precision));
    config.set_user_property(ov::hint::inference_precision(p.inference_precision));
    config.set_user_property(ov::internal::key_cache_quant_mode(p.key_cache_quant_mode));
    config.finalize(context.get(), model.get());
    ASSERT_EQ(config.get_key_cache_quant_mode(), p.key_cache_quant_mode);

    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);

    auto key_cache = find_parameter_by_name(model, "key_cache");
    ASSERT_NE(key_cache, nullptr);
    const auto key_shape = key_cache->get_partial_shape();
    ASSERT_TRUE(key_shape.rank().is_static());
    ASSERT_EQ(key_shape.rank().get_length(), 4);

    const bool by_channel = p.kv_cache_precision.is_integral() && p.key_cache_quant_mode == ov::internal::CacheQuantMode::BY_CHANNEL;

    // The comp is in the inference precision: i8 BY_CHANNEL keeps a (scale, zp) pair per channel after 16 tokens, u4
    // packs a channel's 16 tokens into 8 bytes, i8 BY_TOKEN appends per-token pairs along the head dim.
    const int64_t comp = 2 * static_cast<int64_t>(p.inference_precision.size());
    int64_t block = 16;
    int64_t head = 64;
    if (by_channel) {
        block = (p.kv_cache_precision == ov::element::u4 ? 8 : 16) + comp;
    } else if (p.kv_cache_precision == ov::element::i8) {
        head = 64 + comp;
    }
    EXPECT_TRUE(key_shape[0].is_dynamic());
    EXPECT_EQ(key_shape[1].get_length(), 2);
    EXPECT_EQ(key_shape[2].get_length(), block) << "key_cache " << key_shape;
    EXPECT_EQ(key_shape[3].get_length(), head) << "key_cache " << key_shape;
}

INSTANTIATE_TEST_SUITE_P(smoke_PagedAttentionKCacheLayout,
                         PagedAttentionKCacheLayoutPipelineTest,
                         testing::Values(KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL, false, false},
                                         KCacheLayoutParams{ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL, false, false},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL, true, false},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL, false, true},
                                         KCacheLayoutParams{ov::element::u4, ov::internal::CacheQuantMode::BY_CHANNEL, true, false},
                                         KCacheLayoutParams{ov::element::f16, ov::internal::CacheQuantMode::BY_CHANNEL, false, false},
                                         KCacheLayoutParams{ov::element::f16, ov::internal::CacheQuantMode::BY_CHANNEL, true, true},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN, false, false},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN, true, true},
                                         KCacheLayoutParams{ov::element::f32, ov::internal::CacheQuantMode::BY_TOKEN, false, false, ov::element::f32},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_TOKEN, false, false, ov::element::f32},
                                         KCacheLayoutParams{ov::element::i8, ov::internal::CacheQuantMode::BY_CHANNEL, false, false, ov::element::f32}));

}  // namespace ov::test::intel_gpu

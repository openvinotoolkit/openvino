// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/xml_util/xml_serialize_util.hpp"
#include "transformations.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

using namespace intel_npu;

namespace {

constexpr int64_t NUM_Q_HEADS = 4;
constexpr int64_t NUM_KV_HEADS = 2;
constexpr int64_t QK_HEAD_SIZE = 32;
constexpr int64_t V_HEAD_SIZE = 64;

constexpr size_t KEY_CACHE_PORT = 3;
constexpr size_t VALUE_CACHE_PORT = 4;

std::shared_ptr<ov::op::v0::Parameter> make_parameter(ov::element::Type type, const ov::PartialShape& shape) {
    return std::make_shared<ov::op::v0::Parameter>(type, shape);
}

// One PagedAttention node with the caches as OpenVINO's SDPAToPagedAttention leaves them: dynamic type and shape.
std::shared_ptr<ov::Model> make_paged_attention_model() {
    const auto dyn = ov::PartialShape{ov::Dimension::dynamic()};
    const auto i32 = ov::element::i32;
    ov::ParameterVector parameters;
    const auto parameter = [&](ov::element::Type type, const ov::PartialShape& shape) {
        auto node = make_parameter(type, shape);
        parameters.push_back(node);
        return node;
    };

    const ov::OutputVector inputs{
        parameter(ov::element::f32, {-1, NUM_Q_HEADS * QK_HEAD_SIZE}),              // query
        parameter(ov::element::f32, {-1, NUM_KV_HEADS * QK_HEAD_SIZE}),             // key
        parameter(ov::element::f32, {-1, NUM_KV_HEADS * V_HEAD_SIZE}),              // value
        parameter(ov::element::dynamic, ov::PartialShape::dynamic(4)),              // key_cache
        parameter(ov::element::dynamic, ov::PartialShape::dynamic(4)),              // value_cache
        parameter(i32, dyn),                                                        // past_lens
        parameter(i32, dyn),                                                        // subsequence_begins
        parameter(i32, dyn),                                                        // block_indices
        parameter(i32, dyn),                                                        // block_indices_begins
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f}),        // scale
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),                        // sliding_window
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {}),           // alibi_slopes
        parameter(i32, ov::PartialShape{}),                                         // max_context_len
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),                        // score_aggregation_window
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),                        // rotated_block_indices
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),                        // rotation_deltas
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {}),           // rotation_trig_lut
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {}),           // xattention_threshold
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),                        // xattention_block_size
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),                        // xattention_stride
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0, 0, 0, 0}, {}),  // sinks
        ov::op::v0::Constant::create(i32, ov::Shape{}, {0}),                        // adaptive_rkv_start_size
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),                        // adaptive_rkv_evictable_sizes
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),  // adaptive_rkv_diversity_block_set_indices
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),  // adaptive_rkv_diversity_block_set_indices_begins
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),  // token_type_ids
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, {}),  // qq_bias
        ov::op::v0::Constant::create(i32, ov::Shape{0}, {}),              // qq_bias_begins
    };
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(inputs);
    pa->get_rt_info()["num_k_heads"] = static_cast<size_t>(NUM_KV_HEADS);
    pa->get_rt_info()["k_head_size"] = static_cast<size_t>(QK_HEAD_SIZE);
    pa->get_rt_info()["num_v_heads"] = static_cast<size_t>(NUM_KV_HEADS);
    pa->get_rt_info()["v_head_size"] = static_cast<size_t>(V_HEAD_SIZE);

    auto result = std::make_shared<ov::op::v0::Result>(pa->output(0));
    return std::make_shared<ov::Model>(ov::ResultVector{result}, parameters, "paged_attention_model");
}

std::shared_ptr<const ov::op::PagedAttentionExtension> find_paged_attention(
    const std::shared_ptr<const ov::Model>& model) {
    for (const auto& op : model->get_ops()) {
        if (const auto pa = ov::as_type_ptr<const ov::op::PagedAttentionExtension>(op)) {
            return pa;
        }
    }
    return nullptr;
}

std::string user_data(const ov::Node& node, const std::string& key) {
    const auto& rtInfo = node.get_rt_info();
    const auto it = rtInfo.find(ov::util::rt_info_get_user_name(key));
    return it == rtInfo.end() ? std::string() : it->second.as<std::string>();
}

void type_cache(const std::shared_ptr<ov::Model>& model, size_t port, const ov::PartialShape& shape) {
    const auto pa = find_paged_attention(model);
    const auto cache = ov::as_type_ptr<ov::op::v0::Parameter>(pa->get_input_node_shared_ptr(port));
    cache->set_element_type(ov::element::f16);
    cache->set_partial_shape(shape);
    model->validate_nodes_and_infer_types();
}

TEST(ConvertPagedAttentionInputsTest, CachesTakeTheNpuLayout) {
    const auto converted = convert_paged_attention_inputs(make_paged_attention_model());
    const auto pa = find_paged_attention(converted);
    ASSERT_NE(pa, nullptr);

    const auto keyCache = pa->get_input_node_shared_ptr(KEY_CACHE_PORT);
    const auto valueCache = pa->get_input_node_shared_ptr(VALUE_CACHE_PORT);
    EXPECT_EQ(keyCache->get_element_type(), ov::element::f16);
    EXPECT_EQ(valueCache->get_element_type(), ov::element::f16);
    EXPECT_EQ(keyCache->get_output_partial_shape(0), ov::PartialShape({-1, NUM_KV_HEADS, 64, QK_HEAD_SIZE}));
    EXPECT_EQ(valueCache->get_output_partial_shape(0), ov::PartialShape({-1, NUM_KV_HEADS, V_HEAD_SIZE, 64}));
    EXPECT_TRUE(ov::is_keep_const_precision(keyCache));
    EXPECT_TRUE(ov::is_keep_const_precision(valueCache));
    EXPECT_EQ(user_data(*pa, "key_cache_dim_order"), "0,1,2,3");
    EXPECT_EQ(user_data(*pa, "value_cache_dim_order"), "0,1,3,2");
}

TEST(ConvertPagedAttentionInputsTest, OriginalModelIsUnchanged) {
    const auto model = make_paged_attention_model();
    const auto converted = convert_paged_attention_inputs(model);
    EXPECT_NE(converted, model);

    const auto pa = find_paged_attention(model);
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->get_input_element_type(KEY_CACHE_PORT), ov::element::dynamic);
    EXPECT_TRUE(pa->get_input_partial_shape(VALUE_CACHE_PORT).is_dynamic());
    EXPECT_TRUE(user_data(*pa, "value_cache_dim_order").empty());
}

// The caller owns the caches it typed: the compiler checks their layout, and rejects one it does not support.
TEST(ConvertPagedAttentionInputsTest, CallerTypedCachesAreKept) {
    const auto model = make_paged_attention_model();
    const ov::PartialShape cpuLikeValueCache{-1, NUM_KV_HEADS, 32, V_HEAD_SIZE};
    type_cache(model, KEY_CACHE_PORT, {-1, NUM_KV_HEADS, 32, QK_HEAD_SIZE});
    type_cache(model, VALUE_CACHE_PORT, cpuLikeValueCache);
    const auto pa = std::const_pointer_cast<ov::op::PagedAttentionExtension>(find_paged_attention(model));
    ov::util::rt_info_set_user_data(pa->get_rt_info(), "value_cache_dim_order", "0,1,2,3");

    EXPECT_EQ(convert_paged_attention_inputs(model), model);
    EXPECT_EQ(pa->get_input_partial_shape(VALUE_CACHE_PORT), cpuLikeValueCache);
    EXPECT_EQ(user_data(*pa, "value_cache_dim_order"), "0,1,2,3");
    EXPECT_TRUE(user_data(*pa, "key_cache_dim_order").empty());
}

TEST(ConvertPagedAttentionInputsTest, OnlyUntypedCacheIsConverted) {
    const auto model = make_paged_attention_model();
    const ov::PartialShape keyCache{-1, NUM_KV_HEADS, 32, QK_HEAD_SIZE};
    type_cache(model, KEY_CACHE_PORT, keyCache);

    const auto converted = convert_paged_attention_inputs(model);
    const auto pa = find_paged_attention(converted);
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->get_input_element_type(KEY_CACHE_PORT), ov::element::f16);
    EXPECT_EQ(pa->get_input_partial_shape(KEY_CACHE_PORT), keyCache);
    EXPECT_EQ(pa->get_input_element_type(VALUE_CACHE_PORT), ov::element::f16);
    EXPECT_EQ(pa->get_input_partial_shape(VALUE_CACHE_PORT), ov::PartialShape({-1, NUM_KV_HEADS, V_HEAD_SIZE, 64}));
    EXPECT_TRUE(user_data(*pa, "key_cache_dim_order").empty());
    EXPECT_EQ(user_data(*pa, "value_cache_dim_order"), "0,1,3,2");
}

TEST(ConvertPagedAttentionInputsTest, ModelWithoutPagedAttentionIsReturnedAsIs) {
    auto param = make_parameter(ov::element::f32, {1, 3, 16, 32});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "relu");

    EXPECT_EQ(convert_paged_attention_inputs(model), model);
}

// After the conversion every dynamic dim of a PagedAttention model is dim 0, which alone would mean plugin batching.
TEST(PagedAttentionModeSelectionTest, ConvertedModelSelectsHostCompile) {
    const auto converted = convert_paged_attention_inputs(make_paged_attention_model());
    ASSERT_TRUE(has_paged_attention(converted));
    ASSERT_FALSE(batch_helpers::checkModelDynamicDims(converted));

    EXPECT_TRUE(should_use_host_compile_interpreter(converted, ov::intel_npu::CompilerType::PLUGIN, false, false));
}

TEST(PagedAttentionModeSelectionTest, ExplicitCompilationModeIsNotOverridden) {
    const auto converted = convert_paged_attention_inputs(make_paged_attention_model());

    EXPECT_FALSE(should_use_host_compile_interpreter(converted, ov::intel_npu::CompilerType::PLUGIN, true, false));
}

TEST(PagedAttentionModeSelectionTest, NonPluginCompilerDoesNotSelectHostCompile) {
    const auto converted = convert_paged_attention_inputs(make_paged_attention_model());

    EXPECT_FALSE(should_use_host_compile_interpreter(converted, ov::intel_npu::CompilerType::DRIVER, false, false));
}

TEST(PagedAttentionCacheInputsTest, CacheParametersAreInPlaceInputs) {
    const auto converted = convert_paged_attention_inputs(make_paged_attention_model());

    EXPECT_EQ(get_paged_attention_cache_inputs(converted), (std::vector<uint32_t>{3, 4}));
}

// A reader layer takes the caches of the layer that writes them: each cache input is listed once.
TEST(PagedAttentionCacheInputsTest, SharedCachesAreListedOnce) {
    const auto model = make_paged_attention_model();
    const auto writer = find_paged_attention(model);
    const auto reader = writer->clone_with_new_inputs(writer->input_values());
    model->add_results({std::make_shared<ov::op::v0::Result>(reader->output(0))});

    EXPECT_EQ(get_paged_attention_cache_inputs(model), (std::vector<uint32_t>{3, 4}));
}

TEST(PagedAttentionCacheInputsTest, ModelWithoutPagedAttentionHasNone) {
    auto param = make_parameter(ov::element::f32, {1, 3, 16, 32});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "relu");

    EXPECT_TRUE(get_paged_attention_cache_inputs(model).empty());
}

// Compiled offline, so the test needs no device.
// E#244289: the prebuilt compiler in download_compiler_libs.cmake has no PagedAttention support, so the test stays
// disabled until that pin moves past it.
TEST(PagedAttentionRuntimeModelTest, DISABLED_BlockSizeIsPublishedAfterCompile) {
    const auto model = make_paged_attention_model();
    for (size_t port : {size_t{0}, size_t{1}, size_t{2}}) {
        const auto activation = ov::as_type_ptr<ov::op::v0::Parameter>(model->input(port).get_node_shared_ptr());
        activation->set_element_type(ov::element::f16);
    }
    model->validate_nodes_and_infer_types();

    ov::Core core;
    const auto compiledModel =
        core.compile_model(model, "NPU", {{ov::intel_npu::platform.name(), ov::intel_npu::Platform::NPU5010}});
    const auto runtimeModel = compiledModel.get_runtime_model();
    ASSERT_TRUE(runtimeModel->has_rt_info(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE));
    EXPECT_EQ(runtimeModel->get_rt_info<size_t>(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE),
              PAGED_ATTENTION_BLOCK_SIZE);
}

TEST(PagedAttentionRuntimeModelTest, ModelWithoutPagedAttentionHasNoBlockSize) {
    auto param = make_parameter(ov::element::f32, {1, 3, 16, 32});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "relu");

    ov::Core core;
    const auto compiledModel =
        core.compile_model(model, "NPU", {{ov::intel_npu::platform.name(), ov::intel_npu::Platform::NPU5010}});
    EXPECT_FALSE(compiledModel.get_runtime_model()->has_rt_info(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE));
}

TEST(PagedAttentionModeSelectionTest, ModelWithoutPagedAttentionIsNotDetected) {
    auto param = make_parameter(ov::element::f32, {-1, 3, 16, 32});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "relu");

    EXPECT_FALSE(has_paged_attention(model));
    EXPECT_FALSE(should_use_host_compile_interpreter(model, ov::intel_npu::CompilerType::PLUGIN, false, false));
}

}  // namespace

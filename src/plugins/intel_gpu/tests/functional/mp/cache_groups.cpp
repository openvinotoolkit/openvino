// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/test_constants.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

std::shared_ptr<ov::op::v0::Parameter> make_param(const std::string& name,
                                                  ov::element::Type et,
                                                  const ov::PartialShape& shape,
                                                  ov::ParameterVector& params) {
    auto param = std::make_shared<ov::op::v0::Parameter>(et, shape);
    param->set_friendly_name(name);
    param->output(0).set_names({name});
    params.push_back(param);
    return param;
}

struct SharedLAMetadata {
    std::shared_ptr<ov::op::v0::Parameter> subsequence_begins;
    std::shared_ptr<ov::op::v0::Parameter> block_indices;
    std::shared_ptr<ov::op::v0::Parameter> block_indices_begins;
    std::shared_ptr<ov::op::v0::Parameter> past_lens;
    std::shared_ptr<ov::op::v0::Parameter> cache_interval;
};

SharedLAMetadata make_la_metadata(ov::ParameterVector& params,
                                  const std::shared_ptr<ov::op::v0::Parameter>& shared_subsequence_begins = nullptr) {
    SharedLAMetadata meta;
    meta.subsequence_begins = shared_subsequence_begins
                                  ? shared_subsequence_begins
                                  : make_param("subsequence_begins", ov::element::i32, ov::PartialShape{-1}, params);
    meta.block_indices = make_param("la.block_indices", ov::element::i32, ov::PartialShape{-1}, params);
    meta.block_indices_begins = make_param("la.block_indices_begins", ov::element::i32, ov::PartialShape{-1}, params);
    meta.past_lens = make_param("la.past_lens", ov::element::i32, ov::PartialShape{-1}, params);
    meta.cache_interval = make_param("la.cache_interval", ov::element::i32, ov::PartialShape{-1}, params);
    return meta;
}

struct SharedPAMetadata {
    std::shared_ptr<ov::op::v0::Parameter> past_lens;
    std::shared_ptr<ov::op::v0::Parameter> subsequence_begins;
    std::shared_ptr<ov::op::v0::Parameter> block_indices;
    std::shared_ptr<ov::op::v0::Parameter> block_indices_begins;
    std::shared_ptr<ov::op::v0::Parameter> max_context_len;
};

SharedPAMetadata make_pa_metadata(ov::ParameterVector& params) {
    SharedPAMetadata meta;
    meta.past_lens = make_param("past_lens", ov::element::i32, ov::PartialShape{-1}, params);
    meta.subsequence_begins = make_param("subsequence_begins", ov::element::i32, ov::PartialShape{-1}, params);
    meta.block_indices = make_param("block_indices", ov::element::i32, ov::PartialShape{-1}, params);
    meta.block_indices_begins = make_param("block_indices_begins", ov::element::i32, ov::PartialShape{-1}, params);
    meta.max_context_len = make_param("max_context_len", ov::element::i32, ov::PartialShape{}, params);
    return meta;
}

std::shared_ptr<ov::Node> add_paged_attention(size_t layer,
                                              size_t num_heads,
                                              size_t num_kv_heads,
                                              size_t head_dim,
                                              const SharedPAMetadata& meta,
                                              ov::ParameterVector& params) {
    const auto suffix = std::to_string(layer);
    auto q = make_param("pa_q." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_heads * head_dim)},
                        params);
    auto k = make_param("pa_k." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_kv_heads * head_dim)},
                        params);
    auto v = make_param("pa_v." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_kv_heads * head_dim)},
                        params);
    auto key_cache = make_param("key_cache." + suffix, ov::element::dynamic, ov::PartialShape::dynamic(), params);
    auto value_cache = make_param("value_cache." + suffix, ov::element::dynamic, ov::PartialShape::dynamic(), params);

    auto scalar_i32 = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
    };
    auto empty_i32 = []() {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    };
    auto empty_f32 = []() {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
    };

    const ov::OutputVector args{
        q,
        k,
        v,
        key_cache,
        value_cache,
        meta.past_lens,
        meta.subsequence_begins,
        meta.block_indices,
        meta.block_indices_begins,
        ov::op::v0::Constant::create(ov::element::f32,
                                     ov::Shape{},
                                     std::vector<float>{1.0f / std::sqrt(static_cast<float>(head_dim))}),
        scalar_i32(0),
        empty_f32(),
        meta.max_context_len,
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_f32(),
        empty_f32(),
        scalar_i32(0),
        scalar_i32(0),
        empty_f32(),
        scalar_i32(0),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),
        empty_i32(),
    };

    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(args);
    pa->set_friendly_name("paged_attention." + suffix);
    pa->get_rt_info()["num_k_heads"] = num_kv_heads;
    pa->get_rt_info()["num_v_heads"] = num_kv_heads;
    pa->get_rt_info()["k_head_size"] = head_dim;
    pa->get_rt_info()["v_head_size"] = head_dim;
    return pa;
}

std::shared_ptr<ov::Node> add_paged_causal_conv1d(size_t layer,
                                                  size_t hidden_size,
                                                  size_t kernel_taps,
                                                  const SharedLAMetadata& meta,
                                                  ov::ParameterVector& params) {
    const auto suffix = std::to_string(layer);
    auto embeds = make_param("conv_in." + suffix,
                             ov::element::f32,
                             ov::PartialShape{-1, static_cast<int64_t>(hidden_size)},
                             params);
    auto state = make_param("conv_state_table." + suffix,
                            ov::element::dynamic,
                            ov::PartialShape{-1, static_cast<int64_t>(hidden_size), static_cast<int64_t>(kernel_taps)},
                            params);
    auto weight = ov::op::v0::Constant::create(ov::element::f32,
                                               ov::Shape{hidden_size, 1, kernel_taps},
                                               std::vector<float>(hidden_size * kernel_taps, 0.1f));
    auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden_size}, std::vector<float>(hidden_size, 0.0f));
    auto conv = std::make_shared<ov::op::internal::PagedCausalConv1D>(embeds,
                                                                      state,
                                                                      weight,
                                                                      bias,
                                                                      meta.subsequence_begins,
                                                                      meta.block_indices,
                                                                      meta.block_indices_begins,
                                                                      meta.past_lens,
                                                                      meta.cache_interval,
                                                                      /*dilation=*/1);
    conv->set_friendly_name("paged_causal_conv1d." + suffix);
    return conv;
}

std::shared_ptr<ov::Node> add_paged_gated_delta_net(size_t layer,
                                                    size_t qk_heads,
                                                    size_t v_heads,
                                                    size_t qk_head_dim,
                                                    size_t v_head_dim,
                                                    const SharedLAMetadata& meta,
                                                    ov::ParameterVector& params) {
    const auto suffix = std::to_string(layer);
    auto q = make_param("gdn_q." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(qk_heads), static_cast<int64_t>(qk_head_dim)},
                        params);
    auto k = make_param("gdn_k." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(qk_heads), static_cast<int64_t>(qk_head_dim)},
                        params);
    auto v = make_param("gdn_v." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(v_heads), static_cast<int64_t>(v_head_dim)},
                        params);
    auto state = make_param("gated_delta_state_table." + suffix,
                            ov::element::dynamic,
                            ov::PartialShape{-1,
                                             static_cast<int64_t>(v_heads),
                                             static_cast<int64_t>(v_head_dim),
                                             static_cast<int64_t>(qk_head_dim)},
                            params);
    auto gate = make_param("gdn_gate." + suffix,
                           ov::element::f32,
                           ov::PartialShape{-1, static_cast<int64_t>(v_heads)},
                           params);
    auto beta = make_param("gdn_beta." + suffix,
                           ov::element::f32,
                           ov::PartialShape{-1, static_cast<int64_t>(v_heads)},
                           params);

    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(q,
                                                                      k,
                                                                      v,
                                                                      state,
                                                                      gate,
                                                                      beta,
                                                                      meta.subsequence_begins,
                                                                      meta.block_indices,
                                                                      meta.block_indices_begins,
                                                                      meta.past_lens,
                                                                      meta.cache_interval,
                                                                      /*use_qk_l2norm=*/true);
    gdn->set_friendly_name("paged_gated_delta_net." + suffix);
    return gdn;
}

std::shared_ptr<ov::Node> add_paged_selective_ssm(size_t layer,
                                                  size_t num_heads,
                                                  size_t num_groups,
                                                  size_t head_dim,
                                                  size_t state_size,
                                                  const SharedLAMetadata& meta,
                                                  ov::ParameterVector& params) {
    const auto suffix = std::to_string(layer);
    auto A = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{num_heads}, std::vector<float>(num_heads, -1.0f));
    auto dt = make_param("ssm_dt." + suffix,
                         ov::element::f32,
                         ov::PartialShape{-1, static_cast<int64_t>(num_heads)},
                         params);
    auto B = make_param("ssm_B." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_groups), static_cast<int64_t>(state_size)},
                        params);
    auto x = make_param("ssm_x." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_heads), static_cast<int64_t>(head_dim)},
                        params);
    auto C = make_param("ssm_C." + suffix,
                        ov::element::f32,
                        ov::PartialShape{-1, static_cast<int64_t>(num_groups), static_cast<int64_t>(state_size)},
                        params);
    auto state = make_param("selective_ssm_state_table." + suffix,
                            ov::element::dynamic,
                            ov::PartialShape{-1,
                                             static_cast<int64_t>(num_heads),
                                             static_cast<int64_t>(head_dim),
                                             static_cast<int64_t>(state_size)},
                            params);
    auto ssm = std::make_shared<ov::op::internal::PagedSelectiveSSM>(A,
                                                                     dt,
                                                                     B,
                                                                     x,
                                                                     C,
                                                                     state,
                                                                     meta.subsequence_begins,
                                                                     meta.block_indices,
                                                                     meta.block_indices_begins,
                                                                     meta.past_lens,
                                                                     meta.cache_interval);
    ssm->set_friendly_name("paged_selective_ssm." + suffix);
    return ssm;
}

std::vector<ov::CacheGroupInfo> query_cache_groups(const ov::CompiledModel& compiled) {
    return compiled.get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::CacheGroupInfo>>();
}

void expect_tensor_eq(const ov::CacheTensorInfo& actual,
                      const std::string& expected_name,
                      size_t expected_layer,
                      ov::element::Type expected_type,
                      const ov::PartialShape& expected_shape) {
    EXPECT_EQ(actual.name, expected_name);
    EXPECT_EQ(actual.layer, expected_layer);
    EXPECT_EQ(actual.element_type, expected_type);
    EXPECT_EQ(actual.shape, expected_shape);
}

void expect_groups_equal(const std::vector<ov::CacheGroupInfo>& lhs, const std::vector<ov::CacheGroupInfo>& rhs) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t g = 0; g < lhs.size(); ++g) {
        EXPECT_EQ(lhs[g].kind, rhs[g].kind);
        EXPECT_EQ(lhs[g].block_size, rhs[g].block_size);
        EXPECT_EQ(lhs[g].block_size_in_bytes, rhs[g].block_size_in_bytes);
        ASSERT_EQ(lhs[g].tensors.size(), rhs[g].tensors.size());
        for (size_t t = 0; t < lhs[g].tensors.size(); ++t) {
            expect_tensor_eq(lhs[g].tensors[t],
                             rhs[g].tensors[t].name,
                             rhs[g].tensors[t].layer,
                             rhs[g].tensors[t].element_type,
                             rhs[g].tensors[t].shape);
        }
    }
}

class GPUCacheGroupsTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto devices = m_core.get_available_devices();
        const std::string prefix = ov::test::utils::DEVICE_GPU;
        for (const auto& device : devices) {
            if (device == prefix || device.rfind(prefix + ".", 0) == 0) {
                m_device = device;
                break;
            }
        }
        if (m_device.empty()) {
            GTEST_SKIP() << "No GPU device available";
        }
    }

    ov::Core m_core;
    std::string m_device;
};

TEST_F(GPUCacheGroupsTest, smoke_NonCacheModelReportsEmptyGroups) {
    ov::ParameterVector params;
    auto input = make_param("input", ov::element::f32, ov::PartialShape{1, 16}, params);
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, params, "NonCacheModel");

    auto compiled = m_core.compile_model(model, m_device);
    EXPECT_TRUE(query_cache_groups(compiled).empty());
}

TEST_F(GPUCacheGroupsTest, smoke_PurePagedAttentionReportsKeyValueGroup) {
    ov::ParameterVector params;
    auto meta = make_pa_metadata(params);
    auto pa0 = add_paged_attention(/*layer=*/0, /*num_heads=*/4, /*num_kv_heads=*/2, /*head_dim=*/64, meta, params);
    auto pa1 = add_paged_attention(/*layer=*/1, /*num_heads=*/4, /*num_kv_heads=*/2, /*head_dim=*/64, meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{pa0, pa1}, params, "PurePagedAttention");

    auto compiled = m_core.compile_model(model,
                                         m_device,
                                         ov::hint::inference_precision(ov::element::f16),
                                         ov::hint::kv_cache_precision(ov::element::f16));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 1u);

    const auto& kv = groups[0];
    EXPECT_EQ(kv.kind, ov::CacheKind::KEY_VALUE);
    EXPECT_EQ(kv.block_size, 16u);
    const ov::PartialShape expected_shape{-1, 2, 16, 64};
    const size_t expected_bytes_per_tensor = 2u * 16u * 64u * ov::element::f16.size();
    EXPECT_EQ(kv.block_size_in_bytes, 4u * expected_bytes_per_tensor);

    ASSERT_EQ(kv.tensors.size(), 4u);
    expect_tensor_eq(kv.tensors[0], "key_cache.0", 0, ov::element::f16, expected_shape);
    expect_tensor_eq(kv.tensors[1], "value_cache.0", 0, ov::element::f16, expected_shape);
    expect_tensor_eq(kv.tensors[2], "key_cache.1", 1, ov::element::f16, expected_shape);
    expect_tensor_eq(kv.tensors[3], "value_cache.1", 1, ov::element::f16, expected_shape);
}

TEST_F(GPUCacheGroupsTest, smoke_PureLinearAttentionConvAndGdnReportsLinearAttentionGroup) {
    ov::ParameterVector params;
    auto meta = make_la_metadata(params);
    auto conv0 = add_paged_causal_conv1d(/*layer=*/0, /*hidden=*/16, /*taps=*/4, meta, params);
    auto gdn0 = add_paged_gated_delta_net(/*layer=*/0, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, meta, params);
    auto conv1 = add_paged_causal_conv1d(/*layer=*/1, /*hidden=*/16, /*taps=*/4, meta, params);
    auto gdn1 = add_paged_gated_delta_net(/*layer=*/1, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{conv0, gdn0, conv1, gdn1}, params, "PureLinearAttention");

    auto compiled = m_core.compile_model(model, m_device, ov::hint::inference_precision(ov::element::f16));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 1u);

    const auto& la = groups[0];
    EXPECT_EQ(la.kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(la.block_size, 1u);

    const ov::PartialShape conv_shape{-1, 16, 4};
    const ov::PartialShape gdn_shape{-1, 4, 16, 16};
    const size_t expected_bytes =
        2u * (16u * 4u * ov::element::f16.size()) + 2u * (4u * 16u * 16u * ov::element::f16.size());
    EXPECT_EQ(la.block_size_in_bytes, expected_bytes);

    ASSERT_EQ(la.tensors.size(), 4u);
    expect_tensor_eq(la.tensors[0], "conv_state_table.0", 0, ov::element::f16, conv_shape);
    expect_tensor_eq(la.tensors[1], "gated_delta_state_table.0", 0, ov::element::f16, gdn_shape);
    expect_tensor_eq(la.tensors[2], "conv_state_table.1", 1, ov::element::f16, conv_shape);
    expect_tensor_eq(la.tensors[3], "gated_delta_state_table.1", 1, ov::element::f16, gdn_shape);
}

TEST_F(GPUCacheGroupsTest, smoke_PagedSelectiveSSMReportsLinearAttentionGroup) {
    ov::ParameterVector params;
    auto meta = make_la_metadata(params);
    auto ssm0 = add_paged_selective_ssm(/*layer=*/0, /*heads=*/4, /*groups=*/2, /*head_dim=*/16, /*state_size=*/8, meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{ssm0}, params, "PurePagedSelectiveSSM");

    auto compiled = m_core.compile_model(model, m_device, ov::hint::inference_precision(ov::element::f16));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 1u);

    const auto& la = groups[0];
    EXPECT_EQ(la.kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(la.block_size, 1u);
    EXPECT_EQ(la.block_size_in_bytes, 4u * 16u * 8u * ov::element::f16.size());

    ASSERT_EQ(la.tensors.size(), 1u);
    expect_tensor_eq(la.tensors[0], "selective_ssm_state_table.0", 0, ov::element::f16, ov::PartialShape{-1, 4, 16, 8});
}

TEST_F(GPUCacheGroupsTest, smoke_HybridModelReportsKeyValueThenLinearAttentionGroups) {
    ov::ParameterVector params;
    auto pa_meta = make_pa_metadata(params);
    auto la_meta = make_la_metadata(params, pa_meta.subsequence_begins);

    // Intentionally place linear-attention layer 0 parameters before full-attention layer 1
    // to verify deterministic group ordering: KEY_VALUE first, LINEAR_ATTENTION_STATE second.
    auto conv0 = add_paged_causal_conv1d(/*layer=*/0, /*hidden=*/16, /*taps=*/4, la_meta, params);
    auto gdn0 = add_paged_gated_delta_net(/*layer=*/0, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, la_meta, params);
    auto pa1 = add_paged_attention(/*layer=*/1, /*num_heads=*/4, /*num_kv_heads=*/2, /*head_dim=*/64, pa_meta, params);
    auto conv2 = add_paged_causal_conv1d(/*layer=*/2, /*hidden=*/32, /*taps=*/4, la_meta, params);
    auto gdn2 = add_paged_gated_delta_net(/*layer=*/2, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/32, la_meta, params);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{conv0, gdn0, pa1, conv2, gdn2}, params, "HybridModel");
    auto compiled = m_core.compile_model(model,
                                         m_device,
                                         ov::hint::inference_precision(ov::element::f16),
                                         ov::hint::kv_cache_precision(ov::element::f16));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 2u);

    const auto& kv = groups[0];
    EXPECT_EQ(kv.kind, ov::CacheKind::KEY_VALUE);
    EXPECT_EQ(kv.block_size, 16u);
    const ov::PartialShape kv_shape{-1, 2, 16, 64};
    EXPECT_EQ(kv.block_size_in_bytes, 2u * (2u * 16u * 64u * ov::element::f16.size()));
    ASSERT_EQ(kv.tensors.size(), 2u);
    expect_tensor_eq(kv.tensors[0], "key_cache.1", 1, ov::element::f16, kv_shape);
    expect_tensor_eq(kv.tensors[1], "value_cache.1", 1, ov::element::f16, kv_shape);

    const auto& la = groups[1];
    EXPECT_EQ(la.kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(la.block_size, 1u);
    const size_t expected_la_bytes =
        (16u * 4u + 4u * 16u * 16u + 32u * 4u + 4u * 32u * 16u) * ov::element::f16.size();
    EXPECT_EQ(la.block_size_in_bytes, expected_la_bytes);
    ASSERT_EQ(la.tensors.size(), 4u);
    expect_tensor_eq(la.tensors[0], "conv_state_table.0", 0, ov::element::f16, ov::PartialShape{-1, 16, 4});
    expect_tensor_eq(la.tensors[1], "gated_delta_state_table.0", 0, ov::element::f16, ov::PartialShape{-1, 4, 16, 16});
    expect_tensor_eq(la.tensors[2], "conv_state_table.2", 2, ov::element::f16, ov::PartialShape{-1, 32, 4});
    expect_tensor_eq(la.tensors[3], "gated_delta_state_table.2", 2, ov::element::f16, ov::PartialShape{-1, 4, 32, 16});
}

TEST_F(GPUCacheGroupsTest, smoke_ExplicitF32PrecisionPreservesLinearAttentionStateType) {
    ov::ParameterVector params;
    auto meta = make_la_metadata(params);
    auto conv0 = add_paged_causal_conv1d(/*layer=*/0, /*hidden=*/16, /*taps=*/4, meta, params);
    auto gdn0 = add_paged_gated_delta_net(/*layer=*/0, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, meta, params);
    auto ssm1 = add_paged_selective_ssm(/*layer=*/1, /*heads=*/4, /*groups=*/2, /*head_dim=*/16, /*state_size=*/8, meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{conv0, gdn0, ssm1}, params, "LinearAttentionF32");

    auto compiled = m_core.compile_model(model, m_device, ov::hint::inference_precision(ov::element::f32));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 1u);

    const auto& la = groups[0];
    EXPECT_EQ(la.kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(la.block_size, 1u);
    const size_t expected_bytes = (16u * 4u + 4u * 16u * 16u + 4u * 16u * 8u) * ov::element::f32.size();
    EXPECT_EQ(la.block_size_in_bytes, expected_bytes);
    ASSERT_EQ(la.tensors.size(), 3u);
    expect_tensor_eq(la.tensors[0], "conv_state_table.0", 0, ov::element::f32, ov::PartialShape{-1, 16, 4});
    expect_tensor_eq(la.tensors[1], "gated_delta_state_table.0", 0, ov::element::f32, ov::PartialShape{-1, 4, 16, 16});
    expect_tensor_eq(la.tensors[2], "selective_ssm_state_table.1", 1, ov::element::f32, ov::PartialShape{-1, 4, 16, 8});
}

TEST_F(GPUCacheGroupsTest, smoke_ExportImportPreservesHybridCacheGroups) {
    ov::ParameterVector params;
    auto pa_meta = make_pa_metadata(params);
    auto la_meta = make_la_metadata(params, pa_meta.subsequence_begins);

    auto pa0 = add_paged_attention(/*layer=*/0, /*num_heads=*/4, /*num_kv_heads=*/2, /*head_dim=*/64, pa_meta, params);
    auto conv1 = add_paged_causal_conv1d(/*layer=*/1, /*hidden=*/16, /*taps=*/4, la_meta, params);
    auto gdn1 = add_paged_gated_delta_net(/*layer=*/1, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, la_meta, params);
    auto ssm2 = add_paged_selective_ssm(/*layer=*/2, /*heads=*/4, /*groups=*/2, /*head_dim=*/16, /*state_size=*/8, la_meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{pa0, conv1, gdn1, ssm2}, params, "HybridRoundTrip");

    auto compiled = m_core.compile_model(model,
                                         m_device,
                                         ov::hint::inference_precision(ov::element::f16),
                                         ov::hint::kv_cache_precision(ov::element::f16));
    const auto expected_groups = query_cache_groups(compiled);
    ASSERT_EQ(expected_groups.size(), 2u);

    std::stringstream blob;
    compiled.export_model(blob);
    auto imported = m_core.import_model(blob, m_device);

    const auto imported_groups = query_cache_groups(imported);
    expect_groups_equal(imported_groups, expected_groups);
}

TEST_F(GPUCacheGroupsTest, smoke_HybridModelWithQuantizedKVCachePreservesLinearAttentionPrecision) {
    ov::ParameterVector params;
    auto pa_meta = make_pa_metadata(params);
    auto la_meta = make_la_metadata(params, pa_meta.subsequence_begins);

    auto pa0 = add_paged_attention(/*layer=*/0, /*num_heads=*/4, /*num_kv_heads=*/2, /*head_dim=*/64, pa_meta, params);
    auto conv1 = add_paged_causal_conv1d(/*layer=*/1, /*hidden=*/16, /*taps=*/4, la_meta, params);
    auto gdn1 = add_paged_gated_delta_net(/*layer=*/1, /*qk_heads=*/2, /*v_heads=*/4, /*k_dim=*/16, /*v_dim=*/16, la_meta, params);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{pa0, conv1, gdn1}, params, "HybridQuantizedKV");

    auto compiled = m_core.compile_model(model,
                                         m_device,
                                         ov::hint::inference_precision(ov::element::f16),
                                         ov::hint::kv_cache_precision(ov::element::i8));
    const auto groups = query_cache_groups(compiled);
    ASSERT_EQ(groups.size(), 2u);

    const auto& kv = groups[0];
    EXPECT_EQ(kv.kind, ov::CacheKind::KEY_VALUE);
    EXPECT_EQ(kv.block_size, 16u);
    ASSERT_EQ(kv.tensors.size(), 2u);
    size_t expected_kv_bytes = 0;
    for (const auto& t : kv.tensors) {
        EXPECT_EQ(t.element_type, ov::element::i8);
        ASSERT_TRUE(t.shape.rank().is_static());
        ASSERT_GE(t.shape.size(), 2u);
        size_t elems = 1;
        for (size_t d = 1; d < t.shape.size(); ++d) {
            ASSERT_TRUE(t.shape[d].is_static());
            elems *= static_cast<size_t>(t.shape[d].get_length());
        }
        expected_kv_bytes += elems * t.element_type.size();
    }
    EXPECT_EQ(kv.block_size_in_bytes, expected_kv_bytes);

    const auto& la = groups[1];
    EXPECT_EQ(la.kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(la.block_size, 1u);
    EXPECT_EQ(la.block_size_in_bytes, (16u * 4u + 4u * 16u * 16u) * ov::element::f16.size());
    ASSERT_EQ(la.tensors.size(), 2u);
    expect_tensor_eq(la.tensors[0], "conv_state_table.1", 1, ov::element::f16, ov::PartialShape{-1, 16, 4});
    expect_tensor_eq(la.tensors[1], "gated_delta_state_table.1", 1, ov::element::f16, ov::PartialShape{-1, 4, 16, 16});
}

}  // namespace

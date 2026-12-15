// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <numeric>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/remote_context.hpp"
#include "shared_test_classes/single_op/paged_attention.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::test {
namespace {

constexpr int32_t head_size = 64;
constexpr int32_t block_size = 16;
constexpr int32_t cache_blocks = 4;

class PagedAttentionPrecisionTest : public PagedAttentionLayerTest {
protected:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        targetDevice = ov::test::utils::DEVICE_GPU;
    }

    void make_model(ov::element::Type data_type = ov::element::bf16) {
        function = make_paged_attn_model(data_type,
                                         /*enable_xattn=*/false,
                                         head_size,
                                         /*head_num=*/1,
                                         /*use_sink_input=*/false,
                                         /*sliding_window=*/0,
                                         /*use_alibi=*/false,
                                         /*max_ctx_len=*/cache_blocks * block_size,
                                         /*use_rotation=*/false,
                                         block_size,
                                         /*adaptive_rkv_eviction_size=*/0,
                                         /*score_window_val=*/0);
        function->get_parameters()[0]->set_partial_shape({-1, head_size});
        function->remove_result(function->get_results()[1]);
    }
};

bool supports_bf16(ov::Core& core, const std::string& device) {
    const auto capabilities = core.get_property(device, ov::device::capabilities);
    return std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) != capabilities.end();
}

// Runs prefill, mixed and two decode steps through one cache and checks the attention output.
template <typename T>
void check_attention_steps(ov::CompiledModel& compiled, ov::element::Type cache_type, const std::array<ov::Shape, 2>& cache_shapes, double tolerance) {
    constexpr auto data_type = ov::element::from<T>();
    const auto pa_nodes = ov::test::GetNodesWithTypes(compiled.get_runtime_model(), {"paged_attention", "PagedAttention"});
    ASSERT_EQ(pa_nodes.size(), 1);
    const auto& runtime_pa = pa_nodes.front();
    for (size_t input = 0; input < 3; ++input) {
        EXPECT_EQ(runtime_pa->get_input_element_type(input), data_type) << "PA input " << input;
    }
    EXPECT_EQ(runtime_pa->get_output_element_type(0), data_type);
    for (size_t cache_input : {3, 4}) {
        ASSERT_EQ(runtime_pa->get_input_element_type(cache_input), cache_type) << "PA cache input " << cache_input;
    }

    auto request = compiled.create_infer_request();
    auto context = compiled.get_context();
    for (size_t cache_input : {3, 4}) {
        const auto& cache_shape = cache_shapes[cache_input - 3];
        ov::Tensor empty_cache(cache_type, cache_shape);
        std::memset(empty_cache.data(), 0, empty_cache.get_byte_size());
        auto cache = context.create_tensor(cache_type, cache_shape);
        cache.copy_from(empty_cache);
        request.set_input_tensor(cache_input, cache);
    }

    const auto set_indices = [&request](const char* name, std::initializer_list<int32_t> values) {
        ov::Tensor tensor(ov::element::i32, {values.size()});
        std::copy(values.begin(), values.end(), tensor.data<int32_t>());
        request.set_tensor(name, tensor);
    };

    // The query exceeds the FP16 range, but scale * Q * K is exactly the small integer logit.
    constexpr float query = 131072.f;
    const auto logit = [](int32_t token) {
        return token % 7 - 3;
    };
    const auto value = [](int32_t token, int32_t dim) {
        return ((token + dim) % 9 - 4) * 0.25f;
    };
    std::array<double, head_size> weighted_values{};
    double weight_sum = 0.0;
    int32_t past = 0;
    for (const int32_t tokens : {40, 8, 1, 1}) {
        SCOPED_TRACE(::testing::Message() << "past=" << past << ", new tokens=" << tokens);
        const ov::Shape shape{static_cast<size_t>(tokens), head_size};
        ov::Tensor q(data_type, shape);
        ov::Tensor k(data_type, shape);
        ov::Tensor v(data_type, shape);
        auto* q_data = q.data<T>();
        auto* k_data = k.data<T>();
        auto* v_data = v.data<T>();
        for (int32_t t = 0; t < tokens; ++t) {
            for (int32_t d = 0; d < head_size; ++d) {
                q_data[t * head_size + d] = static_cast<T>(d == 0 ? query : 0.f);
                k_data[t * head_size + d] = static_cast<T>(d == 0 ? logit(past + t) / 16384.f : 0.f);
                v_data[t * head_size + d] = static_cast<T>(value(past + t, d));
            }
        }
        request.set_tensor("q", q);
        request.set_tensor("k", k);
        request.set_tensor("v", v);
        const int32_t blocks = (past + tokens + block_size - 1) / block_size;
        ov::Tensor block_indices(ov::element::i32, {static_cast<size_t>(blocks)});
        std::iota(block_indices.data<int32_t>(), block_indices.data<int32_t>() + blocks, 0);
        request.set_tensor("block_indices", block_indices);
        set_indices("past_lens", {past});
        set_indices("subsequence_begins", {0, tokens});
        set_indices("block_indices_begins", {0, blocks});
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), shape);
        ASSERT_EQ(output.get_element_type(), data_type);
        const auto* actual = output.data<const T>();
        for (int32_t t = 0; t < tokens; ++t) {
            const auto weight = std::exp(static_cast<double>(logit(past + t)));
            weight_sum += weight;
            for (int32_t d = 0; d < head_size; ++d) {
                weighted_values[d] += weight * value(past + t, d);
                ASSERT_NEAR(static_cast<float>(actual[t * head_size + d]), weighted_values[d] / weight_sum, tolerance)
                    << "token " << t << ", head dimension " << d;
            }
        }
        past += tokens;
    }
}

TEST_F(PagedAttentionPrecisionTest, smoke_BF16InferenceWithFP16Cache) {
    if (!supports_bf16(*core, targetDevice)) {
        GTEST_SKIP() << "Device does not support BF16";
    }

    make_model();
    const auto& params = function->get_parameters();
    const auto pa = function->get_results()[0]->get_input_node_shared_ptr(0);

    // A reshape aliases the cache and bypasses ConvertPagedAttnInputs. Keep BF16 conversion off both nodes.
    const ov::Shape cache_shape{cache_blocks, 1, block_size * head_size};
    auto page_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {cache_blocks, 1, block_size, head_size});
    for (size_t cache_input : {3, 4}) {
        const auto& cache = params[cache_input];
        cache->set_element_type(ov::element::f16);
        cache->set_partial_shape(cache_shape);
        cache->validate_and_infer_types();
        ov::disable_conversion(cache, ov::element::bf16);
        auto pages = std::make_shared<ov::op::v1::Reshape>(cache, page_shape, false);
        ov::disable_conversion(pages, ov::element::bf16);
        pa->input(cache_input).replace_source_output(pages);
    }
    function->validate_nodes_and_infer_types();

    auto compiled =
        core->compile_model(function, targetDevice, ov::hint::inference_precision(ov::element::bf16), ov::hint::kv_cache_precision(ov::element::f16));
    check_attention_steps<ov::bfloat16>(compiled, ov::element::f16, {cache_shape, cache_shape}, 0.01);
}

// The compressed cache stores BF16 scales, so MIXED must not read them as FP16.
TEST_F(PagedAttentionPrecisionTest, smoke_BF16InferenceWithInt8Cache) {
    if (!supports_bf16(*core, targetDevice)) {
        GTEST_SKIP() << "Device does not support BF16";
    }

    make_model();
    function->validate_nodes_and_infer_types();

    auto compiled = core->compile_model(function,
                                        targetDevice,
                                        ov::hint::inference_precision(ov::element::bf16),
                                        ov::hint::kv_cache_precision(ov::element::i8),
                                        ov::internal::key_cache_quant_mode(ov::internal::CacheQuantMode::BY_CHANNEL));
    std::array<ov::Shape, 2> cache_shapes;
    for (size_t cache_input : {3, 4}) {
        auto shape = compiled.input(cache_input).get_partial_shape();
        ASSERT_TRUE(shape.rank().is_static()) << "PA cache input " << cache_input;
        shape[0] = cache_blocks;
        ASSERT_TRUE(shape.is_static()) << "PA cache input " << cache_input << ": " << shape;
        cache_shapes[cache_input - 3] = shape.to_shape();
    }
    check_attention_steps<ov::bfloat16>(compiled, ov::element::i8, cache_shapes, 0.03);
}

TEST_F(PagedAttentionPrecisionTest, smoke_DynamicInferencePrecisionWithInt8Cache) {
    const bool has_bf16 = supports_bf16(*core, targetDevice);
    for (const auto data_type : {ov::element::bf16, ov::element::f32}) {
        if (data_type == ov::element::bf16 && !has_bf16) {
            continue;
        }

        make_model(data_type);
        function->validate_nodes_and_infer_types();

        for (const auto key_mode : {ov::internal::CacheQuantMode::BY_CHANNEL, ov::internal::CacheQuantMode::BY_TOKEN}) {
            SCOPED_TRACE(::testing::Message() << data_type << ", " << key_mode);
            auto compiled = core->compile_model(function,
                                                targetDevice,
                                                ov::hint::inference_precision(ov::element::dynamic),
                                                ov::hint::kv_cache_precision(ov::element::i8),
                                                ov::internal::key_cache_quant_mode(key_mode));
            const auto metadata_bytes = data_type == ov::element::bf16 ? 4 : 8;
            const ov::PartialShape channel_page{-1, 1, block_size + metadata_bytes, head_size};
            const ov::PartialShape token_page{-1, 1, block_size, head_size + metadata_bytes};
            auto key_page = key_mode == ov::internal::CacheQuantMode::BY_CHANNEL ? channel_page : token_page;
            auto value_page = token_page;
            ASSERT_EQ(compiled.input(3).get_partial_shape(), key_page);
            ASSERT_EQ(compiled.input(4).get_partial_shape(), value_page);
            key_page[0] = cache_blocks;
            value_page[0] = cache_blocks;
            const std::array<ov::Shape, 2> cache_shapes{key_page.to_shape(), value_page.to_shape()};
            if (data_type == ov::element::bf16) {
                check_attention_steps<ov::bfloat16>(compiled, ov::element::i8, cache_shapes, 0.03);
            } else {
                check_attention_steps<float>(compiled, ov::element::i8, cache_shapes, 0.03);
            }
        }
    }
}

TEST_F(PagedAttentionPrecisionTest, smoke_DynamicInferencePrecisionRejectsMismatchedQKVWithInt8Cache) {
    if (!supports_bf16(*core, targetDevice)) {
        GTEST_SKIP() << "Device does not support BF16";
    }

    make_model();
    function->get_parameters()[0]->set_element_type(ov::element::f16);
    function->validate_nodes_and_infer_types();

    OV_EXPECT_THROW(
        core->compile_model(function, targetDevice, ov::hint::inference_precision(ov::element::dynamic), ov::hint::kv_cache_precision(ov::element::i8)),
        ov::Exception,
        ::testing::HasSubstr("Compressed PagedAttention requires Q, K, and V to have the same element type"));
}

}  // namespace
}  // namespace ov::test

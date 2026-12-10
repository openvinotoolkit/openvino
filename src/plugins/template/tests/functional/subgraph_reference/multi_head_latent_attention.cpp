// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/reference/multi_head_latent_attention.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using ov::op::internal::MultiHeadLatentAttention;

struct MlaTemplateCase {
    std::string name;
    ov::element::Type type;
    ov::test::utils::MlaReferenceParams params;
    float tolerance;
};

constexpr size_t kNumHeads = 3;
constexpr size_t kHeadSize = 12;
constexpr size_t kVHeadSize = 8;
constexpr size_t kVOffset = 3;
constexpr float kScale = 0.25f;

MlaTemplateCase make_case(std::string name,
                          ov::element::Type type,
                          size_t batch,
                          size_t seq,
                          size_t past_len,
                          std::vector<int32_t> seqlens_k,
                          int32_t total) {
    const float tolerance = type == ov::element::f16 ? 3e-3f : 1e-5f;
    return {std::move(name),
            type,
            {batch, seq, past_len, std::move(seqlens_k), total, kNumHeads, kHeadSize, kVHeadSize, kVOffset, kScale},
            tolerance};
}

std::shared_ptr<ov::Model> make_model(const MlaTemplateCase& c) {
    const auto& p = c.params;
    ov::ParameterVector params{
        std::make_shared<ov::op::v0::Parameter>(c.type, ov::Shape{p.batch, p.seq, p.num_heads * p.head_size}),
        std::make_shared<ov::op::v0::Parameter>(c.type, ov::Shape{p.batch, p.seq, p.head_size})};
    ov::Output<ov::Node> past = ov::op::v0::Constant::create(c.type, ov::Shape{0}, {});
    if (p.past_len) {
        params.push_back(
            std::make_shared<ov::op::v0::Parameter>(c.type, ov::Shape{p.batch, 1, p.past_len, p.head_size}));
        past = params.back();
    }
    params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{p.batch}));
    params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1}));

    const auto n = params.size();
    auto mla = std::make_shared<MultiHeadLatentAttention>(
        ov::OutputVector{params[0], params[1], past, params[n - 2], params[n - 1]},
        MultiHeadLatentAttention::Config{static_cast<int64_t>(p.num_heads),
                                         static_cast<int64_t>(p.v_head_size),
                                         static_cast<int64_t>(p.v_offset),
                                         p.scale});
    return std::make_shared<ov::Model>(ov::OutputVector{mla->output(0), mla->output(1)}, params);
}

// Tensor in the case's element type; `data` is rounded to it in place so the oracle sees what the plugin sees.
ov::Tensor to_tensor(ov::element::Type type, const ov::Shape& shape, std::vector<float>& data) {
    ov::Tensor tensor(type, shape);
    if (type == ov::element::f16) {
        auto* dst = tensor.data<ov::float16>();
        for (size_t i = 0; i < data.size(); ++i) {
            dst[i] = ov::float16(data[i]);
            data[i] = static_cast<float>(dst[i]);
        }
    } else {
        std::copy(data.begin(), data.end(), tensor.data<float>());
    }
    return tensor;
}

std::vector<float> to_float(const ov::Tensor& tensor) {
    std::vector<float> out(tensor.get_size());
    if (tensor.get_element_type() == ov::element::f16) {
        const auto* src = tensor.data<const ov::float16>();
        std::transform(src, src + out.size(), out.begin(), [](ov::float16 v) {
            return static_cast<float>(v);
        });
    } else {
        std::copy_n(tensor.data<const float>(), out.size(), out.begin());
    }
    return out;
}

class MlaTemplateTest : public ::testing::TestWithParam<MlaTemplateCase> {};

// The TEMPLATE plugin has no MLA kernel: it runs the common decomposition, which is checked here against the oracle.
TEST_P(MlaTemplateTest, MatchesOracle) {
    const auto& c = GetParam();
    const auto& p = c.params;
    const size_t N = p.num_heads, D = p.head_size;

    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(gen);
        return v;
    };
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const bool first_prompt = static_cast<int64_t>(p.seq) == p.total;

    auto q_data = random(p.batch * p.seq * N * D);
    auto k_data = random(p.batch * p.seq * D);
    // Right-padded keys of a first prompt and capacity rows no step writes are never attended: NaN there must not leak.
    if (first_prompt) {
        for (size_t b = 0; b < p.batch; ++b)
            for (size_t r = p.seqlens_k[b] + 1; r < p.seq; ++r)
                std::fill_n(&k_data[(b * p.seq + r) * D], D, nan);
    }
    auto past_data = random(p.batch * p.past_len * D);
    for (size_t b = 0; b < p.batch; ++b) {
        const int64_t total_rows = p.seqlens_k[b] + 1;
        const int64_t written_end = (first_prompt ? 0 : total_rows - p.seq) + p.seq;
        for (int64_t r = written_end; r < static_cast<int64_t>(p.past_len); ++r)
            std::fill_n(&past_data[(b * p.past_len + r) * D], D, nan);
    }
    auto seqlens = p.seqlens_k;
    std::vector<int32_t> total{p.total};

    auto compiled =
        ov::test::utils::PluginCache::get().core()->compile_model(make_model(c), ov::test::utils::DEVICE_TEMPLATE);
    auto request = compiled.create_infer_request();
    size_t idx = 0;
    request.set_input_tensor(idx++, to_tensor(c.type, {p.batch, p.seq, N * D}, q_data));
    request.set_input_tensor(idx++, to_tensor(c.type, {p.batch, p.seq, D}, k_data));
    if (p.past_len)
        request.set_input_tensor(idx++, to_tensor(c.type, {p.batch, 1, p.past_len, D}, past_data));
    request.set_input_tensor(idx++, ov::Tensor(ov::element::i32, ov::Shape{p.batch}, seqlens.data()));
    request.set_input_tensor(idx++, ov::Tensor(ov::element::i32, ov::Shape{1}, total.data()));
    request.infer();

    const size_t present_len = p.past_len ? std::max<size_t>(p.total, p.past_len) : p.seq;
    ASSERT_EQ(request.get_output_tensor(1).get_shape(), (ov::Shape{p.batch, 1, present_len, D}));
    std::vector<float> ref_out(p.batch * p.seq * N * p.v_head_size), ref_present(p.batch * present_len * D);
    ov::reference::multi_head_latent_attention(
        q_data.data(),
        k_data.data(),
        past_data.data(),
        seqlens.data(),
        p.total,
        ref_out.data(),
        ref_present.data(),
        {p.batch, p.seq, p.past_len, present_len, N, D, p.v_head_size, p.v_offset, p.scale});

    const auto out = to_float(request.get_output_tensor(0));
    const auto present = to_float(request.get_output_tensor(1));
    for (size_t b = 0; b < p.batch; ++b) {
        for (size_t i = 0; i < p.seq * N * p.v_head_size; ++i) {
            const size_t at = b * p.seq * N * p.v_head_size + i;
            ASSERT_NEAR(out[at], ref_out[at], c.tolerance) << "output batch " << b << " element " << i;
        }
        for (size_t i = 0; i < (p.seqlens_k[b] + 1) * D; ++i) {
            const size_t at = b * present_len * D + i;
            ASSERT_EQ(present[at], ref_present[at]) << "present batch " << b << " element " << i;
        }
    }
}

const std::vector<MlaTemplateCase> kCases = {
    make_case("f32_first_prompt_right_padded", ov::element::f32, 2, 5, 0, {4, 2}, 5),
    make_case("f32_decode_preallocated", ov::element::f32, 1, 1, 16, {9}, 10),
    make_case("f32_decode_ragged_batch", ov::element::f32, 3, 1, 16, {9, 3, 15}, 16),
    make_case("f32_chunk_preallocated", ov::element::f32, 1, 3, 16, {8}, 9),
    make_case("f16_decode_preallocated", ov::element::f16, 1, 1, 16, {9}, 10),
    make_case("f16_chunk_preallocated", ov::element::f16, 1, 3, 16, {8}, 9)};

INSTANTIATE_TEST_SUITE_P(smoke_MultiHeadLatentAttention,
                         MlaTemplateTest,
                         ::testing::ValuesIn(kCases),
                         [](const ::testing::TestParamInfo<MlaTemplateCase>& info) {
                             return info.param.name;
                         });

}  // namespace

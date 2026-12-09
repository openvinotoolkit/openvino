// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <vector>

#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.h"

namespace {

// Stateful GroupQueryAttention: ReadValue -> [Gather(beam_idx)] -> GQA -> Assign. Present K/V go to Assign, not to a
// Result, so the GPU decomposition takes the common-cache path; with the beam Gather, KVCacheFusion and IndirectKVCache
// turn its causal (lower-right) SDPA into an IndirectSDPA. Q = 0 gives every visible key the same weight and V of key j
// is j in every channel, so a row's output is the mean of its visible key positions.
constexpr int64_t H = 4, KVH = 2, D = 64;

// Inputs: query, key, value, seqlens_k, total_sequence_length, beam_idx (unused without the beam Gather).
std::shared_ptr<ov::Model> make_stateful_gqa(float scale, int64_t local_window_size, bool beam) {
    const auto f16 = ov::element::f16;
    ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, H, -1, D}),
                               std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, KVH, -1, D}),
                               std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, KVH, -1, D}),
                               std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1}),
                               std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{}),
                               std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1})};
    ov::SinkVector assigns;
    std::vector<std::shared_ptr<ov::op::util::Variable>> vars;
    ov::OutputVector inputs{params[0], params[1], params[2]};
    for (const char* name : {"past_key", "past_value"}) {
        vars.push_back(std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, KVH, -1, D}, f16, name}));
        auto read = std::make_shared<ov::op::v6::ReadValue>(ov::op::v0::Constant::create(f16, ov::Shape{1, KVH, 0, D}, std::vector<float>{}), vars.back());
        inputs.push_back(beam ? std::make_shared<ov::op::v8::Gather>(read, params[5], ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}))
                              : read->output(0));
    }
    inputs.push_back(params[3]);
    inputs.push_back(params[4]);
    while (inputs.size() < 14) {
        inputs.push_back(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {}));
    }
    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(inputs,
                                                                       H,
                                                                       KVH,
                                                                       scale,
                                                                       false,
                                                                       false,
                                                                       0,
                                                                       ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                       ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                       local_window_size);
    assigns.push_back(std::make_shared<ov::op::v6::Assign>(gqa->output(1), vars[0]));
    assigns.push_back(std::make_shared<ov::op::v6::Assign>(gqa->output(2), vars[1]));
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gqa->output(0))}, assigns, params);
}

// [1, heads, cur, D]: zeros, or the key position (past + row) in every channel.
ov::Tensor positions(int64_t heads, int past, int cur, bool zero) {
    ov::Tensor t(ov::element::f16, {1, static_cast<size_t>(heads), static_cast<size_t>(cur), D});
    auto* data = t.data<ov::float16>();
    for (size_t i = 0; i < t.get_size(); ++i) {
        data[i] = ov::float16(zero ? 0.0F : static_cast<float>(past + static_cast<int>((i / D) % cur)));
    }
    return t;
}

ov::Tensor i32(const ov::Shape& shape, int32_t v) {
    ov::Tensor t(ov::element::i32, shape);
    t.data<int32_t>()[0] = v;
    return t;
}

std::vector<float> run_step(ov::InferRequest& request, int past, int cur) {
    request.set_input_tensor(0, positions(H, past, cur, true));
    request.set_input_tensor(1, positions(KVH, past, cur, true));
    request.set_input_tensor(2, positions(KVH, past, cur, false));
    request.set_input_tensor(3, i32({1}, past + cur - 1));
    request.set_input_tensor(4, i32({}, past + cur));
    request.set_input_tensor(5, i32({1}, 0));
    request.infer();
    ov::Tensor host(ov::element::f16, request.get_output_tensor(0).get_shape());
    request.get_output_tensor(0).copy_to(host);
    return {host.data<ov::float16>(), host.data<ov::float16>() + host.get_size()};
}

struct gqa_beam_params {
    float scale;
    int64_t local_window_size;
};

class gqa_stateful_beam_test : public ::testing::TestWithParam<gqa_beam_params> {};

// A 4-token prefill, a 2-token chunk and a decode step: the beam-search (IndirectSDPA) model must match the same model
// without the beam Gather (plain SDPA), and the decode step at position 6 sees keys 0..6 (mean 3), or with a window of W
// keys 7 - W..6. Q = 0 makes the scale irrelevant: the explicit-scale cases cover the decomposition's other graph form.
TEST_P(gqa_stateful_beam_test, matches_plain_cache) {
    const auto p = GetParam();
    ov::Core core;
    // An f16 cache on every GPU: those without XMX default to an i8 cache, and this model does not compile with one yet.
    const auto f16_cache = ov::hint::kv_cache_precision(ov::element::f16);
    auto beam_request = core.compile_model(make_stateful_gqa(p.scale, p.local_window_size, true), "GPU", f16_cache).create_infer_request();
    auto plain_request = core.compile_model(make_stateful_gqa(p.scale, p.local_window_size, false), "GPU", f16_cache).create_infer_request();
    for (const auto& [past, cur] : std::vector<std::pair<int, int>>{{0, 4}, {4, 2}, {6, 1}}) {
        const auto beam_out = run_step(beam_request, past, cur);
        const auto plain_out = run_step(plain_request, past, cur);
        ASSERT_EQ(beam_out.size(), plain_out.size());
        for (size_t i = 0; i < beam_out.size(); ++i) {
            ASSERT_NEAR(beam_out[i], plain_out[i], 1e-2F) << "past " << past << " cur " << cur << " at " << i;
            if (cur == 1) {
                const float first_key = p.local_window_size > 0 ? static_cast<float>(7 - p.local_window_size) : 0.0F;
                ASSERT_NEAR(beam_out[i], (first_key + 6.0F) / 2.0F, 1e-2F) << "decode at position 6, first visible key " << first_key;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_gqa_stateful_beam,
                         gqa_stateful_beam_test,
                         ::testing::Values(gqa_beam_params{0.0F, -1}, gqa_beam_params{0.125F, -1}, gqa_beam_params{0.0F, 2}, gqa_beam_params{0.125F, 2}),
                         [](const ::testing::TestParamInfo<gqa_beam_params>& info) {
                             return std::string(info.param.scale == 0.0F ? "default_scale" : "explicit_scale") +
                                    (info.param.local_window_size > 0 ? "_window" + std::to_string(info.param.local_window_size) : "_full");
                         });

}  // namespace

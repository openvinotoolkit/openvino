// Copyright (C) 2026 Intel Corporation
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
#include "test_utils.h"

namespace {

// Stateful GroupQueryAttention: ReadValue -> [Gather(beam_idx)] -> GQA -> Assign. Present K/V go to Assign, not to a
// Result, so the GPU decomposition takes the common-cache path; with the beam Gather, KVCacheFusion and IndirectKVCache
// turn its causal (lower-right) SDPA into an IndirectSDPA. Q = 0 gives every visible key the same weight and V of key j
// is j in every channel, so a row's output is the mean of its visible key positions.
constexpr int64_t H = 4, KVH = 2, D = 64;

std::shared_ptr<ov::Model> make_stateful_gqa(float scale, int64_t local_window_size, bool beam) {
    const auto f16 = ov::element::f16;
    auto make_param = [](ov::element::Type t, const ov::PartialShape& s, const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(t, s);
        p->set_friendly_name(name);
        p->output(0).set_names({name});
        return p;
    };
    auto query = make_param(f16, {1, H, -1, D}, "query");
    auto key = make_param(f16, {1, KVH, -1, D}, "key");
    auto value = make_param(f16, {1, KVH, -1, D}, "value");
    auto seqlens_k = make_param(ov::element::i32, {1}, "seqlens_k");
    auto total = make_param(ov::element::i32, {}, "total");
    auto beam_idx = make_param(ov::element::i32, {1}, "beam_idx");

    auto make_past = [&](const std::string& name, std::shared_ptr<ov::op::util::Variable>& var) -> ov::Output<ov::Node> {
        var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, KVH, -1, D}, f16, name});
        auto init = ov::op::v0::Constant::create(f16, ov::Shape{1, KVH, 0, D}, std::vector<float>{});
        auto read = std::make_shared<ov::op::v6::ReadValue>(init, var);
        if (!beam) {
            return read;
        }
        return std::make_shared<ov::op::v8::Gather>(read, beam_idx, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    };
    std::shared_ptr<ov::op::util::Variable> var_k;
    std::shared_ptr<ov::op::util::Variable> var_v;
    ov::OutputVector inputs(14);
    inputs[0] = query;
    inputs[1] = key;
    inputs[2] = value;
    inputs[3] = make_past("past_key", var_k);
    inputs[4] = make_past("past_value", var_v);
    inputs[5] = seqlens_k;
    inputs[6] = total;
    for (size_t i = 7; i < inputs.size(); ++i) {
        inputs[i] = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {});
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
    auto assign_k = std::make_shared<ov::op::v6::Assign>(gqa->output(1), var_k);
    auto assign_v = std::make_shared<ov::op::v6::Assign>(gqa->output(2), var_v);
    ov::ParameterVector params{query, key, value, seqlens_k, total};
    if (beam) {
        params.push_back(beam_idx);
    }
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gqa->output(0))}, ov::SinkVector{assign_k, assign_v}, params);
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

std::vector<float> run_step(ov::InferRequest& request, bool beam, int past, int cur) {
    request.set_tensor("query", positions(H, past, cur, true));
    request.set_tensor("key", positions(KVH, past, cur, true));
    request.set_tensor("value", positions(KVH, past, cur, false));
    ov::Tensor seqlens_k(ov::element::i32, {1});
    seqlens_k.data<int32_t>()[0] = past + cur - 1;
    ov::Tensor total(ov::element::i32, {});
    total.data<int32_t>()[0] = past + cur;
    request.set_tensor("seqlens_k", seqlens_k);
    request.set_tensor("total", total);
    if (beam) {
        ov::Tensor beam_idx(ov::element::i32, {1});
        beam_idx.data<int32_t>()[0] = 0;
        request.set_tensor("beam_idx", beam_idx);
    }
    request.infer();
    const auto out = request.get_output_tensor(0);
    ov::Tensor host(ov::element::f16, out.get_shape());
    out.copy_to(host);
    std::vector<float> values(host.get_size());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(host.data<ov::float16>()[i]);
    }
    return values;
}

struct gqa_beam_params {
    float scale;
    int64_t local_window_size;
};

class gqa_stateful_beam_test : public ::testing::TestWithParam<gqa_beam_params> {};

// A 4-token prefill, a 2-token chunk and a decode step: the beam-search (IndirectSDPA) model must match the same model
// without the beam Gather (plain SDPA), and the decode step without a window sees keys 0..6 (mean 3).
TEST_P(gqa_stateful_beam_test, matches_plain_cache) {
    const auto p = GetParam();
    ov::Core core;
    auto beam_request = core.compile_model(make_stateful_gqa(p.scale, p.local_window_size, true), "GPU").create_infer_request();
    auto plain_request = core.compile_model(make_stateful_gqa(p.scale, p.local_window_size, false), "GPU").create_infer_request();
    const float tol = 1e-2F;
    const int steps[][2] = {{0, 4}, {4, 2}, {6, 1}};
    for (const auto& s : steps) {
        const auto beam_out = run_step(beam_request, true, s[0], s[1]);
        const auto plain_out = run_step(plain_request, false, s[0], s[1]);
        ASSERT_EQ(beam_out.size(), plain_out.size());
        for (size_t i = 0; i < beam_out.size(); ++i) {
            ASSERT_NEAR(beam_out[i], plain_out[i], tol) << "past " << s[0] << " cur " << s[1] << " at " << i;
        }
        if (s[1] == 1 && p.local_window_size < 0) {
            for (const float v : beam_out) {
                ASSERT_NEAR(v, 3.0F, tol) << "decode at position 6 must see keys 0..6";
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

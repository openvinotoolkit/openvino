// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_linear_attention_to_gated_delta_net.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"

using namespace ov;
using ov::op::internal::GatedDeltaNet;
using ov::op::v17::LinearAttention;
using Rule = LinearAttention::UpdateRule;

namespace {

struct GdnCase {
    std::string name;
    Rule rule = Rule::GATED_DELTA;
    int64_t q_heads = 2, kv_heads = 4, k_heads = 2;
    int64_t dk = 8, dv = 16;
    bool past = true;
    bool per_dim_decay = false;
    bool shared_beta = false;
    float scale = 0.0f;
    int64_t seq = -1;
    element::Type type = element::f32;
    element::Type state_type = element::f32;
    bool states_used = false;
    bool dynamic_decay_rank = false;
    bool dynamic_dv = false;
    bool dynamic_state_rank = false;
    bool zero_beta_dim = false;
};

std::shared_ptr<op::v0::Constant> i64(const std::vector<int64_t>& v) {
    return op::v0::Constant::create(element::i64, Shape{v.size()}, v);
}

ParameterVector make_params(const GdnCase& c) {
    const auto p = [](element::Type t, const PartialShape& s) {
        return std::make_shared<op::v0::Parameter>(t, s);
    };
    auto decay = c.per_dim_decay ? PartialShape{-1, c.seq, c.kv_heads, c.dk} : PartialShape{-1, c.seq, c.kv_heads};
    if (c.dynamic_decay_rank)
        decay = PartialShape::dynamic();
    const auto dv = c.dynamic_dv ? -1 : c.dv;
    ParameterVector params{p(c.type, {-1, c.seq, c.q_heads, c.dk}),
                           p(c.type, {-1, c.seq, c.k_heads, c.dk}),
                           p(c.type, {-1, c.seq, c.kv_heads, dv})};
    if (c.past)
        params.push_back(
            p(c.state_type, c.dynamic_state_rank ? PartialShape::dynamic() : PartialShape{-1, c.kv_heads, c.dk, dv}));
    if (c.rule == Rule::GATED || c.rule == Rule::GATED_DELTA)
        params.push_back(p(c.type, decay));
    if (c.rule == Rule::DELTA || c.rule == Rule::GATED_DELTA)
        params.push_back(p(c.type, {-1, c.seq, c.zero_beta_dim ? 0 : (c.shared_beta ? 1 : c.kv_heads)}));
    return params;
}

std::shared_ptr<Model> make_model(const GdnCase& c) {
    const auto params = make_params(c);
    const auto absent = Output<Node>(op::v0::Constant::create(c.type, Shape{0}, {}));
    OutputVector args{params[0], params[1], params[2]};
    size_t next = 3;
    args.push_back(c.past ? params[next++]->output(0) : absent);
    args.push_back(c.rule == Rule::GATED || c.rule == Rule::GATED_DELTA ? params[next++]->output(0) : absent);
    args.push_back(c.rule == Rule::DELTA || c.rule == Rule::GATED_DELTA ? params[next++]->output(0) : absent);
    const auto la = std::make_shared<LinearAttention>(args, c.rule, c.scale);
    OutputVector outputs{la->output(0), la->output(1)};
    if (c.states_used)
        outputs.push_back(la->output(2));
    return std::make_shared<Model>(outputs, params);
}

std::shared_ptr<Model> make_model_ref(const GdnCase& c) {
    const auto params = make_params(c);
    const auto& query = params[0];
    const auto& key = params[1];
    const auto& value = params[2];
    size_t next = 3;
    Output<Node> state;
    if (c.past) {
        state = params[next++];
    } else {
        const auto batch =
            std::make_shared<op::v8::Gather>(std::make_shared<op::v3::ShapeOf>(query), i64({0}), i64({0}));
        const auto shape = std::make_shared<op::v0::Concat>(OutputVector{batch, i64({c.kv_heads, c.dk, c.dv})}, 0);
        state = std::make_shared<op::v3::Broadcast>(op::v0::Constant::create(c.type, Shape{}, {0.0f}), shape);
    }
    const auto decay = params[next++];
    Output<Node> beta = params[next++];
    if (c.shared_beta && c.kv_heads != 1)
        beta = std::make_shared<op::v3::Broadcast>(beta, std::make_shared<op::v3::ShapeOf>(decay));
    const auto gdn = std::make_shared<GatedDeltaNet>(query, key, value, state, decay, beta);
    Output<Node> output = gdn->output(0);
    return std::make_shared<Model>(OutputVector{output, gdn->output(1)}, params);
}

class ConvertLinearAttentionToGatedDeltaNetTest : public TransformationTestsF,
                                                  public ::testing::WithParamInterface<GdnCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::ConvertLinearAttentionToGatedDeltaNet>();
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }
};

TEST_P(ConvertLinearAttentionToGatedDeltaNetTest, Converts) {
    const auto& c = GetParam();
    model = make_model(c);
    model_ref = make_model_ref(c);
}

std::string case_name(const ::testing::TestParamInfo<GdnCase>& info) {
    return info.param.name;
}

GdnCase with(std::string name, const std::function<void(GdnCase&)>& edit) {
    GdnCase c;
    c.name = std::move(name);
    edit(c);
    return c;
}

INSTANTIATE_TEST_SUITE_P(LinearAttention,
                         ConvertLinearAttentionToGatedDeltaNetTest,
                         ::testing::Values(with("grouped_value_heads", [](GdnCase&) {}),
                                           with("equal_heads",
                                                [](GdnCase& c) {
                                                    c.kv_heads = 2;
                                                }),
                                           with("no_past",
                                                [](GdnCase& c) {
                                                    c.past = false;
                                                }),
                                           with("shared_beta",
                                                [](GdnCase& c) {
                                                    c.shared_beta = true;
                                                }),
                                           with("default_scale_is_not_folded",
                                                [](GdnCase& c) {
                                                    c.scale = 1.0f / std::sqrt(8.0f);
                                                }),
                                           with("default_scale_within_ulps",
                                                [](GdnCase& c) {
                                                    const auto exact = 1.0f / std::sqrt(8.0f);
                                                    c.scale = std::nextafter(std::nextafter(exact, 1.0f), 1.0f);
                                                }),
                                           with("single_head_shared_beta",
                                                [](GdnCase& c) {
                                                    c.q_heads = c.kv_heads = c.k_heads = 1;
                                                    c.shared_beta = true;
                                                }),
                                           with("f16",
                                                [](GdnCase& c) {
                                                    c.type = c.state_type = element::f16;
                                                })),
                         case_name);

// Configurations GatedDeltaNet cannot express are left to LinearAttentionDecomposition.
class ConvertLinearAttentionToGatedDeltaNetSkip : public TransformationTestsF,
                                                  public ::testing::WithParamInterface<GdnCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::ConvertLinearAttentionToGatedDeltaNet>();
    }
};

TEST_P(ConvertLinearAttentionToGatedDeltaNetSkip, KeepsLinearAttention) {
    model = make_model(GetParam());
}

INSTANTIATE_TEST_SUITE_P(LinearAttention,
                         ConvertLinearAttentionToGatedDeltaNetSkip,
                         ::testing::Values(with("gated_rule",
                                                [](GdnCase& c) {
                                                    c.rule = Rule::GATED;
                                                }),
                                           with("delta_rule",
                                                [](GdnCase& c) {
                                                    c.rule = Rule::DELTA;
                                                }),
                                           with("per_key_dim_decay",
                                                [](GdnCase& c) {
                                                    c.per_dim_decay = true;
                                                }),
                                           with("query_heads_share_state",
                                                [](GdnCase& c) {
                                                    c.q_heads = 4;
                                                    c.kv_heads = 2;
                                                    c.k_heads = 2;
                                                }),
                                           with("shared_key_heads",
                                                [](GdnCase& c) {
                                                    c.q_heads = 4;
                                                    c.kv_heads = 4;
                                                    c.k_heads = 2;
                                                }),
                                           with("bf16",
                                                [](GdnCase& c) {
                                                    c.type = c.state_type = element::bf16;
                                                }),
                                           // GatedDeltaNet would carry the f32 state in f16.
                                           with("f16_with_f32_state",
                                                [](GdnCase& c) {
                                                    c.type = element::f16;
                                                }),
                                           with("f16_explicit_scale",
                                                [](GdnCase& c) {
                                                    c.type = c.state_type = element::f16;
                                                    c.scale = 0.125f;
                                                }),
                                           // The fused kernel is never run for T = 0; the decomposition passes the
                                           // state through.
                                           with("static_empty_sequence",
                                                [](GdnCase& c) {
                                                    c.seq = 0;
                                                }),
                                           // A non-default scale is applied by the decomposition, in f32.
                                           with("explicit_scale",
                                                [](GdnCase& c) {
                                                    c.scale = 0.5f;
                                                }),
                                           // GatedDeltaNet has no per-token states output.
                                           with("states_used",
                                                [](GdnCase& c) {
                                                    c.states_used = true;
                                                }),
                                           // The predicate must reject, not abort on, shapes it cannot read.
                                           with("dynamic_decay_rank",
                                                [](GdnCase& c) {
                                                    c.dynamic_decay_rank = true;
                                                }),
                                           with("dynamic_past_state_rank",
                                                [](GdnCase& c) {
                                                    c.dynamic_state_rank = true;
                                                }),
                                           with("zero_beta_dim",
                                                [](GdnCase& c) {
                                                    c.zero_beta_dim = true;
                                                }),
                                           with("dynamic_value_head_size",
                                                [](GdnCase& c) {
                                                    c.dynamic_dv = true;
                                                    c.past = false;
                                                })),
                         case_name);

}  // namespace

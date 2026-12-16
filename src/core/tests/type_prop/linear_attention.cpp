// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <gtest/gtest.h>

#include <limits>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::testing {
using op::internal::LinearAttention;
using Rule = op::internal::LinearAttentionUpdateRule;
using op::v0::Constant;
using op::v0::Parameter;
using ::testing::HasSubstr;

namespace {
constexpr int64_t HQ = 4, HKV = 2, DK = 16, DV = 32;

LinearAttention::Config cfg(Rule rule = Rule::GATED_DELTA, int64_t q_heads = HQ, int64_t kv_heads = HKV) {
    return {q_heads, kv_heads, rule, 0.0f};
}

Output<Node> param(const PartialShape& shape, element::Type t = element::f32) {
    return std::make_shared<Parameter>(t, shape);
}

Output<Node> absent(element::Type t = element::f32) {
    return Constant::create(t, Shape{0}, {});
}

struct Args {
    PartialShape q{2, 5, HQ* DK}, k{2, 5, HKV* DK}, v{2, 5, HKV* DV};
    PartialShape past{2, HKV, DK, DV}, decay{2, 5, HKV}, beta{2, 5, 1};
    bool has_past = true, has_decay = true, has_beta = true;
    element::Type t = element::f32, state_t = element::f32;

    OutputVector make() const {
        return {param(q, t),
                param(k, t),
                param(v, t),
                has_past ? param(past, state_t) : absent(),
                has_decay ? param(decay, t) : absent(),
                has_beta ? param(beta, t) : absent()};
    }
};

}  // namespace

class LinearAttentionTypeProp : public TypePropOpTest<LinearAttention> {};

TEST_F(LinearAttentionTypeProp, gated_delta_gqa) {
    const auto op = make_op(Args{}.make(), cfg());
    EXPECT_TRUE(op->has_past_state());
    EXPECT_TRUE(op->has_decay());
    EXPECT_TRUE(op->has_beta());
    EXPECT_EQ(op->get_output_element_type(0), element::f32);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, HQ * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, HKV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, linear_no_optional_inputs) {
    Args a;
    a.has_past = a.has_decay = a.has_beta = false;
    a.t = element::f16;
    const auto op = make_op(a.make(), cfg(Rule::LINEAR));
    EXPECT_FALSE(op->has_past_state());
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_element_type(1), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, HKV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, state_type_follows_past_state) {
    Args a;
    a.t = element::bf16;
    a.state_t = element::f32;
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_element_type(0), element::bf16);
    EXPECT_EQ(op->get_output_element_type(1), element::f32);
}

TEST_F(LinearAttentionTypeProp, inverse_gqa_output_per_kv_head) {
    Args a;
    a.q = {1, 3, 2 * DK};
    a.k = {1, 3, 2 * DK};
    a.v = {1, 3, 4 * DV};
    a.past = {1, 4, DK, DV};
    a.decay = {1, 3, 4 * DK};
    a.beta = {1, 3, 4};
    const auto op = make_op(a.make(), cfg(Rule::GATED_DELTA, 2, 4));
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 3, 4 * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 4, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, shared_key_heads) {
    Args a;
    a.q = {1, 3, 4 * DK};
    a.k = {1, 3, 1 * DK};
    a.v = {1, 3, 4 * DV};
    a.past = {1, 4, DK, DV};
    a.decay = {1, 3, 4};
    a.beta = {1, 3, 4};
    const auto op = make_op(a.make(), cfg(Rule::GATED_DELTA, 4, 4));
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 3, 4 * DV}));
}

TEST_F(LinearAttentionTypeProp, dynamic_batch_and_sequence) {
    Args a;
    a.q = {-1, -1, HQ * DK};
    a.k = {-1, -1, HKV * DK};
    a.v = {2, -1, HKV * DV};
    a.past = {-1, HKV, DK, DV};
    a.decay = {-1, 7, HKV * DK};
    a.beta = {-1, -1, HKV};
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 7, HQ * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, HKV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, dynamic_hidden_sizes) {
    Args a;
    a.q = {2, 5, -1};
    a.k = {2, 5, -1};
    a.v = {2, 5, -1};
    a.has_past = false;
    a.decay = {2, 5, -1};
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, -1}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, HKV, -1, -1}));
}

TEST_F(LinearAttentionTypeProp, head_sizes_from_past_state) {
    Args a;
    a.q = {2, 5, -1};
    a.v = {2, 5, -1};
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, HQ * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, HKV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, past_state_head_sizes_validate_key_and_decay) {
    Args bad_decay;
    bad_decay.q = bad_decay.v = {2, 5, -1};
    bad_decay.decay = {2, 5, 3};
    OV_EXPECT_THROW(make_op(bad_decay.make(), cfg()),
                    NodeValidationFailure,
                    HasSubstr("`decay` last dimension must be"));
    Args bad_key;
    bad_key.q = bad_key.v = {2, 5, -1};
    bad_key.k = {2, 5, DK + 1};
    OV_EXPECT_THROW(make_op(bad_key.make(), cfg()), NodeValidationFailure, HasSubstr("`key` hidden size"));
}

TEST_F(LinearAttentionTypeProp, empty_gate_constants_are_present) {
    Args a;
    a.q = {1, 0, HQ * DK};
    a.k = {1, 0, HKV * DK};
    a.v = {1, 0, HKV * DV};
    a.past = {1, HKV, DK, DV};
    auto args = a.make();
    args[4] = Constant::create(element::f32, Shape{1, 0, HKV}, {});
    args[5] = Constant::create(element::f32, Shape{1, 0, 1}, {});
    const auto op = make_op(args, cfg());
    EXPECT_TRUE(op->has_decay());
    EXPECT_TRUE(op->has_beta());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 0, HQ * DV}));
}

TEST_F(LinearAttentionTypeProp, dynamic_rank) {
    Args a;
    a.q = a.k = a.v = a.past = a.decay = a.beta = PartialShape::dynamic();
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, -1, -1}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{-1, HKV, -1, -1}));
}

TEST_F(LinearAttentionTypeProp, zero_sequence_length) {
    Args a;
    a.q = {1, 0, HQ * DK};
    a.k = {1, 0, HKV * DK};
    a.v = {1, 0, HKV * DV};
    a.past = {1, HKV, DK, DV};
    a.decay = {1, 0, HKV};
    a.beta = {1, 0, HKV};
    const auto op = make_op(a.make(), cfg());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 0, HQ * DV}));
}

TEST_F(LinearAttentionTypeProp, invalid_heads) {
    OV_EXPECT_THROW(make_op(Args{}.make(), cfg(Rule::GATED_DELTA, 0, HKV)),
                    NodeValidationFailure,
                    HasSubstr("positive q_num_heads and kv_num_heads"));
    OV_EXPECT_THROW(make_op(Args{}.make(), cfg(Rule::GATED_DELTA, 3, 2)),
                    NodeValidationFailure,
                    HasSubstr("must divide one another"));
}

TEST_F(LinearAttentionTypeProp, non_finite_scale) {
    auto config = cfg();
    config.scale = std::numeric_limits<float>::infinity();
    OV_EXPECT_THROW(make_op(Args{}.make(), config), NodeValidationFailure, HasSubstr("scale must be finite"));
}

TEST_F(LinearAttentionTypeProp, decay_and_beta_follow_update_rule) {
    Args no_decay;
    no_decay.has_decay = false;
    OV_EXPECT_THROW(make_op(no_decay.make(), cfg(Rule::GATED_DELTA)),
                    NodeValidationFailure,
                    HasSubstr("`decay` must be provided exactly for the gated update rules"));
    Args no_beta;
    no_beta.has_decay = no_beta.has_beta = false;
    OV_EXPECT_THROW(make_op(no_beta.make(), cfg(Rule::DELTA)),
                    NodeValidationFailure,
                    HasSubstr("`beta` must be provided exactly for the delta update rules"));
    OV_EXPECT_THROW(make_op(Args{}.make(), cfg(Rule::LINEAR)),
                    NodeValidationFailure,
                    HasSubstr("`decay` must be provided exactly"));
    Args gated;
    OV_EXPECT_THROW(make_op(gated.make(), cfg(Rule::GATED)),
                    NodeValidationFailure,
                    HasSubstr("`beta` must be provided exactly for the delta update rules"));
}

TEST_F(LinearAttentionTypeProp, invalid_hidden_sizes) {
    Args q_bad;
    q_bad.q = {2, 5, HQ * DK + 1};
    OV_EXPECT_THROW(make_op(q_bad.make(), cfg()), NodeValidationFailure, HasSubstr("`query` hidden size"));
    Args v_bad;
    v_bad.v = {2, 5, HKV * DV + 1};
    OV_EXPECT_THROW(make_op(v_bad.make(), cfg()), NodeValidationFailure, HasSubstr("`value` hidden size"));
    Args k_bad;
    k_bad.k = {2, 5, 3 * DK};  // 3 key heads do not divide kv_num_heads = 2
    OV_EXPECT_THROW(make_op(k_bad.make(), cfg()), NodeValidationFailure, HasSubstr("`key` hidden size"));
    Args zero;
    zero.q = {2, 5, 0};
    OV_EXPECT_THROW(make_op(zero.make(), cfg()), NodeValidationFailure, HasSubstr("positive multiple"));
}

TEST_F(LinearAttentionTypeProp, mismatched_batch_or_sequence) {
    Args a;
    a.k = {3, 5, HKV * DK};
    OV_EXPECT_THROW(make_op(a.make(), cfg()), NodeValidationFailure, HasSubstr("`key` batch and sequence"));
    Args b;
    b.beta = {2, 4, 1};
    OV_EXPECT_THROW(make_op(b.make(), cfg()), NodeValidationFailure, HasSubstr("`beta` batch and sequence"));
}

TEST_F(LinearAttentionTypeProp, invalid_gate_last_dimension) {
    Args a;
    a.decay = {2, 5, 3};
    OV_EXPECT_THROW(make_op(a.make(), cfg()), NodeValidationFailure, HasSubstr("`decay` last dimension"));
    Args b;
    b.beta = {2, 5, HKV * DK};
    OV_EXPECT_THROW(make_op(b.make(), cfg()), NodeValidationFailure, HasSubstr("`beta` last dimension"));
}

TEST_F(LinearAttentionTypeProp, invalid_past_state_shape) {
    Args a;
    a.past = {2, HKV, DV, DK};
    OV_EXPECT_THROW(make_op(a.make(), cfg()), NodeValidationFailure, HasSubstr("`past_state` shape"));
    Args b;
    b.past = {2, HKV, DK};
    OV_EXPECT_THROW(make_op(b.make(), cfg()), NodeValidationFailure, HasSubstr("`past_state` must be rank 4"));
    // A zero head size taken from past_state alone (dynamic query/value hidden sizes) is rejected.
    Args c;
    c.q = {2, 5, -1};
    c.v = {2, 5, -1};
    c.past = {2, HKV, DK, 0};
    OV_EXPECT_THROW(make_op(c.make(), cfg()), NodeValidationFailure, HasSubstr("head sizes must be positive"));
    c.past = {2, HKV, 0, DV};
    OV_EXPECT_THROW(make_op(c.make(), cfg()), NodeValidationFailure, HasSubstr("head sizes must be positive"));
}

TEST_F(LinearAttentionTypeProp, invalid_element_types) {
    Args a;
    a.t = element::i32;
    OV_EXPECT_THROW(make_op(a.make(), cfg()), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));
    Args b;
    b.state_t = element::i8;
    OV_EXPECT_THROW(make_op(b.make(), cfg()), NodeValidationFailure, HasSubstr("`past_state` must be f32"));
    auto args = Args{}.make();
    args[2] = param({2, 5, HKV * DV}, element::f16);
    OV_EXPECT_THROW(make_op(args, cfg()), NodeValidationFailure, HasSubstr("`value` element type must match"));
}

TEST_F(LinearAttentionTypeProp, dynamic_query_type_rejects_integer_inputs) {
    auto args = Args{}.make();
    args[0] = param({2, 5, HQ * DK}, element::dynamic);
    args[1] = param({2, 5, HKV * DK}, element::i32);
    OV_EXPECT_THROW(make_op(args, cfg()), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));
}

TEST_F(LinearAttentionTypeProp, clone_keeps_config) {
    const auto op = make_op(Args{}.make(), LinearAttention::Config{HQ, HKV, Rule::GATED_DELTA, 0.5f});
    const auto clone = ov::as_type_ptr<LinearAttention>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_scale(), 0.5f);
    EXPECT_EQ(clone->get_update_rule(), Rule::GATED_DELTA);
    EXPECT_EQ(clone->get_output_partial_shape(0), op->get_output_partial_shape(0));
}

}  // namespace ov::testing

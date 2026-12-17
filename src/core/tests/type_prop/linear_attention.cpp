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
using op::v0::Constant;
using op::v0::Parameter;
using op::v17::LinearAttention;
using Rule = LinearAttention::UpdateRule;
using ::testing::HasSubstr;

namespace {
constexpr int64_t B = 2, T = 5, HQ = 4, HK = 2, HV = 2, DK = 16, DV = 32;

Output<Node> param(const PartialShape& shape, element::Type t = element::f32) {
    return std::make_shared<Parameter>(t, shape);
}

Output<Node> absent(element::Type t = element::f32) {
    return Constant::create(t, Shape{0}, {});
}

// Inputs for gated_delta GQA: Hq = 4 query heads read Hv = 2 value heads, one key head per value head.
struct Args {
    PartialShape q{B, T, HQ, DK}, k{B, T, HK, DK}, v{B, T, HV, DV};
    PartialShape past{B, HV, DK, DV}, decay{B, T, HV}, beta{B, T, 1};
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

constexpr size_t out(LinearAttention::Outputs output) {
    return static_cast<size_t>(output);
}
constexpr auto OUTPUT = out(LinearAttention::Outputs::OUTPUT);
constexpr auto PRESENT = out(LinearAttention::Outputs::PRESENT_STATE);
constexpr auto STATES = out(LinearAttention::Outputs::STATES);
constexpr auto PAST_STATE = static_cast<size_t>(LinearAttention::Inputs::PAST_STATE);
constexpr auto DECAY = static_cast<size_t>(LinearAttention::Inputs::DECAY);
constexpr auto BETA = static_cast<size_t>(LinearAttention::Inputs::BETA);
}  // namespace

class LinearAttentionTypeProp : public TypePropOpTest<LinearAttention> {};

TEST_F(LinearAttentionTypeProp, default_ctor) {
    const auto op = make_op();
    op->set_arguments(Args{}.make());
    op->set_update_rule(Rule::GATED_DELTA);
    op->validate_and_infer_types();
    EXPECT_EQ(op->get_output_size(), 3);
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, gqa_static_shapes) {
    const auto op = make_op(Args{}.make());
    EXPECT_EQ(op->get_output_element_type(OUTPUT), element::f32);
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{B, HV, DK, DV}));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{B, T, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, more_value_heads_than_query_heads) {
    // ai.onnx LinearAttention-29 v_num_heads: Hq = Hk = 2 query/key heads shared by Hv = 6 value heads.
    Args a;
    a.q = {B, T, 2, DK};
    a.k = {B, T, 2, DK};
    a.v = {B, T, 6, DV};
    a.past = {B, 6, DK, DV};
    a.decay = {B, T, 6};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, 6, DV}));
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{B, 6, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, shared_key_heads) {
    Args a;
    a.k = {B, T, 1, DK};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, per_key_dimension_decay) {
    Args a;
    a.decay = {B, T, HV, DK};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{B, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, per_head_beta) {
    Args a;
    a.beta = {B, T, HV};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, beta_head_interval_may_be_shared) {
    // [1, 2] may be 1 (shared) at runtime, so it must not be merged into Hv = 4 and rejected.
    Args a;
    a.beta = {B, T, Dimension(1, 2)};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, linear_rule_without_optional_inputs) {
    Args a;
    a.has_past = a.has_decay = a.has_beta = false;
    const auto op = make_op(a.make(), Rule::LINEAR);
    EXPECT_FALSE(op->is_present(LinearAttention::Inputs::PAST_STATE));
    EXPECT_EQ(op->get_output_element_type(PRESENT), element::f32);
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{B, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, trailing_optional_inputs_omitted) {
    auto args = Args{}.make();
    args.resize(3);
    const auto op = make_op(args, Rule::LINEAR);
    EXPECT_FALSE(op->is_present(LinearAttention::Inputs::PAST_STATE));
    EXPECT_FALSE(op->is_present(LinearAttention::Inputs::BETA));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{B, T, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, delta_rule_with_absent_decay) {
    Args a;
    a.has_decay = false;
    const auto op = make_op(a.make(), Rule::DELTA);
    EXPECT_FALSE(op->is_present(LinearAttention::Inputs::DECAY));
    EXPECT_TRUE(op->is_present(LinearAttention::Inputs::BETA));
}

TEST_F(LinearAttentionTypeProp, state_type_follows_past_state) {
    Args a;
    a.t = element::f16;
    a.state_t = element::f32;
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_element_type(OUTPUT), element::f16);
    EXPECT_EQ(op->get_output_element_type(PRESENT), element::f32);
    EXPECT_EQ(op->get_output_element_type(STATES), element::f32);
}

TEST_F(LinearAttentionTypeProp, state_type_follows_query_without_past_state) {
    Args a;
    a.t = element::bf16;
    a.has_past = false;
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_element_type(PRESENT), element::bf16);
    EXPECT_EQ(op->get_output_element_type(STATES), element::bf16);
}

TEST_F(LinearAttentionTypeProp, dynamic_batch_and_sequence) {
    Args a;
    a.q = {-1, -1, HQ, DK};
    a.k = {-1, -1, HK, DK};
    a.v = {-1, -1, HV, DV};
    a.past = {-1, HV, DK, DV};
    a.decay = {-1, -1, HV};
    a.beta = {-1, -1, 1};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{-1, -1, HQ, DV}));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{-1, -1, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, batch_and_sequence_merged_across_inputs) {
    Args a;
    a.q = {-1, -1, HQ, DK};
    a.k = {B, -1, HK, DK};
    a.v = {-1, T, HV, DV};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, head_sizes_from_past_state) {
    Args a;
    a.q = {B, T, HQ, -1};
    a.k = {B, T, HK, -1};
    a.v = {B, T, HV, -1};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{B, T, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, value_heads_from_past_state) {
    Args a;
    a.v = {B, T, -1, DV};
    a.decay = {B, T, -1};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{B, HV, DK, DV}));
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, dynamic_heads_give_dynamic_output_heads) {
    Args a;
    a.q = {B, T, -1, DK};
    a.has_past = false;
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{B, T, -1, DV}));
}

TEST_F(LinearAttentionTypeProp, interval_dimensions) {
    Args a;
    a.q = {{1, 4}, {1, 64}, HQ, DK};
    a.k = {{2, 8}, -1, HK, DK};
    a.v = {-1, {16, 128}, HV, DV};
    a.past = {-1, HV, DK, DV};
    a.decay = {-1, -1, HV};
    a.beta = {-1, -1, 1};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{{2, 4}, {16, 64}, HQ, DV}));
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{{2, 4}, HV, DK, DV}));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{{2, 4}, {16, 64}, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, symbols_propagate) {
    Args a;
    a.q = {-1, -1, HQ, DK};
    a.k = {-1, -1, HK, DK};
    a.v = {-1, -1, HV, DV};
    a.past = {-1, HV, DK, DV};
    a.decay = {-1, -1, HV};
    a.beta = {-1, -1, 1};
    auto symbols = set_shape_symbols(a.q);
    const auto op = make_op(a.make());
    const auto out_symbols = get_shape_symbols(op->get_output_partial_shape(OUTPUT));
    EXPECT_EQ(out_symbols[0], symbols[0]);
    EXPECT_EQ(out_symbols[1], symbols[1]);
    const auto states_symbols = get_shape_symbols(op->get_output_partial_shape(STATES));
    EXPECT_EQ(states_symbols[0], symbols[0]);
    EXPECT_EQ(states_symbols[1], symbols[1]);
}

TEST_F(LinearAttentionTypeProp, dynamic_rank) {
    Args a;
    a.q = a.k = a.v = a.past = a.decay = a.beta = PartialShape::dynamic();
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), PartialShape::dynamic(4));
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), PartialShape::dynamic(4));
    EXPECT_EQ(op->get_output_partial_shape(STATES), PartialShape::dynamic(5));
}

TEST_F(LinearAttentionTypeProp, zero_sequence_length) {
    Args a;
    a.q = {1, 0, HQ, DK};
    a.k = {1, 0, HK, DK};
    a.v = {1, 0, HV, DV};
    a.past = {1, HV, DK, DV};
    a.decay = {1, 0, HV};
    a.beta = {1, 0, HV};
    const auto op = make_op(a.make());
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{1, 0, HQ, DV}));
    EXPECT_EQ(op->get_output_partial_shape(PRESENT), (PartialShape{1, HV, DK, DV}));
    EXPECT_EQ(op->get_output_partial_shape(STATES), (PartialShape{1, 0, HV, DK, DV}));
}

TEST_F(LinearAttentionTypeProp, empty_gate_constants_are_present) {
    // Only Shape{0} marks an absent input: empty [1, 0, H] gates of an empty sequence are present.
    Args a;
    a.q = {1, 0, HQ, DK};
    a.k = {1, 0, HK, DK};
    a.v = {1, 0, HV, DV};
    a.past = {1, HV, DK, DV};
    auto args = a.make();
    args[DECAY] = Constant::create(element::f32, Shape{1, 0, HV}, {});
    args[BETA] = Constant::create(element::f32, Shape{1, 0, 1}, {});
    const auto op = make_op(args);
    EXPECT_TRUE(op->is_present(LinearAttention::Inputs::DECAY));
    EXPECT_TRUE(op->is_present(LinearAttention::Inputs::BETA));
    EXPECT_EQ(op->get_output_partial_shape(OUTPUT), (PartialShape{1, 0, HQ, DV}));
}

TEST_F(LinearAttentionTypeProp, invalid_input_count) {
    auto args = Args{}.make();
    args.resize(2);
    OV_EXPECT_THROW(make_op(args), NodeValidationFailure, HasSubstr("expects 3 to 6 inputs"));
}

TEST_F(LinearAttentionTypeProp, non_finite_scale) {
    OV_EXPECT_THROW(make_op(Args{}.make(), Rule::GATED_DELTA, std::numeric_limits<float>::infinity()),
                    NodeValidationFailure,
                    HasSubstr("scale must be finite"));
}

TEST_F(LinearAttentionTypeProp, gated_rule_requires_decay) {
    Args a;
    a.has_decay = false;
    OV_EXPECT_THROW(make_op(a.make(), Rule::GATED_DELTA),
                    NodeValidationFailure,
                    HasSubstr("`decay` must be provided exactly for the gated update rules"));
}

TEST_F(LinearAttentionTypeProp, linear_rule_rejects_decay) {
    Args a;
    a.has_beta = false;
    OV_EXPECT_THROW(make_op(a.make(), Rule::LINEAR),
                    NodeValidationFailure,
                    HasSubstr("`decay` must be provided exactly"));
}

TEST_F(LinearAttentionTypeProp, delta_rule_requires_beta) {
    Args a;
    a.has_decay = a.has_beta = false;
    OV_EXPECT_THROW(make_op(a.make(), Rule::DELTA),
                    NodeValidationFailure,
                    HasSubstr("`beta` must be provided exactly for the delta update rules"));
}

TEST_F(LinearAttentionTypeProp, gated_rule_rejects_beta) {
    OV_EXPECT_THROW(make_op(Args{}.make(), Rule::GATED),
                    NodeValidationFailure,
                    HasSubstr("`beta` must be provided exactly for the delta update rules"));
}

TEST_F(LinearAttentionTypeProp, invalid_qkv_rank) {
    Args a;
    a.q = {B, T, HQ * DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`query` must be rank 4"));
}

TEST_F(LinearAttentionTypeProp, key_head_size_mismatch) {
    Args a;
    a.k = {B, T, HK, DK + 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`key` head size"));
}

TEST_F(LinearAttentionTypeProp, key_heads_do_not_divide_value_heads) {
    Args a;
    a.k = {B, T, 3, DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("must be a positive multiple of key heads"));
}

TEST_F(LinearAttentionTypeProp, query_and_value_heads_do_not_divide) {
    Args a;
    a.q = {B, T, 3, DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("must divide one another"));
}

TEST_F(LinearAttentionTypeProp, zero_heads) {
    Args a;
    a.q = {B, T, 0, DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("Head counts must be positive"));
}

TEST_F(LinearAttentionTypeProp, zero_head_size) {
    Args a;
    a.v = {B, T, HV, 0};
    a.past = {B, HV, DK, 0};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("must be positive"));
}

TEST_F(LinearAttentionTypeProp, zero_head_size_from_past_state_alone) {
    Args a;
    a.q = {B, T, HQ, -1};
    a.k = {B, T, HK, -1};
    a.past = {B, HV, 0, DV};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("Head size dk must be positive"));
}

TEST_F(LinearAttentionTypeProp, mismatched_batch) {
    Args a;
    a.k = {B + 1, T, HK, DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`key` batch and sequence"));
}

TEST_F(LinearAttentionTypeProp, mismatched_gate_sequence) {
    Args a;
    a.beta = {B, T + 1, 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`beta` batch and sequence"));
}

TEST_F(LinearAttentionTypeProp, invalid_decay_heads) {
    Args a;
    a.decay = {B, T, HV + 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`decay` head dimension"));
}

TEST_F(LinearAttentionTypeProp, invalid_decay_last_dimension) {
    Args a;
    a.decay = {B, T, HV, DK + 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`decay` last dimension"));
}

TEST_F(LinearAttentionTypeProp, invalid_beta_heads) {
    Args a;
    a.beta = {B, T, HV + 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`beta` head dimension"));
}

TEST_F(LinearAttentionTypeProp, rank_4_beta_rejected) {
    Args a;
    a.beta = {B, T, HV, 1};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`beta` must be rank 3"));
}

TEST_F(LinearAttentionTypeProp, invalid_past_state_shape) {
    Args a;
    a.past = {B, HV + 1, DK, DV};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`past_state` shape"));
}

TEST_F(LinearAttentionTypeProp, invalid_past_state_rank) {
    Args a;
    a.past = {B, HV, DK};
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`past_state` must be rank 4"));
}

TEST_F(LinearAttentionTypeProp, integer_data_rejected) {
    Args a;
    a.t = element::i32;
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));
}

TEST_F(LinearAttentionTypeProp, integer_state_rejected) {
    Args a;
    a.state_t = element::i8;
    OV_EXPECT_THROW(make_op(a.make()), NodeValidationFailure, HasSubstr("`past_state` must be f32"));
}

TEST_F(LinearAttentionTypeProp, mismatched_data_types) {
    auto args = Args{}.make();
    args[2] = param({B, T, HV, DV}, element::f16);
    OV_EXPECT_THROW(make_op(args), NodeValidationFailure, HasSubstr("`value` element type must match"));
}

TEST_F(LinearAttentionTypeProp, dynamic_query_type_rejects_integer_inputs) {
    auto args = Args{}.make();
    args[0] = param({B, T, HQ, DK}, element::dynamic);
    args[1] = param({B, T, HK, DK}, element::i32);
    OV_EXPECT_THROW(make_op(args), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));
}

TEST_F(LinearAttentionTypeProp, clone_keeps_attributes) {
    const auto op = make_op(Args{}.make(), Rule::GATED_DELTA, 0.5f);
    const auto clone = ov::as_type_ptr<LinearAttention>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_scale(), 0.5f);
    EXPECT_EQ(clone->get_update_rule(), Rule::GATED_DELTA);
    EXPECT_EQ(clone->get_output_partial_shape(OUTPUT), op->get_output_partial_shape(OUTPUT));
}

}  // namespace ov::testing

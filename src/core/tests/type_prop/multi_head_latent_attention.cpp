// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <gtest/gtest.h>

#include <limits>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::testing {
using op::internal::MultiHeadLatentAttention;
using op::v0::Constant;
using op::v0::Parameter;
using ::testing::HasSubstr;

namespace {
constexpr int64_t N = 4, D = 96, DV = 64, VOFF = 16;

MultiHeadLatentAttention::Config cfg(int64_t v_head_size = DV, int64_t v_offset = VOFF) {
    return {N, v_head_size, v_offset, 0.125f};
}

OutputVector make_args(const PartialShape& q,
                       const PartialShape& k,
                       const Output<Node>& past,
                       const Output<Node>& total,
                       element::Type t = element::f32) {
    const auto batch = q.rank().is_static() ? q[0] : Dimension::dynamic();
    return {std::make_shared<Parameter>(t, q),
            std::make_shared<Parameter>(t, k),
            past,
            std::make_shared<Parameter>(element::i32, PartialShape{batch}),
            total};
}

Output<Node> past_param(const PartialShape& shape, element::Type t = element::f32) {
    return std::make_shared<Parameter>(t, shape);
}

Output<Node> no_past(element::Type t = element::f32) {
    return Constant::create(t, Shape{0}, {});
}

Output<Node> total_param() {
    return std::make_shared<Parameter>(element::i32, PartialShape{1});
}

Output<Node> total_const(int32_t v) {
    return Constant::create(element::i32, Shape{1}, {v});
}

}  // namespace

class MlaTypeProp : public TypePropOpTest<MultiHeadLatentAttention> {
protected:
    std::shared_ptr<MultiHeadLatentAttention> make_mla(const OutputVector& args,
                                                       const MultiHeadLatentAttention::Config& config = cfg()) {
        return make_op(args, config);
    }
};

TEST_F(MlaTypeProp, no_past) {
    const auto op = make_mla(make_args({2, 5, N * D}, {2, 5, D}, no_past(element::f16), total_param(), element::f16));
    EXPECT_FALSE(op->has_past());
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_element_type(1), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, N * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, 1, 5, D}));
}

TEST_F(MlaTypeProp, empty_past) {
    const auto op = make_mla(make_args({2, 5, N * D}, {2, 5, D}, past_param({2, 1, 0, D}), total_param()));
    EXPECT_TRUE(op->has_past());
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, 1, 5, D}));
}

TEST_F(MlaTypeProp, preallocated_constant_total) {
    const auto op = make_mla(make_args({1, 3, N * D}, {1, 3, D}, past_param({1, 1, 64, D}), total_const(20)));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 1, 64, D}));
}

TEST_F(MlaTypeProp, growing_constant_total) {
    const auto op = make_mla(make_args({1, 3, N * D}, {1, 3, D}, past_param({1, 1, 8, D}), total_const(11)));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 1, 11, D}));
}

TEST_F(MlaTypeProp, runtime_total_bounds_present) {
    const auto op = make_mla(make_args({1, 1, N * D}, {1, 1, D}, past_param({1, 1, 32, D}), total_param()));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{1, 1, Dimension(32, 33), D}));
}

TEST_F(MlaTypeProp, dynamic_shapes) {
    const auto op = make_mla(make_args({-1, -1, N * D}, {-1, -1, -1}, past_param({-1, 1, -1, -1}), total_param()));
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, -1, N * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{-1, 1, -1, D}));
}

TEST_F(MlaTypeProp, dynamic_rank) {
    const auto op = make_mla(make_args(PartialShape::dynamic(),
                                       PartialShape::dynamic(),
                                       past_param(PartialShape::dynamic()),
                                       total_param()));
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, -1, N * DV}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{-1, 1, -1, -1}));
}

TEST_F(MlaTypeProp, hidden_not_divisible) {
    OV_EXPECT_THROW(std::ignore = make_mla(make_args({1, 2, N * D + 1}, {1, 2, D}, no_past(), total_param())),
                    NodeValidationFailure,
                    HasSubstr("must be divisible by num_heads"));
}

TEST_F(MlaTypeProp, value_outside_row) {
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D}, no_past(), total_param()), cfg(DV, D - DV + 1)),
        NodeValidationFailure,
        HasSubstr("must not exceed head_size"));
}

TEST_F(MlaTypeProp, key_shape_mismatch) {
    OV_EXPECT_THROW(std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D + 1}, no_past(), total_param())),
                    NodeValidationFailure,
                    HasSubstr("`key` shape"));
}

TEST_F(MlaTypeProp, past_shape_mismatch) {
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D}, past_param({1, 2, 8, D}), total_param())),
        NodeValidationFailure,
        HasSubstr("`past_kv` shape"));
}

TEST_F(MlaTypeProp, bad_growing_total) {
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 3, N * D}, {1, 3, D}, past_param({1, 1, 8, D}), total_const(12))),
        NodeValidationFailure,
        HasSubstr("must equal past_sequence_length + sequence_length"));
}

TEST_F(MlaTypeProp, first_prompt_constant_total_must_match_query_length) {
    OV_EXPECT_THROW(std::ignore = make_mla(make_args({1, 3, N * D}, {1, 3, D}, no_past(), total_const(4))),
                    NodeValidationFailure,
                    HasSubstr("must equal past_sequence_length + sequence_length"));
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 3, N * D}, {1, 3, D}, past_param({1, 1, 16, D}), total_const(2))),
        NodeValidationFailure,
        HasSubstr("at least sequence_length"));
}

TEST_F(MlaTypeProp, bounded_cache_preserves_present_length_bounds) {
    const auto past = past_param({1, 1, Dimension(4, 16), D});
    const auto q = PartialShape{1, Dimension(1, 3), N * D};
    const auto k = PartialShape{1, Dimension(1, 3), D};
    EXPECT_EQ(make_mla(make_args(q, k, past, total_const(8)))->get_output_partial_shape(1)[2], Dimension(8, 16));
    EXPECT_EQ(make_mla(make_args(q, k, past, total_param()))->get_output_partial_shape(1)[2], Dimension(4, 19));
    OV_EXPECT_THROW(std::ignore = make_mla(make_args(q, k, past, total_const(20))),
                    NodeValidationFailure,
                    HasSubstr("must equal past_sequence_length + sequence_length"));
}

TEST_F(MlaTypeProp, invalid_attributes) {
    OV_EXPECT_THROW(std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D}, no_past(), total_param()),
                                           MultiHeadLatentAttention::Config{N, DV, VOFF, 0.0f}),
                    NodeValidationFailure,
                    HasSubstr("to be positive"));
}

TEST_F(MlaTypeProp, invalid_query_type) {
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D}, no_past(element::i32), total_param(), element::i32)),
        NodeValidationFailure,
        HasSubstr("must be f32, f16 or bf16"));
}

TEST_F(MlaTypeProp, dynamic_query_type_rejects_integer_key_or_past) {
    auto args = make_args({1, 2, N * D}, {1, 2, D}, no_past(), total_param());
    args[0] = std::make_shared<Parameter>(element::dynamic, PartialShape{1, 2, N * D});
    args[1] = std::make_shared<Parameter>(element::i32, PartialShape{1, 2, D});
    OV_EXPECT_THROW(std::ignore = make_mla(args), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));

    args[1] = std::make_shared<Parameter>(element::dynamic, PartialShape{1, 2, D});
    args[2] = std::make_shared<Parameter>(element::i32, PartialShape{1, 1, 4, D});
    OV_EXPECT_THROW(std::ignore = make_mla(args), NodeValidationFailure, HasSubstr("must be f32, f16 or bf16"));

    args[2] = std::make_shared<Parameter>(element::f16, PartialShape{1, 1, 4, D});
    EXPECT_EQ(make_mla(args)->get_output_element_type(0), element::f16);
}

TEST_F(MlaTypeProp, invalid_seqlens_type) {
    auto args = make_args({1, 2, N * D}, {1, 2, D}, no_past(), total_param());
    args[3] = std::make_shared<Parameter>(element::f32, PartialShape{1});
    OV_EXPECT_THROW(std::ignore = make_mla(args), NodeValidationFailure, HasSubstr("must be integral"));
}

TEST_F(MlaTypeProp, seqlens_batch_mismatch) {
    auto args = make_args({2, 3, N * D}, {2, 3, D}, no_past(), total_param());
    args[3] = std::make_shared<Parameter>(element::i32, PartialShape{1});
    OV_EXPECT_THROW(std::ignore = make_mla(args), NodeValidationFailure, HasSubstr("one length per batch entry"));
}

TEST_F(MlaTypeProp, total_sequence_length_must_hold_one_element) {
    for (const auto& total : {Shape{0}, Shape{2}}) {
        auto args = make_args({1, 3, N * D}, {1, 3, D}, no_past(), total_param());
        args[4] = std::make_shared<Parameter>(element::i32, total);
        OV_EXPECT_THROW(std::ignore = make_mla(args), NodeValidationFailure, HasSubstr("scalar or hold one element"));
    }
}

TEST_F(MlaTypeProp, seqlens_dynamic_batch_is_merged) {
    auto args = make_args({-1, 3, N * D}, {-1, 3, D}, no_past(), total_param());
    args[3] = std::make_shared<Parameter>(element::i32, PartialShape{4});
    EXPECT_EQ(make_mla(args)->get_output_partial_shape(0), (PartialShape{4, 3, N * DV}));
}

TEST_F(MlaTypeProp, v_offset_overflow) {
    OV_EXPECT_THROW(
        std::ignore = make_mla(make_args({1, 2, N * D}, {1, 2, D}, no_past(), total_param()),
                               MultiHeadLatentAttention::Config{N, DV, std::numeric_limits<int64_t>::max(), 0.125f}),
        NodeValidationFailure,
        HasSubstr("must fit in int64"));
}

TEST_F(MlaTypeProp, present_length_bound_does_not_overflow) {
    const auto huge = std::numeric_limits<int64_t>::max() - 2;
    auto args = make_args({1, 4, N * D}, {1, 4, D}, past_param({1, 1, huge, D}), total_param());
    std::shared_ptr<MultiHeadLatentAttention> mla;
    OV_ASSERT_NO_THROW(mla = make_mla(args));
    EXPECT_EQ(mla->get_output_partial_shape(1)[2].get_min_length(), huge);
}

TEST_F(MlaTypeProp, num_heads_product_overflow) {
    OV_EXPECT_THROW(std::ignore = make_mla(make_args({1, 2, Dimension::dynamic()}, {1, 2, 8}, no_past(), total_param()),
                                           MultiHeadLatentAttention::Config{int64_t{1} << 62, 4, 0, 0.125f}),
                    NodeValidationFailure,
                    HasSubstr("must fit in int64"));
}
}  // namespace ov::testing

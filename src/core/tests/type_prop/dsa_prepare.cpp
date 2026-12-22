// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsa_prepare.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "dsa_prepare_shape_inference.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::testing {
namespace {

using op::internal::DSAPrepare;
using op::v0::Constant;
using op::v0::Parameter;
using In = DSAPrepare::InputIdx;

constexpr int64_t key_block_size = 4;

// Two rows of three new tokens, Di = 8, so [key | gate] rows are 16 wide.
OutputVector make_dsa_prepare_inputs(const element::Type& type = element::f32) {
    return {std::make_shared<Parameter>(type, PartialShape{2, 3, 16}),
            std::make_shared<Parameter>(type, PartialShape{2, 5, 8}),
            std::make_shared<Parameter>(element::i32, PartialShape{2}),
            std::make_shared<Parameter>(type, PartialShape{2, key_block_size - 1, 16}),
            std::make_shared<Parameter>(type, PartialShape{8, key_block_size})};
}

std::shared_ptr<Parameter> param(const PartialShape& shape, const element::Type& type = element::f32) {
    return std::make_shared<Parameter>(type, shape);
}

}  // namespace

TEST(type_prop, dsa_prepare_output_shape_and_type) {
    const auto op = std::make_shared<DSAPrepare>(make_dsa_prepare_inputs(element::f16), key_block_size);

    ASSERT_EQ(op->get_output_size(), DSAPrepare::OutputIdx::COUNT);
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_element_type(1), element::f16);
    // The block count depends on the key_length values.
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, -1, 8}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, key_block_size - 1, 16}));

    const auto clone = ov::as_type_ptr<DSAPrepare>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_key_block_size(), key_block_size);
}

TEST(type_prop, dsa_prepare_constant_key_length_gives_block_count) {
    auto inputs = make_dsa_prepare_inputs();
    // 22 and 9 valid tokens: the longest row has five complete blocks, and four of them come from the past.
    inputs[In::KEY_LENGTH] = Constant::create(element::i64, Shape{2}, {22, 9});
    const auto op = std::make_shared<DSAPrepare>(inputs, key_block_size);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, 8}));

    inputs[In::PAST_BLOCK_INDEX_KEYS] = param({2, 3, 8});
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("cover the complete blocks of the past tokens"));

    inputs = make_dsa_prepare_inputs();
    inputs[In::KEY_LENGTH] = Constant::create(element::i32, Shape{2}, {3, 2});
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("number of new rows"));
    inputs[In::KEY_LENGTH] = Constant::create(element::i32, Shape{1}, {-4});
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("non-negative key_length values"));
}

TEST(type_prop, dsa_prepare_reads_key_length_through_constant_subgraph) {
    auto inputs = make_dsa_prepare_inputs();
    // max position + 1, as a model builder computes it.
    inputs[In::KEY_LENGTH] = std::make_shared<op::v1::Add>(Constant::create(element::i32, {2}, {21, 8}),
                                                           Constant::create(element::i32, {1}, {1}));
    const auto op = std::make_shared<DSAPrepare>(inputs, key_block_size);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, 5, 8}));
}

TEST(type_prop, dsa_prepare_shape_infer_takes_key_length_from_accessor) {
    const auto inputs = make_dsa_prepare_inputs();
    const auto op = std::make_shared<DSAPrepare>(inputs, key_block_size);
    std::vector<int32_t> lengths{22, 9};
    const std::unordered_map<size_t, Tensor> values{{In::KEY_LENGTH, Tensor(element::i32, Shape{2}, lengths.data())}};
    std::vector<PartialShape> shapes;
    for (const auto& input : inputs) {
        shapes.push_back(input.get_partial_shape());
    }
    const auto outputs = op::internal::shape_infer(op.get(), shapes, make_tensor_accessor(values));
    EXPECT_EQ(outputs[0], (PartialShape{2, 5, 8}));
    EXPECT_EQ(outputs[1], (PartialShape{2, key_block_size - 1, 16}));
}

TEST(type_prop, dsa_prepare_reconciles_dynamic_widths) {
    // The raw row width is dynamic: the head size comes from the cached blocks and fixes the row width.
    auto inputs = make_dsa_prepare_inputs();
    inputs[In::RAW_INDEX_KEYS] = param({-1, -1, -1});
    inputs[In::PAST_INCOMPLETE_RAW_KEYS] = param({-1, key_block_size - 1, -1});
    inputs[In::POOL_BIAS] = param({-1, key_block_size});
    auto op = std::make_shared<DSAPrepare>(inputs, key_block_size);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{2, -1, 8}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{2, key_block_size - 1, 16}));

    // The row width is known from the incomplete state alone; it must still be twice the head size.
    inputs[In::PAST_INCOMPLETE_RAW_KEYS] = param({-1, key_block_size - 1, 32});
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("rows of width 2*Di"));

    // Fully dynamic inputs stay dynamic.
    op = std::make_shared<DSAPrepare>(OutputVector{param(PartialShape::dynamic()),
                                                   param(PartialShape::dynamic()),
                                                   param(PartialShape::dynamic(), element::i64),
                                                   param(PartialShape::dynamic()),
                                                   param(PartialShape::dynamic())},
                                      key_block_size);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{-1, -1, -1}));
    EXPECT_EQ(op->get_output_partial_shape(1), (PartialShape{-1, key_block_size - 1, -1}));
}

TEST(type_prop, dsa_prepare_checks_bounded_widths) {
    auto inputs = make_dsa_prepare_inputs();
    for (const auto i : {In::RAW_INDEX_KEYS, In::PAST_INCOMPLETE_RAW_KEYS}) {
        inputs[i] = param({2, 3, Dimension(18, 20)});
    }
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("width 2*Di"));
    inputs[In::POOL_BIAS] = param({Dimension(8, 9), key_block_size});
    inputs[In::PAST_BLOCK_INDEX_KEYS] = param({2, 5, Dimension(8, 10)});
    const auto op = std::make_shared<DSAPrepare>(inputs, key_block_size);
    EXPECT_EQ(op->get_output_partial_shape(0)[2], Dimension(9));
    EXPECT_EQ(op->get_output_partial_shape(1)[2], Dimension(18));
}

TEST(type_prop, dsa_prepare_rejects_incompatible_shapes) {
    const auto expect_throw = [](size_t input, const PartialShape& shape, const char* message) {
        auto inputs = make_dsa_prepare_inputs();
        inputs[input] = param(shape, inputs[input].get_element_type());
        OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                        NodeValidationFailure,
                        ::testing::HasSubstr(message));
    };
    expect_throw(In::RAW_INDEX_KEYS, {2, 3, 16, 1}, "raw_index_keys shaped");
    expect_throw(In::RAW_INDEX_KEYS, {2, 3, 15}, "disagree on the [key | gate] row width");
    expect_throw(In::RAW_INDEX_KEYS, {2, 3, 32}, "disagree on the [key | gate] row width");
    expect_throw(In::RAW_INDEX_KEYS, {3, 3, 16}, "disagree on the batch");
    expect_throw(In::PAST_BLOCK_INDEX_KEYS, {2, 5, 16}, "disagree on the head size");
    expect_throw(In::KEY_LENGTH, {3}, "key_length of size 1 or the batch");
    expect_throw(In::KEY_LENGTH, {2, 1}, "key_length shaped");
    expect_throw(In::PAST_INCOMPLETE_RAW_KEYS, {2, key_block_size, 16}, "past_incomplete_raw_keys shaped");
    expect_throw(In::POOL_BIAS, {8, key_block_size + 1}, "pool_bias shaped");
    expect_throw(In::POOL_BIAS, {16, key_block_size}, "disagree on the head size");

    // An odd row width cannot hold [key | gate].
    auto inputs = make_dsa_prepare_inputs();
    inputs[In::RAW_INDEX_KEYS] = param({2, 3, 15});
    inputs[In::PAST_INCOMPLETE_RAW_KEYS] = param({2, key_block_size - 1, 15});
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("rows of an even width"));
}

TEST(type_prop, dsa_prepare_rejects_invalid_types_arity_and_block_size) {
    // Every floating-point input, pool_bias included, has the precision of the raw keys.
    for (const auto input :
         {In::RAW_INDEX_KEYS, In::PAST_BLOCK_INDEX_KEYS, In::PAST_INCOMPLETE_RAW_KEYS, In::POOL_BIAS}) {
        auto inputs = make_dsa_prepare_inputs(element::f16);
        inputs[input] = param(inputs[input].get_partial_shape(), element::f32);
        OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                        NodeValidationFailure,
                        ::testing::HasSubstr("share one element type"));
    }
    auto inputs = make_dsa_prepare_inputs(element::i32);
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("floating-point inputs"));
    inputs = make_dsa_prepare_inputs();
    inputs[In::KEY_LENGTH] = param({2}, element::f32);
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("i32 or i64 key_length"));

    inputs = make_dsa_prepare_inputs();
    inputs.pop_back();
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(inputs, key_block_size),
                    NodeValidationFailure,
                    ::testing::HasSubstr("expects 5 inputs"));
    OV_EXPECT_THROW(std::ignore = std::make_shared<DSAPrepare>(make_dsa_prepare_inputs(), 1),
                    NodeValidationFailure,
                    ::testing::HasSubstr("key_block_size greater than 1"));
}

}  // namespace ov::testing

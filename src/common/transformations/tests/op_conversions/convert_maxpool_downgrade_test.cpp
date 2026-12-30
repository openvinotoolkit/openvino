// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v8 = ov::op::v8;
namespace {

template <typename Pool>
std::shared_ptr<ov::Model> create_pool(const ov::op::RoundingType rounding_type,
                                       const ov::PartialShape& input_shape = {1, 3, 64, 64},
                                       const ov::Shape& pads_end = {1, 1},
                                       const ov::Strides& dilations = {1, 1},
                                       const ov::op::PadType auto_pad = ov::op::PadType::EXPLICIT,
                                       const ov::Shape& pads_begin = {1, 1}) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
    const auto pool = std::make_shared<Pool>(input,
                                             ov::Strides{2, 2},
                                             dilations,
                                             pads_begin,
                                             pads_end,
                                             ov::Shape{2, 2},
                                             rounding_type,
                                             auto_pad,
                                             ov::element::i64,
                                             2);
    pool->set_friendly_name("max_pool");
    return std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, ConvertMaxPool8ToMaxPool1) {
    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        ov::Strides strides{1}, dilations{1};
        ov::Shape pads_begin{0}, pads_end{0}, kernel{1};
        auto maxpool_8 = std::make_shared<v8::MaxPool>(data, strides, dilations, pads_begin, pads_end, kernel);
        auto result = std::make_shared<v0::Result>(maxpool_8->output(0));
        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
        manager.register_pass<ov::pass::ConvertMaxPool8ToMaxPool1>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        ov::Strides strides{1};
        ov::Shape pads_begin{0}, pads_end{0}, kernel{1};
        auto maxpool_1 = std::make_shared<v1::MaxPool>(data, strides, pads_begin, pads_end, kernel);
        auto result = std::make_shared<v0::Result>(maxpool_1->output(0));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_torch_padded_indices) {
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL_TORCH, {1, 1, 3, 3}, {0, 0});
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR, {1, 1, 3, 3});
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_torch_dynamic) {
    const ov::PartialShape shape{-1, 3, -1, -1};
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL_TORCH, shape, {1, 1}, {1, 2});
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR, shape, {1, 2}, {1, 2});
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_torch_valid) {
    const ov::PartialShape shape{1, 1, 3, 5};
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL_TORCH,
                                              shape,
                                              {0, 0},
                                              {1, 1},
                                              ov::op::PadType::VALID,
                                              {0, 0});
    model_ref =
        create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR, shape, {1, 1}, {1, 1}, ov::op::PadType::EXPLICIT, {0, 0});
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_torch_same_lower) {
    const ov::PartialShape shape{1, 1, -1, -1};
    const auto pad = ov::op::PadType::SAME_LOWER;
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL_TORCH, shape, {0, 0}, {1, 1}, pad);
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR, shape, {0, 0}, {1, 1}, pad);
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_torch_large_end_pad) {
    const ov::PartialShape shape{1, 1, 3, 3};
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL_TORCH, shape, {2, 3});
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR, shape, {1, 2});
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_ceil_to_ceil) {
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::CEIL);
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::CEIL);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_floor_to_floor) {
    model = create_pool<ov::op::v14::MaxPool>(ov::op::RoundingType::FLOOR);
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    model_ref = create_pool<v8::MaxPool>(ov::op::RoundingType::FLOOR);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertMaxPool14ToMaxPool8_incorrect_version) {
    manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
    model = create_pool<v8::MaxPool>(ov::op::RoundingType::CEIL);
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/convert_u4_weights_zero_point_to_scalar.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/manager.hpp"

using namespace testing;
using namespace ov;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
TEST_F(TransformationTestsF, ConvertU4WeightsFloatZeroPointToScalar) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    {
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, decompression_shape, {8.1f});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
        manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
    }
    {
        ov::Shape scalar_shape{};
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, scalar_shape, {8.1f});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model_ref = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
    }
    comparator.enable(FunctionsComparator::ACCURACY);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertU4WeightsU4ZeroPointToScalar) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    {
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(weights_precision, decompression_shape, {8});
        auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
        manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
    }
    {
        ov::Shape scalar_shape{};
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(weights_precision, scalar_shape, {8});
        auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model_ref = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
    }
    comparator.enable(FunctionsComparator::ACCURACY);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertU4WeightsFloatZeroPointToScalarWeightsWithBiggerRank) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{64};
    {
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, decompression_shape, {8});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
        manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
    }
    {
        ov::Shape scalar_shape{};
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, scalar_shape, {8});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
        auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
        model_ref = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
    }
    comparator.enable(FunctionsComparator::ACCURACY);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FuseU4WeightsAndZeroPointNotScalarLikeZP) {
    auto weights_precision = ov::element::u8;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    std::vector<int> zero_point_values(ov::shape_size(decompression_shape), 8);
    zero_point_values.back() = 6;
    auto zero_point = v0::Constant::create(weights_precision, decompression_shape, zero_point_values);
    auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

TEST_F(TransformationTestsF, FuseU4WeightsAndZeroPointNotU4Weights) {
    auto weights_precision = ov::element::u8;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(weights_precision, decompression_shape, {8});
    auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

TEST_F(TransformationTestsF, ConvertU4WeightsFloatZeroPointToScalarAdditionalZPConsumer) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(decompression_precision, decompression_shape, {8});
    auto zero_point_consumer = std::make_shared<v3::ShapeOf>(zero_point);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply, zero_point_consumer}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

TEST_F(TransformationTestsF, ConvertU4WeightsU4ZeroPointToScalarAdditionalZPConsumer) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(weights_precision, decompression_shape, {8});
    auto zero_point_consumer = std::make_shared<v3::ShapeOf>(zero_point);
    auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply, zero_point_consumer}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

TEST_F(TransformationTestsF, ConvertU4WeightsU4ZeroPointToScalarAdditionalZPConvertConsumer) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(weights_precision, decompression_shape, {8});
    auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
    auto zero_point_convert_consumer = std::make_shared<v3::ShapeOf>(zero_point_convert);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply, zero_point_convert_consumer}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

TEST_F(TransformationTestsF, ConvertU4WeightsU4ZeroPointToScalarZPWithBiggerRank) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{1, 32, 1, 64};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(weights_precision, decompression_shape, {8});
    auto zero_point_convert = std::make_shared<v0::Convert>(zero_point, decompression_precision);
    auto zero_point_convert_consumer = std::make_shared<v3::ShapeOf>(zero_point_convert);
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point_convert);
    auto scale = v0::Constant::create(decompression_precision, decompression_shape, {3.f});
    auto multiply = std::make_shared<v1::Multiply>(subtract, scale);
    model = std::make_shared<Model>(OutputVector{multiply, zero_point_convert_consumer}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

// The u4 constant is shared with a consumer outside of the matched Subtract. After the weights/zero-point swap
// (the zero point is the bigger tensor) the pass must not collapse the shared u4 constant to a scalar, otherwise
// the other consumer would silently change its shape from [K, C] to [].
TEST_F(TransformationTestsF, ConvertU4WeightsToScalarSharedU4ConstantConsumer) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{64, 256};
    ov::Shape zero_point_shape{2, 64, 256};
    auto weights = v0::Constant::create(weights_precision, weights_shape, {5});
    auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
    auto zero_point = v0::Constant::create(decompression_precision, zero_point_shape, {1.f});
    auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
    auto other_consumer = std::make_shared<v0::Convert>(weights, ov::element::f16);
    model = std::make_shared<Model>(OutputVector{subtract, other_consumer}, ParameterVector{});
    manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
}

// Same, but the shared constant is not swapped: the u4 constant is the (bigger) weights and only the zero point is
// collapsed, which keeps working for a shared weights constant.
TEST_F(TransformationTestsF, ConvertU4WeightsToScalarSharedWeightsStillConverted) {
    auto weights_precision = ov::element::u4;
    auto decompression_precision = ov::element::f32;
    ov::Shape weights_shape{32, 128, 64};
    ov::Shape decompression_shape{32, 1, 64};
    {
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, decompression_shape, {8.f});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto other_consumer = std::make_shared<v0::Convert>(weights, ov::element::f16);
        model = std::make_shared<Model>(OutputVector{subtract, other_consumer}, ParameterVector{});
        manager.register_pass<ov::pass::ConvertU4WeightsZeroPointToScalar>();
    }
    {
        auto weights = v0::Constant::create(weights_precision, weights_shape, {4});
        auto convert = std::make_shared<v0::Convert>(weights, decompression_precision);
        auto zero_point = v0::Constant::create(decompression_precision, ov::Shape{}, {8.f});
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        auto other_consumer = std::make_shared<v0::Convert>(weights, ov::element::f16);
        model_ref = std::make_shared<Model>(OutputVector{subtract, other_consumer}, ParameterVector{});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstddef>

#include "openvino/core/coordinate.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/reference/interpolate.hpp"

using namespace ov;
using ov::reference::InterpolateEvalHelper;

namespace {
// Above 2^24 not every integer is representable in float32. These tests call the coordinate helper directly,
// so no tensor of this size is allocated.
constexpr size_t large_dim = (size_t{1} << 25) + 7;

op::v4::Interpolate::InterpolateAttrs nearest_attrs() {
    op::v4::Interpolate::InterpolateAttrs attrs;
    attrs.mode = op::v4::Interpolate::InterpolateMode::NEAREST;
    attrs.shape_calculation_mode = op::v4::Interpolate::ShapeCalcMode::SIZES;
    attrs.coordinate_transformation_mode = op::v4::Interpolate::CoordinateTransformMode::HALF_PIXEL;
    attrs.nearest_mode = op::v4::Interpolate::NearestMode::ROUND_PREFER_FLOOR;
    return attrs;
}
}  // namespace

TEST(InterpolateNearestCoords, LargeUnresizedAxisKeepsCoordinate) {
    const Shape input_shape{large_dim, 1, 1, 1};
    const Shape output_shape{large_dim, 1, 1, 9};
    InterpolateEvalHelper helper{nearest_attrs(), input_shape, {2, 3}, output_shape, {1.0F, 9.0F}};

    for (const size_t row : {size_t{1} << 25, (size_t{1} << 25) + 1, large_dim - 2, large_dim - 1}) {
        const auto input_coord = helper.get_input_coords_for_nearest_mode(Coordinate{row, 0, 0, 8});
        EXPECT_EQ(input_coord, (Coordinate{row, 0, 0, 0})) << "output row " << row;
    }
}

TEST(InterpolateNearestCoords, LargeResizedAxisStaysInBounds) {
    const Shape input_shape{large_dim, 1};
    const Shape output_shape{2 * large_dim, 1};
    InterpolateEvalHelper helper{nearest_attrs(), input_shape, {0}, output_shape, {2.0F}};

    const auto input_coord = helper.get_input_coords_for_nearest_mode(Coordinate{2 * large_dim - 1, 0});
    EXPECT_EQ(input_coord, (Coordinate{large_dim - 1, 0}));
}

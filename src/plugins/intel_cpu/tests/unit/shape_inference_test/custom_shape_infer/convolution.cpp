// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/convolution.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "custom_shape_infer.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/parameter.hpp"

namespace ov {
namespace intel_cpu {
namespace unit_test {
namespace cpu_shape_infer {

using namespace ov;
using namespace ov::intel_cpu;

TEST(CpuShapeInfer, Conv2D_DefaultCtor) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                        filters,
                                                        Strides{1, 1},
                                                        CoordinateDiff{2, 2},
                                                        CoordinateDiff{2, 1},
                                                        Strides{1, 1},
                                                        op::PadType::VALID);
    std::vector<StaticShape> static_input_shapes = {StaticShape{1, 3, 10, 12}, {2, 3, 5, 5}};
    std::vector<StaticShape> static_output_shapes = {StaticShape{1, 2, 6, 8}};
    unit_test::cpu_test_shape_infer(op.get(), static_input_shapes, static_output_shapes);
}

TEST(CpuShapeInfer, Conv2D_ThreeInputShapes) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                        filters,
                                                        Strides{1, 1},
                                                        CoordinateDiff{2, 2},
                                                        CoordinateDiff{2, 1},
                                                        Strides{1, 1},
                                                        op::PadType::VALID);
    std::vector<StaticShape> static_input_shapes = {StaticShape{1, 3, 10, 12}, {2, 3, 5, 5}, {2}};
    std::vector<StaticShape> static_output_shapes = {StaticShape{1, 2, 6, 8}};
    unit_test::cpu_test_shape_infer(op.get(), static_input_shapes, static_output_shapes);
}

TEST(CpuShapeInfer, Conv2D_AutoPadsSameLower) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                        filters,
                                                        Strides{1, 1},
                                                        CoordinateDiff{0, 0},
                                                        CoordinateDiff{0, 0},
                                                        Strides{1, 1},
                                                        op::PadType::SAME_LOWER);
    std::vector<StaticShape> static_input_shapes = {StaticShape{3, 6, 5, 5}, {7, 6, 3, 3}};
    std::vector<StaticShape> static_output_shapes = {StaticShape{3, 7, 5, 5}};
    unit_test::cpu_test_shape_infer(op.get(), static_input_shapes, static_output_shapes);
}

TEST(CpuShapeInfer, Conv3D_AutoPadsSameUpper) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1, -1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                        filters,
                                                        Strides{1, 1, 1},
                                                        CoordinateDiff{0, 0, 0},
                                                        CoordinateDiff{0, 0, 0},
                                                        Strides{1, 1, 1},
                                                        op::PadType::SAME_UPPER);
    std::vector<StaticShape> static_input_shapes = {StaticShape{3, 6, 5, 5, 5}, {7, 6, 3, 3, 3}};
    std::vector<StaticShape> static_output_shapes = {StaticShape{3, 7, 5, 5, 5}};
    unit_test::cpu_test_shape_infer(op.get(), static_input_shapes, static_output_shapes);
}

TEST(CpuShapeInfer, Conv3D_DataAndFiltersNumChannelsMismatch) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, -1, -1, -1, -1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                        filters,
                                                        Strides{1, 1, 1},
                                                        CoordinateDiff{0, 0, 0},
                                                        CoordinateDiff{0, 0, 0},
                                                        Strides{1, 1, 1},
                                                        op::PadType::SAME_UPPER);
    std::vector<StaticShape> static_input_shapes = {StaticShape{3, 5, 5, 5, 5}, {7, 6, 3, 3, 3}};
    std::vector<StaticShape> static_output_shapes = {};

    OV_EXPECT_THROW(unit_test::cpu_test_shape_infer(op.get(), static_input_shapes, static_output_shapes),
                    ov::Exception,
                    testing::HasSubstr("Input and filter channels must match"));
}

TEST(CpuShapeInfer, Conv3D_KernelLargerThanInput) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, -1, 4, 4});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, 3, 1, 1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                       filters,
                                                       Strides{1, 1, 1},
                                                       CoordinateDiff{0, 0, 0},
                                                       CoordinateDiff{0, 0, 0},
                                                       Strides{1, 1, 1},
                                                       op::PadType::VALID);
    std::vector<StaticShape> input_shapes = {{1, 1, 2, 4, 4}, {1, 1, 3, 1, 1}};
    std::vector<StaticShape> output_shapes;

    OV_EXPECT_THROW(unit_test::cpu_test_shape_infer(op.get(), input_shapes, output_shapes),
                    ov::Exception,
                    testing::HasSubstr("Kernel after dilation has size (dim: 3) larger than the data shape after "
                                       "padding (dim: 2) at axis 0"));
}

TEST(CpuShapeInfer, Conv3D_DilatedKernelLargerThanPaddedInput) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, 1, -1, 4, 4});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, 2, 1, 1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                       filters,
                                                       Strides{1, 1, 1},
                                                       CoordinateDiff{1, 0, 0},
                                                       CoordinateDiff{0, 0, 0},
                                                       Strides{2, 1, 1},
                                                       op::PadType::EXPLICIT);
    std::vector<StaticShape> input_shapes = {{1, 1, 1, 4, 4}, {1, 1, 2, 1, 1}};
    std::vector<StaticShape> output_shapes;

    OV_EXPECT_THROW(unit_test::cpu_test_shape_infer(op.get(), input_shapes, output_shapes),
                    ov::Exception,
                    testing::HasSubstr("Kernel after dilation"));
}

TEST(CpuShapeInfer, Conv3D_DilatedKernelFitsOnlyWithPadding) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{-1, 1, -1, 4, 4});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, 2, 1, 1});
    auto op = std::make_shared<ov::op::v1::Convolution>(data,
                                                       filters,
                                                       Strides{1, 1, 1},
                                                       CoordinateDiff{1, 0, 0},
                                                       CoordinateDiff{0, 0, 0},
                                                       Strides{2, 1, 1},
                                                       op::PadType::EXPLICIT);
    std::vector<StaticShape> input_shapes = {{0, 1, 2, 4, 4}, {1, 1, 2, 1, 1}};
    std::vector<StaticShape> output_shapes = {{0, 1, 1, 4, 4}};
    unit_test::cpu_test_shape_infer(op.get(), input_shapes, output_shapes);
}

TEST(CpuShapeInfer, GroupConv2D_KernelLargerThanPaddedInput) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 4, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{2, 3, 2, 3, 3});
    auto op = std::make_shared<ov::op::v1::GroupConvolution>(data,
                                                            filters,
                                                            Strides{1, 1},
                                                            CoordinateDiff{1, 1},
                                                            CoordinateDiff{0, 0},
                                                            Strides{1, 1},
                                                            op::PadType::EXPLICIT);
    std::vector<StaticShape> input_shapes = {{1, 4, 1, 2}, {2, 3, 2, 3, 3}};
    std::vector<StaticShape> output_shapes;

    OV_EXPECT_THROW(unit_test::cpu_test_shape_infer(op.get(), input_shapes, output_shapes),
                    ov::Exception,
                    testing::HasSubstr("Kernel after dilation has size (dim: 3) larger than the data shape after "
                                       "padding (dim: 2) at axis 0"));
}

TEST(CpuShapeInfer, GroupConv2D_KernelFitsOnlyWithPadding) {
    auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 4, -1, -1});
    auto filters = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{2, 3, 2, 3, 3});
    auto op = std::make_shared<ov::op::v1::GroupConvolution>(data,
                                                            filters,
                                                            Strides{1, 1},
                                                            CoordinateDiff{1, 1},
                                                            CoordinateDiff{0, 0},
                                                            Strides{1, 1},
                                                            op::PadType::EXPLICIT);
    std::vector<StaticShape> input_shapes = {{1, 4, 2, 2}, {2, 3, 2, 3, 3}};
    std::vector<StaticShape> output_shapes = {{1, 6, 1, 1}};
    unit_test::cpu_test_shape_infer(op.get(), input_shapes, output_shapes);
}

}  // namespace cpu_shape_infer
}  // namespace unit_test
}  // namespace intel_cpu
}  // namespace ov

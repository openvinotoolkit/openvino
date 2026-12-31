// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/compress_float_constants.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"
#include "transformations/fp16_compression/mark_decompression_convert_constant_folding.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"
using namespace ov;
using namespace testing;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
TEST_F(TransformationTestsF, CompressConstants_f32) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f32,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        auto const_scales = ov::opset8::Constant::create(ov::element::f32, ov::Shape{1}, {1.4});

        auto shape = std::make_shared<ov::opset8::ShapeOf>(conv);
        auto convert1 = std::make_shared<ov::opset8::Convert>(shape, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(convert1, const_scales);
        auto convert2 = std::make_shared<ov::opset8::Convert>(mul, ov::element::i32);

        auto default_scales_node = ov::opset8::Constant::create(ov::element::f32, ov::Shape{4}, {1., 1., 1.4, 1.4});
        auto axes_node = ov::opset8::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3});

        auto interpolate4_attr =
            ov::opset8::Interpolate::InterpolateAttrs(ov::opset8::Interpolate::InterpolateMode::NEAREST,
                                                      ov::opset8::Interpolate::ShapeCalcMode::SIZES,
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      ov::opset8::Interpolate::CoordinateTransformMode::ASYMMETRIC,
                                                      ov::opset8::Interpolate::NearestMode::SIMPLE,
                                                      false,
                                                      -0.75);

        auto resize = std::make_shared<ov::opset8::Interpolate>(conv,
                                                                convert2,
                                                                default_scales_node,
                                                                axes_node,
                                                                interpolate4_attr);

        model = std::make_shared<ov::Model>(ov::OutputVector{resize}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        auto const_scales = ov::opset8::Constant::create(ov::element::f32, ov::Shape{1}, {1.4});

        auto shape = std::make_shared<ov::opset8::ShapeOf>(conv);
        auto convert1 = std::make_shared<ov::opset8::Convert>(shape, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(convert1, const_scales);
        auto convert2 = std::make_shared<ov::opset8::Convert>(mul, ov::element::i32);

        auto default_scales_node = ov::opset8::Constant::create(ov::element::f32, ov::Shape{4}, {1., 1., 1.4, 1.4});
        auto axes_node = ov::opset8::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3});

        auto interpolate4_attr =
            ov::opset8::Interpolate::InterpolateAttrs(ov::opset8::Interpolate::InterpolateMode::NEAREST,
                                                      ov::opset8::Interpolate::ShapeCalcMode::SIZES,
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      ov::opset8::Interpolate::CoordinateTransformMode::ASYMMETRIC,
                                                      ov::opset8::Interpolate::NearestMode::SIMPLE,
                                                      false,
                                                      -0.75);

        auto resize = std::make_shared<ov::opset8::Interpolate>(conv,
                                                                convert2,
                                                                default_scales_node,
                                                                axes_node,
                                                                interpolate4_attr);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{resize}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_f32_If) {
    {
        // create then body
        auto input_then = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f32,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto conv = std::make_shared<ov::opset8::Convolution>(input_then,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        auto const_scales = ov::opset8::Constant::create(ov::element::f32, ov::Shape{1}, {1.4});

        auto shape = std::make_shared<ov::opset8::ShapeOf>(conv);
        auto convert1 = std::make_shared<ov::opset8::Convert>(shape, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(convert1, const_scales);
        auto convert2 = std::make_shared<ov::opset8::Convert>(mul, ov::element::i32);

        auto default_scales_node = ov::opset8::Constant::create(ov::element::f32, ov::Shape{4}, {1., 1., 1.4, 1.4});
        auto axes_node = ov::opset8::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3});

        auto interpolate4_attr =
            ov::opset8::Interpolate::InterpolateAttrs(ov::opset8::Interpolate::InterpolateMode::NEAREST,
                                                      ov::opset8::Interpolate::ShapeCalcMode::SIZES,
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      ov::opset8::Interpolate::CoordinateTransformMode::ASYMMETRIC,
                                                      ov::opset8::Interpolate::NearestMode::SIMPLE,
                                                      false,
                                                      -0.75);

        auto resize = std::make_shared<ov::opset8::Interpolate>(conv,
                                                                convert2,
                                                                default_scales_node,
                                                                axes_node,
                                                                interpolate4_attr);
        auto then_op_result = std::make_shared<v0::Result>(resize);
        auto body_then_function =
            std::make_shared<ov::Model>(ov::OutputVector{then_op_result}, ov::ParameterVector{input_then});

        // create else body
        auto input_else = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto else_op_result = std::make_shared<v0::Result>(input_else);
        auto body_else_function =
            std::make_shared<ov::Model>(ov::OutputVector{else_op_result}, ov::ParameterVector{input_else});

        // create main graph
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto cond = std::make_shared<v0::Constant>(element::boolean, Shape{1}, true);
        auto if_op = std::make_shared<ov::opset8::If>(cond);
        if_op->set_then_body(body_then_function);
        if_op->set_else_body(body_else_function);
        if_op->set_input(input, input_then, input_else);
        if_op->set_output(then_op_result, else_op_result);
        auto if_result = std::make_shared<v0::Result>(if_op);

        model = std::make_shared<ov::Model>(OutputVector{if_result}, ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        // create then body
        auto input_then = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input_then,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        auto const_scales = ov::opset8::Constant::create(ov::element::f32, ov::Shape{1}, {1.4});

        auto shape = std::make_shared<ov::opset8::ShapeOf>(conv);
        auto convert1 = std::make_shared<ov::opset8::Convert>(shape, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(convert1, const_scales);
        auto convert2 = std::make_shared<ov::opset8::Convert>(mul, ov::element::i32);

        auto default_scales_node = ov::opset8::Constant::create(ov::element::f32, ov::Shape{4}, {1., 1., 1.4, 1.4});
        auto axes_node = ov::opset8::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3});

        auto interpolate4_attr =
            ov::opset8::Interpolate::InterpolateAttrs(ov::opset8::Interpolate::InterpolateMode::NEAREST,
                                                      ov::opset8::Interpolate::ShapeCalcMode::SIZES,
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      std::vector<size_t>{0, 0, 0, 0},
                                                      ov::opset8::Interpolate::CoordinateTransformMode::ASYMMETRIC,
                                                      ov::opset8::Interpolate::NearestMode::SIMPLE,
                                                      false,
                                                      -0.75);

        auto resize = std::make_shared<ov::opset8::Interpolate>(conv,
                                                                convert2,
                                                                default_scales_node,
                                                                axes_node,
                                                                interpolate4_attr);
        auto then_op_result = std::make_shared<v0::Result>(resize);
        auto body_then_function =
            std::make_shared<ov::Model>(ov::OutputVector{then_op_result}, ov::ParameterVector{input_then});

        // create else body
        auto input_else = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto else_op_result = std::make_shared<v0::Result>(input_else);
        auto body_else_function =
            std::make_shared<ov::Model>(ov::OutputVector{else_op_result}, ov::ParameterVector{input_else});

        // create main graph
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto cond = std::make_shared<v0::Constant>(element::boolean, Shape{1}, true);
        auto if_op = std::make_shared<ov::opset8::If>(cond);
        if_op->set_then_body(body_then_function);
        if_op->set_else_body(body_else_function);
        if_op->set_input(input, input_then, input_else);
        if_op->set_output(then_op_result, else_op_result);
        auto if_result = std::make_shared<v0::Result>(if_op);

        model_ref = std::make_shared<ov::Model>(OutputVector{if_result}, ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_f64) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f64, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f64,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f64, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f64);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_keep_in_f32_small_eps_out_of_range) {
    float fp16_eps = 0.00000001f;  // smaller than fp16 minimal value: float16::from_bits(0x0001)
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});

        auto const_weights = ov::opset8::Constant::create(ov::element::f32,
                                                          ov::Shape{1, 3, 4, 1},
                                                          {0.0f,
                                                           1.0f,
                                                           2.0f,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        // fp16_eps is lesser that fp16 minimal value,
        // they must be stored in fp32 because of a big proportion of such out of range values
        auto const_weights = ov::opset8::Constant::create(ov::element::f32,
                                                          ov::Shape{1, 3, 4, 1},
                                                          {0.0f,
                                                           1.0f,
                                                           2.0f,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps,
                                                           fp16_eps});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_keep_in_f32_max_out_of_range_val) {
    // if fp16 out of range values fraction is greater than threshold (75%) then keep them in fp32
    // no decompression converts should be inserted
    float fp16_oor = static_cast<float>(std::numeric_limits<ov::float16>::max()) + 100.0f;
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});

        auto const_weights = ov::opset8::Constant::create(ov::element::f32,
                                                          ov::Shape{1, 3, 4, 1},
                                                          {0.0f,
                                                           1.0f,
                                                           2.0f,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(ov::element::f32,
                                                          ov::Shape{1, 3, 4, 1},
                                                          {0.0f,
                                                           1.0f,
                                                           2.0f,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor,
                                                           fp16_oor});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_compress_to_f16_max_out_of_range_val) {
    // fp16 out of range should be clipped to fp16_max_val if fraction of out of range values is less than threshold
    float fp16_oor = static_cast<float>(std::numeric_limits<ov::float16>::max()) + 100.0f;
    float fp16_max = static_cast<float>(std::numeric_limits<ov::float16>::max());
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});

        // only half of values are out of range, therefore they will be compressed to fp16
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f32,
            ov::Shape{1, 3, 4, 1},
            {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, fp16_oor, fp16_oor, fp16_oor, fp16_oor, fp16_oor, fp16_oor});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 4, 1},
            {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, fp16_max, fp16_max, fp16_max, fp16_max, fp16_max, fp16_max});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_not_keep_in_f32_when_zeros) {
    // zero values are less than fp16_eps, but they are exactly expressed in fp16
    // not need to keep them in fp32
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});

        auto const_weights =
            ov::opset8::Constant::create(ov::element::f32,
                                         ov::Shape{1, 3, 4, 1},
                                         {0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights =
            ov::opset8::Constant::create(ov::element::f16,
                                         ov::Shape{1, 3, 4, 1},
                                         {0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, CompressConstants_compress_to_f16_denormal_vals) {
    float fp16_denormal = 0.00001f;
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});

        // only one third of values are out of fp16 normal range, therefore they will be compressed to fp16
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f32,
            ov::Shape{1, 3, 3, 1},
            {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, fp16_denormal, fp16_denormal, fp16_denormal});
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              const_weights,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 3, 1},
            {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, fp16_denormal, fp16_denormal, fp16_denormal});
        auto convert_ins1 = std::make_shared<ov::opset8::Convert>(const_weights, ov::element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_ins1,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, KeepFWPrecisionForFP16Constants_test_1) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights =
            v0::Constant::create(ov::element::f16, ov::Shape{1, 3, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5,
                                                                           6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto convert_node = std::make_shared<v0::Convert>(const_weights, element::f32);

        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_node,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkCompressedFloatConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::f16,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});

        auto convert_node = std::make_shared<v0::Convert>(const_weights, element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_node,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, KeepFWPrecisionForBF16Constants_test_1) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights =
            v0::Constant::create(ov::element::bf16, ov::Shape{1, 3, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5,
                                                                            6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto convert_node = std::make_shared<v0::Convert>(const_weights, element::f32);

        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_node,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkCompressedFloatConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 12, 12});
        auto const_weights = ov::opset8::Constant::create(
            ov::element::bf16,
            ov::Shape{1, 3, 3, 3},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9});

        auto convert_node = std::make_shared<v0::Convert>(const_weights, element::f32);
        auto conv = std::make_shared<ov::opset8::Convolution>(input,
                                                              convert_node,
                                                              ov::Strides{1, 1},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::CoordinateDiff{0, 0},
                                                              ov::Strides{1, 1});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{conv}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

struct RelativeThresholdTestParams {
    // Input shape for Multiply.
    ov::Shape input_shape;
    // Constant shape controls whether scalar or tensor relative threshold is used.
    ov::Shape constant_shape;
    // Repeated value used to build constant tensor.
    float value;
    // Expected transform result: FP16+Convert when true, keep FP32 when false.
    bool expect_compressed;
    // Stable, readable gtest suffix.
    std::string test_name;
};

class CompressConstantsRelativeThresholdTest : public TransformationTestsF,
                                               public testing::WithParamInterface<RelativeThresholdTestParams> {
public:
    static std::string get_test_name(const testing::TestParamInfo<RelativeThresholdTestParams>& obj) {
        return obj.param.test_name;
    }
};

TEST_P(CompressConstantsRelativeThresholdTest, HandlesRelativeThresholdByConstantShape) {
    const auto& param = GetParam();
    const auto values = std::vector<float>(shape_size(param.constant_shape), param.value);

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, param.input_shape);
        auto scale = v0::Constant::create(ov::element::f32, param.constant_shape, values);
        auto mul = std::make_shared<ov::opset8::Multiply>(input, scale);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, param.input_shape);
        auto element_type = param.expect_compressed ? ov::element::f16 : ov::element::f32;
        auto scale = v0::Constant::create(element_type, param.constant_shape, values);
        std::shared_ptr<ov::Node> scale_node = scale;
        if (param.expect_compressed) {
            scale_node = std::make_shared<v0::Convert>(scale, ov::element::f32);
        }
        auto mul = std::make_shared<ov::opset8::Multiply>(input, scale_node);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

INSTANTIATE_TEST_SUITE_P(
    CompressConstantsRelativeThreshold,
    CompressConstantsRelativeThresholdTest,
    testing::Values(
        // Scalar constant with high FP16 relative rounding error (e.g., log(16) = 2.7725887,
        // rel_error = 0.031%) should NOT be compressed to FP16.
        RelativeThresholdTestParams{ov::Shape{1, 3, 4}, ov::Shape{1}, 2.7725887f, false, "ScalarRejectsTightThreshold"},
        // Negative counterpart for scalar rejection.
        RelativeThresholdTestParams{ov::Shape{1, 3, 4},
                                    ov::Shape{1},
                                    -2.7725887f,
                                    false,
                                    "ScalarNegativeRejectsTightThreshold"},
        // Non-scalar uses looser tensor relative threshold and should be compressed for this value.
        RelativeThresholdTestParams{ov::Shape{1, 4}, ov::Shape{4}, 2.7725887f, true, "TensorAcceptsLooserThreshold"},
        // Negative counterpart for tensor acceptance.
        RelativeThresholdTestParams{ov::Shape{1, 4},
                                    ov::Shape{4},
                                    -2.7725887f,
                                    true,
                                    "TensorNegativeAcceptsLooserThreshold"},
        // Non-scalar with high per-element relative error should stay FP32.
        // The keep-threshold comparison is inclusive (>= f16_compression_keep_threshold).
        RelativeThresholdTestParams{ov::Shape{1, 4},
                                    ov::Shape{4},
                                    1.0e-5f,
                                    false,
                                    "TensorRejectsWhenAboveTensorThreshold"},
        // Negative counterpart for tensor rejection.
        RelativeThresholdTestParams{ov::Shape{1, 4},
                                    ov::Shape{4},
                                    -1.0e-5f,
                                    false,
                                    "TensorNegativeRejectsWhenAboveTensorThreshold"}),
    CompressConstantsRelativeThresholdTest::get_test_name);

// Scalar constant exactly representable in FP16 (e.g., 8.0) should be compressed normally.
TEST_F(TransformationTestsF, CompressConstants_compress_scalar_exact_f16) {
    // Model: Parameter -> Multiply(input, Const(8.0)) -> Result
    // Scalar 8.0 is exactly representable in FP16 (rel_error = 0) -> compressed.
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
        auto scale = v0::Constant::create(ov::element::f32, ov::Shape{1}, {8.0f});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, scale);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
        // Constant compressed to FP16 + Convert (zero rounding error)
        auto scale = v0::Constant::create(ov::element::f16, ov::Shape{1}, {8.0f});
        auto convert = std::make_shared<v0::Convert>(scale, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(input, convert);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

// Non-scalar constant with high absolute FP16 error (e.g. RoPE frequency table)
// should NOT be compressed — value 5002.0 has FP16 abs error = 2.0 (ULP=4 in [4096,8192) range).
TEST_F(TransformationTestsF, CompressConstants_skip_non_scalar_with_high_abs_error) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto freqs = v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f, 100.0f, 500.0f, 5002.0f});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, freqs);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 4});
        // Stays FP32: 5002.0 rounds to 5000.0 in FP16, abs error = 2.0 > threshold 1.0
        auto freqs = v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.0f, 100.0f, 500.0f, 5002.0f});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, freqs);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

// f64 constant with high absolute FP16 error should NOT be compressed (same logic as f32 path).
TEST_F(TransformationTestsF, CompressConstants_skip_f64_non_scalar_with_high_abs_error) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f64, ov::Shape{1, 4});
        auto freqs = v0::Constant::create(ov::element::f64, ov::Shape{4}, {1.0, 100.0, 500.0, 5002.0});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, freqs);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f64, ov::Shape{1, 4});
        // Stays FP64: 5002.0 rounds to 5000.0 in FP16, abs error = 2.0 > threshold 1.0
        auto freqs = v0::Constant::create(ov::element::f64, ov::Shape{4}, {1.0, 100.0, 500.0, 5002.0});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, freqs);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

// Non-scalar constant with low absolute FP16 error (normal weights) should be compressed.
TEST_F(TransformationTestsF, CompressConstants_compress_non_scalar_with_low_abs_error) {
    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto weights = v0::Constant::create(ov::element::f32, ov::Shape{4}, {0.5f, 1.23f, -3.14f, 7.77f});
        auto mul = std::make_shared<ov::opset8::Multiply>(input, weights);
        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto weights = v0::Constant::create(ov::element::f16, ov::Shape{4}, {0.5f, 1.23f, -3.14f, 7.77f});
        auto convert = std::make_shared<v0::Convert>(weights, ov::element::f32);
        auto mul = std::make_shared<ov::opset8::Multiply>(input, convert);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

namespace {
struct TestParams {
    TestParams() = default;
    bool has_subtract = {};
    ov::element::Type element_type = {};
};

auto build_model_DetectFakeQuantize = [](const TestParams&) -> std::shared_ptr<ov::Model> {
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3});
    auto input_low = v0::Constant::create(element::u8, Shape{}, {1});
    auto input_high = v0::Constant::create(element::u8, Shape{}, {2});
    auto output_low = v0::Constant::create(element::u8, Shape{}, {1});
    auto output_high = v0::Constant::create(element::u8, Shape{}, {2});
    auto fq = std::make_shared<v0::FakeQuantize>(input, input_low, input_high, output_low, output_high, 1);
    return std::make_shared<ov::Model>(ov::OutputVector{fq}, ov::ParameterVector{input});
};

auto build_model_DetectFakeConvert = [](const TestParams&) -> std::shared_ptr<ov::Model> {
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 3});
    auto scale = v0::Constant::create(element::f32, Shape{}, {1});
    auto convert = std::make_shared<ov::op::v13::FakeConvert>(input, scale);
    return std::make_shared<ov::Model>(ov::OutputVector{convert}, ov::ParameterVector{input});
};

auto build_model_DetectCompressedWeights = [](const TestParams& params) -> std::shared_ptr<ov::Model> {
    auto input = std::make_shared<op::v0::Parameter>(element::u8, Shape{2, 1});

    auto weights = v0::Constant::create(params.element_type, ov::Shape{1, 2}, {2});
    auto convert = std::make_shared<v0::Convert>(weights, element::u8);

    std::shared_ptr<Node> tail_node = convert;
    if (params.has_subtract) {
        auto zero_point_const = v0::Constant::create(element::u8, ov::Shape{1, 2}, {2});
        auto zero_point = std::make_shared<v0::Convert>(weights, element::u8);
        auto subtract = std::make_shared<v1::Subtract>(convert, zero_point);
        tail_node = subtract;
    }
    auto multiply_const = v0::Constant::create(element::u8, ov::Shape{1, 2}, {2});
    auto multiply = std::make_shared<v1::Multiply>(tail_node, multiply_const);

    auto out_multiply = std::make_shared<v1::Multiply>(input, multiply);
    return std::make_shared<ov::Model>(ov::OutputVector{out_multiply}, ov::ParameterVector{input});
};

using ModelFactoryFunc = std::function<std::shared_ptr<Model>(const TestParams&)>;

struct ModelFactory {
    ModelFactory(ModelFactoryFunc func, std::string func_name) : create(std::move(func)), name(std::move(func_name)) {}
    ModelFactoryFunc create;
    std::string name;
};

using CheckModelOptimizedParam = std::tuple<ModelFactory,        // model factory
                                            bool,                // has_subtract
                                            ov::element::Type>;  // element_type

const std::vector<ov::element::Type> element_types = {ov::element::i4,
                                                      ov::element::u4,
                                                      ov::element::i8,
                                                      ov::element::u8,
                                                      ov::element::nf4,
                                                      ov::element::f8e4m3,
                                                      ov::element::f8e5m2};
}  // namespace

class CheckModelOptimizedTestSuite : public testing::TestWithParam<CheckModelOptimizedParam> {
public:
    static std::string get_test_name(const ::testing::TestParamInfo<CheckModelOptimizedParam>& obj) {
        auto model_factory = std::get<0>(obj.param);
        TestParams params;
        params.has_subtract = std::get<1>(obj.param);
        params.element_type = std::get<2>(obj.param);

        std::ostringstream test_name;
        test_name << "model_factory=" << model_factory.name << "/";
        test_name << "has_subtract=" << params.has_subtract << "/";
        test_name << "element_type=" << params.element_type;

        return test_name.str();
    }
};

TEST_P(CheckModelOptimizedTestSuite, CheckModelOptimized) {
    const auto& param = GetParam();
    auto model_factory = std::get<0>(param);
    TestParams params;
    params.has_subtract = std::get<1>(param);
    params.element_type = std::get<2>(param);
    auto model = model_factory.create(params);

    ASSERT_TRUE(ov::pass::is_model_optimized(model));
}

#undef ADD_FACTORY
#define ADD_FACTORY(function) ModelFactory(function, #function)

INSTANTIATE_TEST_SUITE_P(CheckModelOptimizedFakeQuantizeConvert,
                         CheckModelOptimizedTestSuite,
                         testing::Combine(testing::Values(ADD_FACTORY(build_model_DetectFakeQuantize),
                                                          ADD_FACTORY(build_model_DetectFakeConvert)),
                                          testing::Values(false),
                                          testing::Values(ov::element::Type())),
                         CheckModelOptimizedTestSuite::get_test_name);

INSTANTIATE_TEST_SUITE_P(CheckModelOptimizedDetectCompressedWeights,
                         CheckModelOptimizedTestSuite,
                         testing::Combine(testing::Values(ADD_FACTORY(build_model_DetectCompressedWeights)),
                                          testing::Values(true, false),
                                          testing::ValuesIn(element_types)),
                         CheckModelOptimizedTestSuite::get_test_name);

namespace {
std::vector<float> make_rope_inv_freq(size_t half_dim, float theta = 10000.0f) {
    std::vector<float> inv_freq(half_dim);
    for (size_t i = 0; i < half_dim; ++i) {
        inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(2 * half_dim));
    }
    return inv_freq;
}

std::shared_ptr<v0::Constant> find_constant_by_name(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& op : model->get_ordered_ops()) {
        if (auto constant = ov::as_type_ptr<v0::Constant>(op)) {
            if (constant->get_friendly_name() == name || constant->get_friendly_name() == name + "_compressed") {
                return constant;
            }
        }
    }
    return nullptr;
}
}  // namespace

TEST_F(TransformationTestsF, CompressConstants_preserve_rope_inv_freq) {
    const auto inv_freq_vals = make_rope_inv_freq(32, 1000000.0f);
    const std::vector<float> weight_vals(32 * 32, 0.25f);

    {
        auto pos_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 32});

        auto pos_f32 = std::make_shared<v0::Convert>(pos_ids, ov::element::f32);
        auto unsq_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto pos_expanded = std::make_shared<v0::Unsqueeze>(pos_f32, unsq_axis);

        auto inv_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 32, 1}, inv_freq_vals);
        auto freqs = std::make_shared<v0::MatMul>(inv_freq, pos_expanded);
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
        auto freqs_t = std::make_shared<v1::Transpose>(freqs, perm);
        auto emb = std::make_shared<v0::Concat>(ov::OutputVector{freqs_t, freqs_t}, -1);
        auto sin_out = std::make_shared<v0::Sin>(emb);
        auto cos_out = std::make_shared<v0::Cos>(emb);

        auto weight = v0::Constant::create(ov::element::f32, ov::Shape{32, 32}, weight_vals);
        auto proj = std::make_shared<v0::MatMul>(hidden, weight);

        model =
            std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out, proj}, ov::ParameterVector{pos_ids, hidden});

        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::MarkTrigInputConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }

    {
        auto pos_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 32});

        auto pos_f32 = std::make_shared<v0::Convert>(pos_ids, ov::element::f32);
        auto unsq_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto pos_expanded = std::make_shared<v0::Unsqueeze>(pos_f32, unsq_axis);

        auto inv_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 32, 1}, inv_freq_vals);
        ov::disable_conversion(inv_freq, ov::element::f16);
        auto freqs = std::make_shared<v0::MatMul>(inv_freq, pos_expanded);
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
        auto freqs_t = std::make_shared<v1::Transpose>(freqs, perm);
        auto emb = std::make_shared<v0::Concat>(ov::OutputVector{freqs_t, freqs_t}, -1);
        auto sin_out = std::make_shared<v0::Sin>(emb);
        auto cos_out = std::make_shared<v0::Cos>(emb);

        auto weight_f16 = v0::Constant::create(ov::element::f16, ov::Shape{32, 32}, weight_vals);
        auto weight_convert = std::make_shared<v0::Convert>(weight_f16, ov::element::f32);
        auto proj = std::make_shared<v0::MatMul>(hidden, weight_convert);

        model_ref =
            std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out, proj}, ov::ParameterVector{pos_ids, hidden});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

class CompressModelToF16RoPETest : public testing::TestWithParam<bool> {};

TEST_P(CompressModelToF16RoPETest, PreservesRoPEInvFreqWhileCompressingWeights) {
    const bool postponed = GetParam();
    const auto inv_freq_vals = make_rope_inv_freq(64, 1000000.0f);
    const std::vector<float> weight_vals(64 * 64, 0.5f);

    auto pos_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 64});

    auto pos_f32 = std::make_shared<v0::Convert>(pos_ids, ov::element::f32);
    auto pos_3d = std::make_shared<v0::Unsqueeze>(pos_f32, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    auto inv_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 64, 1}, inv_freq_vals);
    inv_freq->set_friendly_name("rope_inv_freq");
    auto freqs = std::make_shared<v0::MatMul>(inv_freq, pos_3d);
    auto sin_out = std::make_shared<v0::Sin>(freqs);
    auto cos_out = std::make_shared<v0::Cos>(freqs);

    auto weight = v0::Constant::create(ov::element::f32, ov::Shape{64, 64}, weight_vals);
    weight->set_friendly_name("linear_weight");
    auto proj = std::make_shared<v0::MatMul>(hidden, weight);

    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out, proj}, ov::ParameterVector{pos_ids, hidden});

    ov::pass::compress_model_to_f16(model, postponed);

    auto after_inv_freq = find_constant_by_name(model, "rope_inv_freq");
    ASSERT_NE(after_inv_freq, nullptr);
    EXPECT_EQ(after_inv_freq->get_element_type(), ov::element::f32);
    EXPECT_TRUE(ov::is_conversion_disabled(after_inv_freq, ov::element::f16));
    EXPECT_FALSE(ov::is_fp16_compression_postponed(after_inv_freq->get_rt_info()));

    auto after_weight = find_constant_by_name(model, "linear_weight");
    ASSERT_NE(after_weight, nullptr);
    if (postponed) {
        EXPECT_EQ(after_weight->get_element_type(), ov::element::f32);
        EXPECT_TRUE(ov::is_fp16_compression_postponed(after_weight->get_rt_info()));
    } else {
        EXPECT_EQ(after_weight->get_element_type(), ov::element::f16);
    }
}

INSTANTIATE_TEST_SUITE_P(CompressModelToF16RoPE,
                         CompressModelToF16RoPETest,
                         testing::Values(false, true),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "Postponed" : "Immediate";
                         });

class MarkTrigInputConstantsTests : public TransformationTestsF {
public:
    MarkTrigInputConstantsTests() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::MarkPrecisionSensitiveConstants>();
        manager.register_pass<ov::pass::MarkTrigInputConstants>();
        manager.register_pass<ov::pass::CompressFloatConstants>();
    }
};

struct TrigConstantShapeParam {
    ov::element::Type element_type;
    ov::Shape shape;
    bool expect_preserved;
    std::string name;
};

class MarkTrigInputConstantsShapeBoundsTest : public MarkTrigInputConstantsTests,
                                              public testing::WithParamInterface<TrigConstantShapeParam> {
public:
    static std::string get_test_name(const testing::TestParamInfo<TrigConstantShapeParam>& info) {
        return info.param.name;
    }
};

TEST_P(MarkTrigInputConstantsShapeBoundsTest, RespectsShapeAndElementLimits) {
    const auto& param = GetParam();
    const size_t num_elems = ov::shape_size(param.shape);
    const auto make_const = [&](ov::element::Type type) {
        if (type == ov::element::f64) {
            return v0::Constant::create(ov::element::f64, param.shape, std::vector<double>(num_elems, 0.125));
        }
        return v0::Constant::create(type, param.shape, std::vector<float>(num_elems, 0.125f));
    };

    {
        auto input = std::make_shared<v0::Parameter>(param.element_type, param.shape);
        auto freq_const = make_const(param.element_type);
        auto mul = std::make_shared<v1::Multiply>(input, freq_const);
        auto sin_out = std::make_shared<v0::Sin>(mul);
        model = std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{input});
    }

    {
        auto input = std::make_shared<v0::Parameter>(param.element_type, param.shape);
        std::shared_ptr<ov::Node> freq_node;
        if (param.expect_preserved) {
            auto freq_const = make_const(param.element_type);
            ov::disable_conversion(freq_const, ov::element::f16);
            freq_node = freq_const;
        } else {
            auto freq_f16 = make_const(ov::element::f16);
            freq_node = std::make_shared<v0::Convert>(freq_f16, param.element_type);
        }
        auto mul = std::make_shared<v1::Multiply>(input, freq_node);
        auto sin_out = std::make_shared<v0::Sin>(mul);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{input});
    }
}

INSTANTIATE_TEST_SUITE_P(
    MarkTrigInputConstantsShapeBounds,
    MarkTrigInputConstantsShapeBoundsTest,
    testing::Values(TrigConstantShapeParam{ov::element::f32, ov::Shape{}, true, "ScalarF32"},
                    TrigConstantShapeParam{ov::element::f32, ov::Shape{1, 1, 64, 1}, true, "Unsqueezed1DF32"},
                    TrigConstantShapeParam{ov::element::f32, ov::Shape{4096}, true, "Boundary4096F32"},
                    TrigConstantShapeParam{ov::element::f32, ov::Shape{4097}, false, "ExceedsMaxElements4097F32"},
                    TrigConstantShapeParam{ov::element::f32, ov::Shape{64, 64}, false, "TwoDimMatrix4096F32"},
                    TrigConstantShapeParam{ov::element::f64, ov::Shape{64}, true, "OneDF64"}),
    MarkTrigInputConstantsShapeBoundsTest::get_test_name);

struct MatMulTrigParam {
    ov::Shape const_shape;
    ov::PartialShape param_shape;
    bool transpose_a;
    bool transpose_b;
    bool const_on_lhs;
    bool expect_preserved;
    std::string name;
};

class MarkTrigInputConstantsMatMulTest : public MarkTrigInputConstantsTests,
                                         public testing::WithParamInterface<MatMulTrigParam> {
public:
    static std::string get_test_name(const testing::TestParamInfo<MatMulTrigParam>& info) {
        return info.param.name;
    }
};

TEST_P(MarkTrigInputConstantsMatMulTest, DistinguishesOuterProductFromDenseMatMul) {
    const auto& param = GetParam();
    const auto values = std::vector<float>(ov::shape_size(param.const_shape), 0.25f);
    const auto build_model = [&](bool is_ref) {
        auto dyn_param = std::make_shared<v0::Parameter>(ov::element::f32, param.param_shape);
        std::shared_ptr<ov::Node> const_node;
        if (!is_ref || param.expect_preserved) {
            auto c = v0::Constant::create(ov::element::f32, param.const_shape, values);
            if (is_ref) {
                ov::disable_conversion(c, ov::element::f16);
            }
            const_node = c;
        } else {
            auto c_f16 = v0::Constant::create(ov::element::f16, param.const_shape, values);
            const_node = std::make_shared<v0::Convert>(c_f16, ov::element::f32);
        }

        std::shared_ptr<v0::MatMul> matmul;
        if (param.const_on_lhs) {
            matmul = std::make_shared<v0::MatMul>(const_node, dyn_param, param.transpose_a, param.transpose_b);
        } else {
            matmul = std::make_shared<v0::MatMul>(dyn_param, const_node, param.transpose_a, param.transpose_b);
        }
        auto sin_out = std::make_shared<v0::Sin>(matmul);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{dyn_param});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

INSTANTIATE_TEST_SUITE_P(
    MarkTrigInputConstantsMatMul,
    MarkTrigInputConstantsMatMulTest,
    testing::Values(
        MatMulTrigParam{ov::Shape{1, 64, 1},
                        ov::PartialShape{1, 1, -1},
                        false,
                        false,
                        true,
                        true,
                        "StandardOuterProduct"},
        MatMulTrigParam{ov::Shape{1, 64, 1},
                        ov::PartialShape::dynamic(),
                        false,
                        false,
                        true,
                        true,
                        "OuterProductDynamicRhs"},
        MatMulTrigParam{ov::Shape{1, 1, 64},
                        ov::PartialShape{1, 1, -1},
                        true,
                        false,
                        true,
                        true,
                        "OuterProductTransposeA"},
        MatMulTrigParam{ov::Shape{1, 64, 1},
                        ov::PartialShape{1, -1, 1},
                        false,
                        true,
                        true,
                        true,
                        "OuterProductTransposeB"},
        MatMulTrigParam{ov::Shape{1, 1, 64},
                        ov::PartialShape{1, -1, 1},
                        false,
                        false,
                        false,
                        true,
                        "OuterProductConstOnRhs"},
        MatMulTrigParam{ov::Shape{1}, ov::Shape{1}, false, false, true, true, "OneDimContractionOne"},
        MatMulTrigParam{ov::Shape{64}, ov::Shape{64}, false, false, true, false, "OneDimDotProductNotOuter"},
        MatMulTrigParam{ov::Shape{1, 64}, ov::PartialShape{64, -1}, false, false, true, false, "DenseContractionK64"}),
    MarkTrigInputConstantsMatMulTest::get_test_name);

TEST_F(MarkTrigInputConstantsTests, DynamicUnknownKMatMulDoesNotProtectConstant) {
    const auto build_model = [](bool is_ref) {
        auto lhs_param = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1});
        auto rhs_param = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1});
        std::shared_ptr<ov::Node> scale_node;
        if (is_ref) {
            auto scale_f16 = v0::Constant::create(ov::element::f16, ov::Shape{1}, {0.5f});
            scale_node = std::make_shared<v0::Convert>(scale_f16, ov::element::f32);
        } else {
            scale_node = v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        }
        auto scaled_lhs = std::make_shared<v1::Multiply>(lhs_param, scale_node);
        auto dense_matmul = std::make_shared<v0::MatMul>(scaled_lhs, rhs_param);
        auto sin_out = std::make_shared<v0::Sin>(dense_matmul);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{lhs_param, rhs_param});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, StopsAtConvolutionBarrier) {
    const auto build_model = [](bool is_ref) {
        auto input = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 8, 8});
        // Use a 1D-equivalent weight shape {1, 1, 3, 1} so compression proves the Convolution barrier stopped
        // traversal.
        std::shared_ptr<ov::Node> conv_weights;
        if (is_ref) {
            auto weights_f16 = v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 3, 1}, {0.25f, 0.5f, 0.75f});
            conv_weights = std::make_shared<v0::Convert>(weights_f16, ov::element::f32);
        } else {
            conv_weights = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 3, 1}, {0.25f, 0.5f, 0.75f});
        }
        auto conv = std::make_shared<v1::Convolution>(input,
                                                      conv_weights,
                                                      ov::Strides{1, 1},
                                                      ov::CoordinateDiff{0, 0},
                                                      ov::CoordinateDiff{0, 0},
                                                      ov::Strides{1, 1});
        auto sin_out = std::make_shared<v0::Sin>(conv);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{input});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, ConvertLikeTracesOnlyDataInput) {
    const auto build_model = [](bool is_ref) {
        auto pos = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto data_const = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.125f, 0.25f, 0.375f, 0.5f});
        std::shared_ptr<ov::Node> like_node;
        if (is_ref) {
            ov::disable_conversion(data_const, ov::element::f16);
            auto like_f16 = v0::Constant::create(ov::element::f16, ov::Shape{1, 4}, {0.5f, 0.5f, 0.5f, 0.5f});
            like_node = std::make_shared<v0::Convert>(like_f16, ov::element::f32);
        } else {
            like_node = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.5f, 0.5f, 0.5f, 0.5f});
        }

        auto converted = std::make_shared<v1::ConvertLike>(data_const, like_node);
        auto angles = std::make_shared<v1::Multiply>(pos, converted);
        auto sin_out = std::make_shared<v0::Sin>(angles);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out}, ov::ParameterVector{pos});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, PropagatesThroughAngleArithmeticAndLayoutOps) {
    const auto build_model = [](bool is_ref) {
        auto pos = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto cond = std::make_shared<v0::Parameter>(ov::element::boolean, ov::Shape{1, 4});

        const auto make_protected = [&](const ov::Shape& shape, const std::vector<float>& vals) {
            auto c = v0::Constant::create(ov::element::f32, shape, vals);
            if (is_ref) {
                ov::disable_conversion(c, ov::element::f16);
            }
            return c;
        };

        auto range_v4 = std::make_shared<ov::op::v4::Range>(make_protected(ov::Shape{}, {0.0f}),
                                                            make_protected(ov::Shape{}, {8.0f}),
                                                            make_protected(ov::Shape{}, {2.0f}),
                                                            ov::element::f32);
        auto range_v0 = std::make_shared<v0::Range>(make_protected(ov::Shape{}, {0.0f}),
                                                    make_protected(ov::Shape{}, {4.0f}),
                                                    make_protected(ov::Shape{}, {1.0f}));
        auto combined_range = std::make_shared<v1::Add>(range_v4, range_v0);

        auto log_node = std::make_shared<v0::Log>(make_protected(ov::Shape{1}, {0.5f}));
        auto neg_node = std::make_shared<v0::Negative>(log_node);
        auto exp_arg = std::make_shared<v1::Multiply>(combined_range, neg_node);
        auto exp_node = std::make_shared<v0::Exp>(exp_arg);

        auto pow_node = std::make_shared<v1::Power>(exp_node, make_protected(ov::Shape{1}, {0.5f}));
        auto clamp_node = std::make_shared<v0::Clamp>(pow_node, 0.0, 10.0);

        auto div_node = std::make_shared<v1::Divide>(clamp_node, make_protected(ov::Shape{1}, {2.0f}));
        auto add_node = std::make_shared<v1::Add>(div_node, make_protected(ov::Shape{1}, {0.25f}));
        auto sub_node = std::make_shared<v1::Subtract>(add_node, make_protected(ov::Shape{1}, {0.125f}));

        auto max_node = std::make_shared<v1::Maximum>(sub_node, make_protected(ov::Shape{1}, {0.125f}));
        auto min_node = std::make_shared<v1::Minimum>(max_node, make_protected(ov::Shape{1}, {4.0f}));

        auto reshaped = std::make_shared<v1::Reshape>(min_node,
                                                      v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 4}),
                                                      false);
        auto unsqueezed =
            std::make_shared<v0::Unsqueeze>(reshaped, v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
        auto squeezed =
            std::make_shared<ov::op::v15::Squeeze>(unsqueezed,
                                                   v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
        auto bcast =
            std::make_shared<ov::op::v3::Broadcast>(squeezed,
                                                    v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 4}));
        auto tiled = std::make_shared<v0::Tile>(bcast, v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2}));
        auto sliced = std::make_shared<ov::op::v8::Slice>(tiled,
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 0}),
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 4}),
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 1}));
        auto strided = std::make_shared<v1::StridedSlice>(sliced,
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 0}),
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 4}),
                                                          std::vector<int64_t>{0, 0},
                                                          std::vector<int64_t>{0, 0});
        auto split = std::make_shared<v1::Split>(strided, v0::Constant::create(ov::element::i64, ov::Shape{}, {0}), 2);
        auto vsplit = std::make_shared<v1::VariadicSplit>(split->output(0),
                                                          v0::Constant::create(ov::element::i64, ov::Shape{}, {1}),
                                                          v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 2}));
        auto cat = std::make_shared<v0::Concat>(ov::OutputVector{vsplit->output(0), vsplit->output(1)}, 1);
        auto gathered =
            std::make_shared<ov::op::v8::Gather>(cat,
                                                 v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3}),
                                                 v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
        auto gather_nd =
            std::make_shared<ov::op::v8::GatherND>(gathered,
                                                   v0::Constant::create(ov::element::i64, ov::Shape{1, 1}, {0}));
        auto scatter_updates = make_protected(ov::Shape{1, 4}, {0.25f, 0.5f, 0.75f, 1.0f});
        auto scattered =
            std::make_shared<ov::op::v15::ScatterNDUpdate>(gather_nd,
                                                           v0::Constant::create(ov::element::i64, ov::Shape{1, 1}, {0}),
                                                           scatter_updates);

        auto else_branch = make_protected(ov::Shape{1, 4}, {0.5f, 0.25f, 0.125f, 0.0625f});
        auto selected = std::make_shared<v1::Select>(cond, scattered, else_branch);
        auto angles = std::make_shared<v1::Multiply>(pos, selected);
        auto cos_out = std::make_shared<v0::Cos>(angles);

        return std::make_shared<ov::Model>(ov::OutputVector{cos_out}, ov::ParameterVector{pos, cond});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, HandlesIfSubgraphInnerOuterAndOutputConstants) {
    const auto build_model = [](bool is_ref) {
        auto pos_outer = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto cond = v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
        auto outer_inv_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.5f, 0.25f, 0.125f, 0.0625f});

        auto then_pos = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto then_freq = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto inner_scale = v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        auto then_mul = std::make_shared<v1::Multiply>(then_pos, then_freq);
        auto then_scaled = std::make_shared<v1::Multiply>(then_mul, inner_scale);
        auto then_sin = std::make_shared<v0::Sin>(then_scaled);
        auto then_res = std::make_shared<v0::Result>(then_sin);
        auto then_body =
            std::make_shared<ov::Model>(ov::OutputVector{then_res}, ov::ParameterVector{then_pos, then_freq});

        auto else_pos = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto else_branch_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.25f, 0.25f, 0.25f, 0.25f});
        auto else_mul = std::make_shared<v1::Multiply>(else_pos, else_branch_freq);
        auto else_res = std::make_shared<v0::Result>(else_mul);
        auto else_body = std::make_shared<ov::Model>(ov::OutputVector{else_res}, ov::ParameterVector{else_pos});

        if (is_ref) {
            ov::disable_conversion(outer_inv_freq, ov::element::f16);
            ov::disable_conversion(inner_scale, ov::element::f16);
            ov::disable_conversion(else_branch_freq, ov::element::f16);
        }

        auto if_op = std::make_shared<ov::op::v8::If>(cond);
        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        if_op->set_input(pos_outer, then_pos, else_pos);
        if_op->set_input(outer_inv_freq, then_freq, nullptr);
        auto if_out = if_op->set_output(then_res, else_res);

        // Feed the If output into an outer Cos so else_branch_freq is reached via OutputDescription.
        auto outer_cos = std::make_shared<v0::Cos>(if_out);
        return std::make_shared<ov::Model>(ov::OutputVector{outer_cos}, ov::ParameterVector{pos_outer});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, ChainedIfSubgraphsLinearTraversal) {
    // 25 sequential 2-body If ops feeding both Sin and Cos would trigger O(2^25) recursion without memoization.
    constexpr size_t num_chained_ifs = 25;
    const auto build_model = [](bool is_ref) {
        auto pos = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto cond = v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
        auto inv_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.5f, 0.25f, 0.125f, 0.0625f});
        if (is_ref) {
            ov::disable_conversion(inv_freq, ov::element::f16);
        }

        ov::Output<ov::Node> current = std::make_shared<v1::Multiply>(pos, inv_freq);
        for (size_t i = 0; i < num_chained_ifs; ++i) {
            auto then_in = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
            auto then_res = std::make_shared<v0::Result>(then_in);
            auto then_body = std::make_shared<ov::Model>(ov::OutputVector{then_res}, ov::ParameterVector{then_in});

            auto else_in = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
            auto else_res = std::make_shared<v0::Result>(else_in);
            auto else_body = std::make_shared<ov::Model>(ov::OutputVector{else_res}, ov::ParameterVector{else_in});

            auto if_op = std::make_shared<ov::op::v8::If>(cond);
            if_op->set_then_body(then_body);
            if_op->set_else_body(else_body);
            if_op->set_input(current, then_in, else_in);
            current = if_op->set_output(then_res, else_res);
        }

        auto sin_out = std::make_shared<v0::Sin>(current);
        auto cos_out = std::make_shared<v0::Cos>(current);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out}, ov::ParameterVector{pos});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, LoopMergedInputBackEdgePreservesDeltaAndInitConstants) {
    const auto build_model = [](bool is_ref) {
        auto trip_count = v0::Constant::create(ov::element::i64, ov::Shape{}, {4});
        auto exec_cond = v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
        auto init_phase = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.125f, 0.25f, 0.375f, 0.5f});
        auto hidden_in = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});

        auto body_phase = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto body_hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto delta_freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 4}, {0.5f, 0.25f, 0.125f, 0.0625f});
        auto next_phase = std::make_shared<v1::Add>(body_phase, delta_freq);
        auto sin_phase = std::make_shared<v0::Sin>(body_phase);

        std::shared_ptr<ov::Node> weight_node;
        if (is_ref) {
            ov::disable_conversion(init_phase, ov::element::f16);
            ov::disable_conversion(delta_freq, ov::element::f16);
            auto weight_f16 = v0::Constant::create(ov::element::f16, ov::Shape{4, 4}, std::vector<float>(16, 0.25f));
            weight_node = std::make_shared<v0::Convert>(weight_f16, ov::element::f32);
        } else {
            weight_node = v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, std::vector<float>(16, 0.25f));
        }
        auto proj = std::make_shared<v0::MatMul>(body_hidden, weight_node);
        auto body_cond = v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});

        auto cond_res = std::make_shared<v0::Result>(body_cond);
        auto next_phase_res = std::make_shared<v0::Result>(next_phase);
        auto sin_res = std::make_shared<v0::Result>(sin_phase);
        auto proj_res = std::make_shared<v0::Result>(proj);
        auto body = std::make_shared<ov::Model>(ov::ResultVector{cond_res, next_phase_res, sin_res, proj_res},
                                                ov::ParameterVector{body_phase, body_hidden});

        auto loop = std::make_shared<ov::op::v5::Loop>(trip_count, exec_cond);
        loop->set_function(body);
        loop->set_special_body_ports({-1, 0});
        loop->set_merged_input(body_phase, init_phase, next_phase_res);
        loop->set_invariant_input(body_hidden, hidden_in);
        auto sin_out = loop->get_iter_value(sin_res, -1);
        auto proj_out = loop->get_iter_value(proj_res, -1);

        return std::make_shared<ov::Model>(ov::OutputVector{sin_out, proj_out}, ov::ParameterVector{hidden_in});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

enum class GatherOpKind {
    GatherV8,
    GatherNDV8,
    GatherElementsV6,
    ReshapeThenGatherV8,
};

struct GatherTrigTableParam {
    ov::element::Type element_type;
    ov::Shape shape;
    GatherOpKind kind;
    bool expect_preserved;
    std::string name;
};

class MarkTrigInputConstantsGatherTableTest : public MarkTrigInputConstantsTests,
                                              public testing::WithParamInterface<GatherTrigTableParam> {
public:
    static std::string get_test_name(const testing::TestParamInfo<GatherTrigTableParam>& info) {
        return info.param.name;
    }
};

TEST_P(MarkTrigInputConstantsGatherTableTest, RespectsGatherDataTableBounds) {
    const auto& param = GetParam();
    const size_t num_elems = ov::shape_size(param.shape);
    const auto make_const = [&](ov::element::Type type) {
        if (type == ov::element::f64) {
            return v0::Constant::create(ov::element::f64, param.shape, std::vector<double>(num_elems, 0.125));
        }
        return v0::Constant::create(type, param.shape, std::vector<float>(num_elems, 0.125f));
    };

    const auto build_model = [&](bool is_ref) {
        std::shared_ptr<ov::Node> table_node;
        if (!is_ref || param.expect_preserved) {
            auto table = make_const(param.element_type);
            if (is_ref) {
                ov::disable_conversion(table, ov::element::f16);
            }
            table_node = table;
        } else {
            auto table_f16 = make_const(ov::element::f16);
            table_node = std::make_shared<v0::Convert>(table_f16, param.element_type);
        }

        std::shared_ptr<v0::Parameter> indices;
        std::shared_ptr<ov::Node> gathered;
        switch (param.kind) {
        case GatherOpKind::GatherV8: {
            indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
            gathered = std::make_shared<ov::op::v8::Gather>(table_node,
                                                            indices,
                                                            v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
            break;
        }
        case GatherOpKind::GatherNDV8: {
            indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, 2});
            gathered = std::make_shared<ov::op::v8::GatherND>(table_node, indices);
            break;
        }
        case GatherOpKind::GatherElementsV6: {
            indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::Shape{4, 64});
            gathered = std::make_shared<ov::op::v6::GatherElements>(table_node, indices, 0);
            break;
        }
        case GatherOpKind::ReshapeThenGatherV8: {
            indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
            const int64_t flat_rows = static_cast<int64_t>(param.shape[0] * param.shape[1]);
            const int64_t cols = static_cast<int64_t>(param.shape[2]);
            auto flat_table =
                std::make_shared<v1::Reshape>(table_node,
                                              v0::Constant::create(ov::element::i64, ov::Shape{2}, {flat_rows, cols}),
                                              false);
            gathered = std::make_shared<ov::op::v8::Gather>(flat_table,
                                                            indices,
                                                            v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
            break;
        }
        }

        auto sin_out = std::make_shared<v0::Sin>(gathered);
        auto cos_out = std::make_shared<v0::Cos>(gathered);
        return std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out}, ov::ParameterVector{indices});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

INSTANTIATE_TEST_SUITE_P(
    MarkTrigInputConstantsGatherTable,
    MarkTrigInputConstantsGatherTableTest,
    testing::Values(
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{12100, 64},
                             GatherOpKind::GatherV8,
                             true,
                             "Pixtral2DTableGatherV8"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{32, 32, 64},
                             GatherOpKind::GatherNDV8,
                             true,
                             "Vision3DGridGatherND"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{128, 64},
                             GatherOpKind::GatherElementsV6,
                             true,
                             "GatherElements2DTable"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{110, 110, 64},
                             GatherOpKind::ReshapeThenGatherV8,
                             true,
                             "Vision3DGridReshapeThenGatherV8"},
        GatherTrigTableParam{ov::element::f64, ov::Shape{128, 64}, GatherOpKind::GatherV8, true, "GatherTable2DF64"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{16384, 128},
                             GatherOpKind::GatherV8,
                             true,
                             "GatherBoundary2MElements"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{16385, 128},
                             GatherOpKind::GatherV8,
                             false,
                             "GatherExceedsMaxElements"},
        GatherTrigTableParam{ov::element::f32,
                             ov::Shape{2, 2, 16, 16},
                             GatherOpKind::GatherV8,
                             false,
                             "GatherExceedsMaxNonUnitDims4D"}),
    MarkTrigInputConstantsGatherTableTest::get_test_name);

TEST_F(MarkTrigInputConstantsTests, GatherDiamondOrderIndependentPreserves2DTable) {
    // 2D angle table feeds a shared intermediate op (Negative) consumed by both a direct Sin
    // (visited first in non-Gather mode) and Gather -> Cos. Upgrading both the intermediate op
    // and the 2D table to Gather-data mode must preserve the table regardless of traversal order.
    const std::vector<float> vals(128 * 64, 0.125f);
    const auto build_model = [&](bool is_ref) {
        auto indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        auto table = v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, vals);
        if (is_ref) {
            ov::disable_conversion(table, ov::element::f16);
        }
        auto shared_neg = std::make_shared<v0::Negative>(table);
        auto direct_sin = std::make_shared<v0::Sin>(shared_neg);
        auto gathered = std::make_shared<ov::op::v8::Gather>(shared_neg,
                                                             indices,
                                                             v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto gather_cos = std::make_shared<v0::Cos>(gathered);
        return std::make_shared<ov::Model>(ov::OutputVector{direct_sin, gather_cos}, ov::ParameterVector{indices});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, GatherAcrossIfSubgraphBoundariesPreserves2DTable) {
    const std::vector<float> vals(128 * 64, 0.125f);
    const auto build_model = [&](bool is_ref) {
        auto indices_outer = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        auto cond = v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
        auto outer_table = v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, vals);
        auto inner_table = v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, vals);
        if (is_ref) {
            ov::disable_conversion(outer_table, ov::element::f16);
            ov::disable_conversion(inner_table, ov::element::f16);
        }

        // Then-body: Gather inside If reads outer 2D table and feeds Sin.
        auto then_table_param = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{128, 64});
        auto then_idx_param = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        auto then_gather =
            std::make_shared<ov::op::v8::Gather>(then_table_param,
                                                 then_idx_param,
                                                 v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto then_sin = std::make_shared<v0::Sin>(then_gather);
        auto then_table_res = std::make_shared<v0::Result>(inner_table);
        auto then_sin_res = std::make_shared<v0::Result>(then_sin);
        auto then_body = std::make_shared<ov::Model>(ov::OutputVector{then_table_res, then_sin_res},
                                                     ov::ParameterVector{then_table_param, then_idx_param});

        // Else-body: passes through outer 2D table for outer Gather -> Cos.
        auto else_table_param = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{128, 64});
        auto else_idx_param = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        auto else_gather =
            std::make_shared<ov::op::v8::Gather>(else_table_param,
                                                 else_idx_param,
                                                 v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto else_table_res = std::make_shared<v0::Result>(else_table_param);
        auto else_out_res = std::make_shared<v0::Result>(else_gather);
        auto else_body = std::make_shared<ov::Model>(ov::OutputVector{else_table_res, else_out_res},
                                                     ov::ParameterVector{else_table_param, else_idx_param});

        auto if_op = std::make_shared<ov::op::v8::If>(cond);
        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        if_op->set_input(outer_table, then_table_param, else_table_param);
        if_op->set_input(indices_outer, then_idx_param, else_idx_param);
        auto table_out = if_op->set_output(then_table_res, else_table_res);
        auto sin_out = if_op->set_output(then_sin_res, else_out_res);

        // Outer Gather reads inner_table from If output and feeds Cos.
        auto outer_gather =
            std::make_shared<ov::op::v8::Gather>(table_out,
                                                 indices_outer,
                                                 v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto outer_cos = std::make_shared<v0::Cos>(outer_gather);
        return std::make_shared<ov::Model>(ov::OutputVector{outer_cos, sin_out}, ov::ParameterVector{indices_outer});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

TEST_F(MarkTrigInputConstantsTests, GatherNotFeedingTrigCompresses2DTable) {
    const std::vector<float> vals(128 * 64, 0.25f);
    const auto build_model = [&](bool is_ref) {
        auto indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        std::shared_ptr<ov::Node> embed_table;
        if (is_ref) {
            auto embed_f16 = v0::Constant::create(ov::element::f16, ov::Shape{128, 64}, vals);
            embed_table = std::make_shared<v0::Convert>(embed_f16, ov::element::f32);
        } else {
            embed_table = v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, vals);
        }
        auto gathered = std::make_shared<ov::op::v8::Gather>(embed_table,
                                                             indices,
                                                             v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        return std::make_shared<ov::Model>(ov::OutputVector{gathered}, ov::ParameterVector{indices});
    };

    model = build_model(false);
    model_ref = build_model(true);
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "plugin/transformations/swiglu_fusion_with_clamp.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/clamp.hpp"
#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "ov_ops/glu.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"
using namespace ov;
using namespace testing;
using namespace ov::intel_gpu;
TEST_F(TransformationTestsF, SwishFusionWithClamp) {
    {
        auto reshape = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{32, -1, 2880});
        auto convert1 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 5760});
        auto gemm_up = std::make_shared<ov::op::v0::MatMul>(reshape, convert1);
        auto add_const1 = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{32, 1, 5760});
        auto add_gemm = std::make_shared<ov::op::v1::Add>(gemm_up, add_const1);

        auto start1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {0});
        auto stop1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2880});
        auto step = ov::op::v0::Constant::create(element::i64, Shape{1}, {1});
        auto axis = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto slice1 = std::make_shared<ov::op::v8::Slice>(add_gemm, start1, stop1, step, axis);

        auto start2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2880});
        auto stop2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {5760});
        auto slice2 = std::make_shared<ov::op::v8::Slice>(add_gemm, start2, stop2, step, axis);

        auto min_val = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{1, 1, 1});
        auto min = std::make_shared<ov::op::v1::Minimum>(slice1, min_val);
        auto beta = ov::op::v0::Constant::create(element::f32, Shape{}, {1.7f});
        auto swish = std::make_shared<ov::op::v4::Swish>(min, beta);

        auto clamp = std::make_shared<ov::op::v0::Clamp>(slice2, -7.0, 7.0);
        auto add_const2 = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{1, 1, 1});
        auto add_clamp = std::make_shared<ov::op::v1::Add>(clamp, add_const2);

        auto multiply = std::make_shared<ov::op::v1::Multiply>(swish, add_clamp);

        auto convert2 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 2880});

        auto gemm_down = std::make_shared<ov::op::v0::MatMul>(multiply, convert2);

        auto result = std::make_shared<ov::op::v0::Result>(gemm_down);

        model = std::make_shared<ov::Model>(ResultVector{result}, ParameterVector{reshape, convert1, convert2});

        manager.register_pass<SwiGluFusionWithClamp>();
    }
    {
        auto reshape = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{32, -1, 2880});
        auto convert1 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 5760});
        auto gemm_up = std::make_shared<ov::op::v0::MatMul>(reshape, convert1);
        auto swiglu_with_clamp = std::make_shared<
            ov::intel_gpu::op::SwiGluWithClamp>(gemm_up, 2, 2880, ov::op::internal::GLU::GluType::Swish, 0, -7, 7, 1.7f, 0.0f, ov::element::Type_t::f32);
        auto result = std::make_shared<ov::op::v0::Result>(swiglu_with_clamp);

        model_ref = std::make_shared<ov::Model>(ResultVector{result}, ParameterVector{reshape, convert1});
    }
}

TEST_F(TransformationTestsF, SwishFusionWithClampStrided) {
    {
        auto reshape = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{32, -1, 2880});
        auto convert1 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 5760});
        auto gemm_up = std::make_shared<ov::op::v0::MatMul>(reshape, convert1);
        auto add_const1 = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{32, 1, 5760});
        auto add_gemm = std::make_shared<ov::op::v1::Add>(gemm_up, add_const1);

        auto start1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {0});
        auto stop1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {5760});
        auto step1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto axis1 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto slice1 = std::make_shared<ov::op::v8::Slice>(add_gemm, start1, stop1, step1, axis1);

        auto start2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {1});
        auto stop2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {5760});
        auto step2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto axis2 = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto slice2 = std::make_shared<ov::op::v8::Slice>(add_gemm, start2, stop2, step2, axis2);

        auto min_val = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{1, 1, 1});
        auto min = std::make_shared<ov::op::v1::Minimum>(slice1, min_val);
        auto beta = ov::op::v0::Constant::create(element::f32, Shape{}, {1.7f});
        auto swish = std::make_shared<ov::op::v4::Swish>(min, beta);

        auto clamp = std::make_shared<ov::op::v0::Clamp>(slice2, -7.0, 7.0);
        auto add_const2 = std::make_shared<ov::op::v0::Constant>(element::f32, Shape{1, 1, 1});
        auto add_clamp = std::make_shared<ov::op::v1::Add>(clamp, add_const2);

        auto multiply = std::make_shared<ov::op::v1::Multiply>(swish, add_clamp);

        auto convert2 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 2880});

        auto gemm_down = std::make_shared<ov::op::v0::MatMul>(multiply, convert2);

        auto result = std::make_shared<ov::op::v0::Result>(gemm_down);

        model = std::make_shared<ov::Model>(ResultVector{result}, ParameterVector{reshape, convert1, convert2});

        manager.register_pass<SwiGluFusionWithClamp>();
    }
    {
        auto reshape = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{32, -1, 2880});
        auto convert1 = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{32, 2880, 5760});
        auto gemm_up = std::make_shared<ov::op::v0::MatMul>(reshape, convert1);
        auto swiglu_with_clamp = std::make_shared<
            ov::intel_gpu::op::SwiGluWithClamp>(gemm_up, 2, 2, ov::op::internal::GLU::GluType::Swish, 0, -7, 7, 1.7f, 0.0f, ov::element::Type_t::f32);
        auto result = std::make_shared<ov::op::v0::Result>(swiglu_with_clamp);

        model_ref = std::make_shared<ov::Model>(ResultVector{result}, ParameterVector{reshape, convert1});
    }
}

TEST_F(TransformationTestsF, AWQGLUFusionDynamicConcatSplitLengths) {
    auto scale_const = ov::op::v0::Constant::create(element::f16, Shape{1, 1, 8192}, std::vector<float>(8192, 0.05f));
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, 1, 16384});
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(input, element::i64);
        auto gather_idx = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto gather_axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
        auto last_dim = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
        auto two = ov::op::v0::Constant::create(element::i64, Shape{1}, {2});
        auto half_dim = std::make_shared<ov::op::v1::Divide>(last_dim, two);
        auto minus_one = ov::op::v0::Constant::create(element::i64, Shape{1}, {-1});
        auto split_lengths = std::make_shared<ov::op::v0::Concat>(OutputVector{half_dim, minus_one}, 0);

        auto axis_const = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis_const, split_lengths);
        auto beta = ov::op::v0::Constant::create(element::f16, Shape{}, {1.0f});
        auto swish = std::make_shared<ov::op::v4::Swish>(variadic_split->output(0), beta);
        auto awq_mul = std::make_shared<ov::op::v1::Multiply>(swish, scale_const);
        auto root_mul = std::make_shared<ov::op::v1::Multiply>(awq_mul, variadic_split->output(1));

        model = std::make_shared<ov::Model>(OutputVector{root_mul}, ParameterVector{input});
        manager.register_pass<AWQGLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, 1, 16384});
        auto glu = std::make_shared<ov::op::internal::GLU>(input,
                                                           -1,
                                                           8192,
                                                           ov::op::internal::GLU::GluType::Swish,
                                                           0,
                                                           element::f16);
        auto scaled_glu = std::make_shared<ov::op::v1::Multiply>(glu, scale_const);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_glu}, ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, AWQGLUFusionCommutativeGateIdx1) {
    auto scale_const = ov::op::v0::Constant::create(element::f16, Shape{1, 1, 32}, std::vector<float>(32, 0.25f));
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 64});
        auto axis_const = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
        auto split_lengths = ov::op::v0::Constant::create(element::i64, Shape{2}, {-1, 32});
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis_const, split_lengths);
        auto swish = std::make_shared<ov::op::v4::Swish>(variadic_split->output(1));
        auto awq_mul = std::make_shared<ov::op::v1::Multiply>(scale_const, swish);
        auto root_mul = std::make_shared<ov::op::v1::Multiply>(variadic_split->output(0), awq_mul);

        model = std::make_shared<ov::Model>(OutputVector{root_mul}, ParameterVector{input});
        manager.register_pass<AWQGLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{-1, -1, 64});
        auto glu = std::make_shared<ov::op::internal::GLU>(input,
                                                           -1,
                                                           32,
                                                           ov::op::internal::GLU::GluType::Swish,
                                                           1,
                                                           element::f16);
        auto scaled_glu = std::make_shared<ov::op::v1::Multiply>(glu, scale_const);
        model_ref = std::make_shared<ov::Model>(OutputVector{scaled_glu}, ParameterVector{input});
    }
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/glu_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/glu.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov::pass;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
TEST_F(TransformationTestsF, GLUFusionTest1) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, 1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, -1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lenghts = 3;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, 1, 6});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lenghts,
                                                              ov::op::internal::GLU::GluType::Swish,
                                                              0,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionTest2) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
}

TEST_F(TransformationTestsF, GLUFusionTest3) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, -1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lenghts = 3;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lenghts,
                                                              ov::op::internal::GLU::GluType::Swish,
                                                              0,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionTest3ReverseOrder) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, -1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(variadic_split->output(1), swish);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lenghts = 3;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lenghts,
                                                              ov::op::internal::GLU::GluType::Swish,
                                                              0,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionTest4) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, -1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(0));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
}

TEST_F(TransformationTestsF, GeGLUFusionTest1) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, 1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, -1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto gelu = std::make_shared<ov::op::v7::Gelu>(variadic_split->output(1));
        auto mul = std::make_shared<v1::Multiply>(variadic_split->output(0), gelu);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lenghts = 3;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, 1, 6});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lenghts,
                                                              ov::op::internal::GLU::GluType::Gelu,
                                                              1,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionNegativeFirstSplitLength) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 3});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0));
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lengths = 3;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lengths,
                                                              ov::op::internal::GLU::GluType::Swish,
                                                              0,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionDynamicConcatSplitLengthsAndSwishBeta1) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 16});
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        auto gather_idx = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto gather_axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto last_dim = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
        auto two = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto half_dim = std::make_shared<v1::Divide>(last_dim, two);
        auto minus_one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto split_lengths = std::make_shared<v0::Concat>(ov::OutputVector{half_dim, minus_one}, 0);

        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths);
        auto beta = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f});
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0), beta);
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
    {
        int64_t axis = -1;
        int64_t split_lengths = 8;
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 16});
        auto swiglu = std::make_shared<ov::op::internal::GLU>(input,
                                                              axis,
                                                              split_lengths,
                                                              ov::op::internal::GLU::GluType::Swish,
                                                              0,
                                                              ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, GLUFusionSwishNonUnitBetaNegative) {
    {
        auto input = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 6});
        auto axis_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto split_lengths_const = v0::Constant::create(ov::element::i64, ov::Shape{2}, {3, 3});
        auto variadic_split = std::make_shared<v1::VariadicSplit>(input, axis_const, split_lengths_const);
        auto beta = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.5f});
        auto swish = std::make_shared<v4::Swish>(variadic_split->output(0), beta);
        auto mul = std::make_shared<v1::Multiply>(swish, variadic_split->output(1));

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<GLUFusion>();
    }
}

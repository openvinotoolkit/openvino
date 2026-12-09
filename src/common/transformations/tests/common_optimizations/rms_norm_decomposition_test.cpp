// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <openvino/core/model.hpp>
#include <openvino/pass/manager.hpp>
#include <ov_ops/rms.hpp>
#include <string>
#include <transformations/common_optimizations/rms_fusion.hpp>
#include <transformations/utils/utils.hpp>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sqrt.hpp"

using namespace testing;
using namespace ov::pass;

TEST_F(TransformationTestsF, RMSNormFusionTest1) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionTest2) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {1});
        auto div = std::make_shared<ov::op::v1::Divide>(div_const, sqrt);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionTest3) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
}

TEST_F(TransformationTestsF, RMSNormFusionTest4) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Divide>(div_const, sqrt);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
}

TEST_F(TransformationTestsF, RMSNormFusionTest5) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
}

// no convert at the end of the subgraph
TEST_F(TransformationTestsF, RMSNormFusionTest6) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
}

TEST_F(TransformationTestsF, RMSNormFusionTest7) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f16, {}, {2.f});
        auto power_const_convert = std::make_shared<ov::op::v0::Convert>(power_const, ov::element::f32);
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const_convert);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f16, {}, {1e-5f});
        auto eps_convert = std::make_shared<ov::op::v0::Convert>(eps, ov::element::f32);
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps_convert);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f16, {}, {-1});
        auto div_const_convert = std::make_shared<ov::op::v0::Convert>(div_const, ov::element::f32);
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const_convert);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f16,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto gamma_convert = std::make_shared<ov::op::v0::Convert>(gamma, ov::element::f32);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma_convert, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto gamma = ov::op::v0::Constant::create(ov::element::f16,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto gamma_convert = std::make_shared<ov::op::v0::Convert>(gamma, ov::element::f32);
        auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma_convert, 1e-5f, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionTest8) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div = std::make_shared<ov::op::v1::Divide>(input, sqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul = std::make_shared<ov::op::v1::Multiply>(gamma, div);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionTest9) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div = std::make_shared<ov::op::v1::Divide>(input, sqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul = std::make_shared<ov::op::v1::Multiply>(gamma, div);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionTest10) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(mul1, scale);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input, scale});
        manager.register_pass<RMSFusion>(false, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        auto mul = std::make_shared<ov::op::v1::Multiply>(rms, scale);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input, scale});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

TEST_F(TransformationTestsF, RMSNormFusionTest11) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});

        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(mul1, scale);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input, scale});
        manager.register_pass<RMSFusion>(false, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});

        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32);
        auto mul = std::make_shared<ov::op::v1::Multiply>(rms, scale);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input, scale});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

// Explicitly set the mean axes instead of using -1.
TEST_F(TransformationTestsF, RMSNormFusionTest12) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto div_const = ov::op::v0::Constant::create(ov::element::f32, {}, {-1});
        auto div = std::make_shared<ov::op::v1::Power>(sqrt, div_const);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, div);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});

        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-5f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// --- Power(-0.5) direct rsqrt path tests ---

// Power(-0.5) direct path with gamma and tail convert
TEST_F(TransformationTestsF, RMSNormFusionTest13_PowerNegHalf_GammaConvert) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);
        auto comp = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f16);

        model = std::make_shared<ov::Model>(ov::OutputVector{comp}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 6});
        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-6f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Power(-0.5) direct path with gamma, no tail convert
TEST_F(TransformationTestsF, RMSNormFusionTest14_PowerNegHalf_GammaNoConvert) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto rms_const = ov::op::v0::Constant::create(ov::element::f32,
                                                      ov::Shape{6},
                                                      {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, rms_const, 1e-6f, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Power(-0.5) direct path without gamma, with dynamic scale
TEST_F(TransformationTestsF, RMSNormFusionTest15_PowerNegHalf_NoGammaScale) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});

        auto power_const = ov::op::v0::Constant::create(ov::element::f32, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(mul1, scale);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input, scale});
        manager.register_pass<RMSFusion>(false, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});

        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32);
        auto mul = std::make_shared<ov::op::v1::Multiply>(rms, scale);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input, scale});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

// Power(-0.5) direct path with f16 constants and Convert
TEST_F(TransformationTestsF, RMSNormFusionTest16_PowerNegHalf_F16Convert) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto power_const = ov::op::v0::Constant::create(ov::element::f16, {}, {2.f});
        auto power_const_convert = std::make_shared<ov::op::v0::Convert>(power_const, ov::element::f32);
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const_convert);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f16, {}, {1e-5f});
        auto eps_convert = std::make_shared<ov::op::v0::Convert>(eps, ov::element::f32);
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps_convert);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f16, {}, {-0.5f});
        auto neg_half_convert = std::make_shared<ov::op::v0::Convert>(neg_half, ov::element::f32);
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half_convert);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f16,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto gamma_convert = std::make_shared<ov::op::v0::Convert>(gamma, ov::element::f32);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma_convert, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 6});
        auto gamma = ov::op::v0::Constant::create(ov::element::f16,
                                                  ov::Shape{6},
                                                  {0.029f, 0.014f, 0.003f, 0.013f, 0.015f, 0.009f});
        auto gamma_convert = std::make_shared<ov::op::v0::Convert>(gamma, ov::element::f32);
        auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma_convert, 1e-5f, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Multiply(x, x) instead of Power(x, 2) — TFLite RMS norm decomposition pattern
TEST_F(TransformationTestsF, RMSNormFusionTest17_MulSquare_PowerNegHalf) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2048});
        // x^2 via Multiply(x, x)
        auto mul_square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(mul_square, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2048}, std::vector<float>(2048, 1.0f));
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2048});
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2048}, std::vector<float>(2048, 1.0f));
        auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma, 1e-6f, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Multiply(x, x) with optional Reshape before rsqrt — TFLite pattern with keepdims=false
TEST_F(TransformationTestsF, RMSNormFusionTest18_MulSquare_Reshape_PowerNegHalf) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, 30, 256});
        // x^2 via Multiply(x, x)
        auto mul_square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(mul_square, mean_axes, false);
        auto eps = ov::op::v0::Constant::create(ov::element::f16, {1, 1, 1}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        // Reshape to add back the reduced dimension for broadcasting
        auto reshape_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 1, 30, 1});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(add_eps, reshape_shape, false);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f16, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(reshape, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto gamma =
            ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 256}, std::vector<float>(256, 1.0f));
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(gamma, mul1);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, 30, 256});
        auto gamma =
            ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 256}, std::vector<float>(256, 1.0f));
        auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma, 1e-6f, ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Multiply(x, x) without gamma, with dynamic scale — TFLite pattern
TEST_F(TransformationTestsF, RMSNormFusionTest19_MulSquare_NoGamma_DynamicScale) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2048});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2048});
        // x^2 via Multiply(x, x)
        auto mul_square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(mul_square, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(mul1, scale);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul2}, ov::ParameterVector{input, scale});
        manager.register_pass<RMSFusion>(false, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2048});
        auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2048});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32);
        auto mul = std::make_shared<ov::op::v1::Multiply>(rms, scale);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input, scale});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

// Power(-0.5) direct path without gamma, no trailing Multiply (unit normalization)
TEST_F(TransformationTestsF, RMSNormFusionTest20_PowerNegHalf_NoGamma) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 256});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto neg_half = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-0.5f});
        auto rsqrt = std::make_shared<ov::op::v1::Power>(add_eps, neg_half);
        auto mul = std::make_shared<ov::op::v1::Multiply>(input, rsqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 256});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

namespace {
class RMSNormFusionLastAxisGammaTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<RMSFusion>(false, true, true, /*restrict_last_axis_gamma=*/true);
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::shared_ptr<ov::op::v0::Parameter> make_input() {
        return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2, 2});
    }

    static std::shared_ptr<ov::Model> getModel(const std::shared_ptr<ov::op::v0::Constant>& gamma) {
        auto input = make_input();
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, axis, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v1::Add>(mean, eps));
        auto normalized = std::make_shared<ov::op::v1::Divide>(input, sqrt);
        auto output = std::make_shared<ov::op::v1::Multiply>(normalized, gamma);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    }
};
}  // namespace

TEST_F(RMSNormFusionLastAxisGammaTest, GroupedGammaStaysOutsideRMS) {
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 2, 2}, {2.f, 3.f, 4.f, 5.f});
    model = getModel(gamma);
    auto input = make_input();
    auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32);
    auto output = std::make_shared<ov::op::v1::Multiply>(rms, gamma->clone_with_new_inputs({}));
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
}

TEST_F(RMSNormFusionLastAxisGammaTest, SharedGammaStillFuses) {
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 2}, {2.f, 3.f});
    model = getModel(gamma);
    auto input = make_input();
    auto rms =
        std::make_shared<ov::op::internal::RMS>(input, gamma->clone_with_new_inputs({}), 1e-6f, ov::element::f32);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisWithoutGamma) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 256, 4, 4});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
        auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
        auto mul = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);

        model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 256, 4, 4});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-6f, ov::element::f32, 1);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisDisabled) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 256, 4, 4});
    auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
    auto mul = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);

    model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisSpatialGammaNotAbsorbed) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 1, 2});
    auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
    auto normalized = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);
    auto spatial_gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {2.f, 3.f});
    auto output = std::make_shared<ov::op::v1::Multiply>(normalized, spatial_gamma);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    auto input_ref = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 1, 2});
    auto rms = std::make_shared<ov::op::internal::RMS>(input_ref, 1e-6f, ov::element::f32, 1);
    auto spatial_gamma_ref = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {2.f, 3.f});
    auto output_ref = std::make_shared<ov::op::v1::Multiply>(rms, spatial_gamma_ref);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{output_ref}, ov::ParameterVector{input_ref});
    manager.register_pass<RMSFusion>(false, true, true);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisChannelGamma) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 1, 2});
        auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
        auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
        auto normalized = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);
        auto channel_gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 1, 1}, {2.f, 3.f});
        auto output = std::make_shared<ov::op::v1::Multiply>(normalized, channel_gamma);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 1, 2});
        auto channel_gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 1, 1}, {2.f, 3.f});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, channel_gamma, 1e-6f, ov::element::f32, 1);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisKeepDimsFalseNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2, 1, 1});
    auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, false);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
    auto output = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisReshapeNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 4, 4});
    auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    auto power = std::make_shared<ov::op::v1::Power>(input, power_const);
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, false);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto reshape_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 1, 4, 4});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(add_eps, reshape_shape, false);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f});
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, sqrt);
    auto output = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisKeepDimsFalseWithoutReshapeNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2});
    auto power = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, false);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
    auto reciprocal =
        std::make_shared<ov::op::v1::Power>(sqrt, ov::op::v0::Constant::create(ov::element::f32, {}, {-1.f}));
    auto mul = std::make_shared<ov::op::v1::Multiply>(input, reciprocal);
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {1.f, 1.f});
    auto output = std::make_shared<ov::op::v1::Multiply>(mul, gamma);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true, /*restrict_last_axis_gamma=*/true);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisKeepDimsFalseWrongReshapeNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2});
    auto power = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, false);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto reshape =
        std::make_shared<ov::op::v1::Reshape>(add_eps,
                                              ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2}),
                                              false);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
    auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisKeepDimsFalseMismatchedOuterReshapeNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
    auto power = std::make_shared<ov::op::v1::Power>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, mean_axes, false);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto reshape =
        std::make_shared<ov::op::v1::Reshape>(add_eps,
                                              ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {3, 1, 1}),
                                              false);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
    auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisKeepDimsFalseDynamicReshapeFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 6});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, mean_axes, false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            add_eps,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, -1, 1}),
            false);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 6});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisKeepDimsFalse1DFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{6});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, mean_axes, false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{6});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisLowerRankDenomFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1024});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1024});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisLowerRankUnreshaped3DDenomFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1024});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1024});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisLowerRankReshapedDenomFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 4});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto reshape =
            std::make_shared<ov::op::v1::Reshape>(add_eps,
                                                  ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, 1}),
                                                  false);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 4});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisLowerRankDynamicReshapedDenomFuses) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 4});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     false);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto reshape =
            std::make_shared<ov::op::v1::Reshape>(add_eps,
                                                  ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 1}),
                                                  false);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
        auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 4});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisDynamicBroadcastReshapeNotFused) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 4});
    auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
    auto mean =
        std::make_shared<ov::op::v1::ReduceMean>(square,
                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                 true);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
    auto reshape =
        std::make_shared<ov::op::v1::Reshape>(add_eps,
                                              ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 1, 1}),
                                              false);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(reshape);
    auto output = std::make_shared<ov::op::v1::Divide>(input, sqrt);

    model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model_ref = model->clone();
    manager.register_pass<RMSFusion>(false, true, true);
}

TEST_F(TransformationTestsF, RMSNormFusionLastAxisGammaExpandsNormalizedAxisNotAbsorbed) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 1});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                     true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto normalized = std::make_shared<ov::op::v1::Divide>(input, sqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.f, 2.f, 3.f, 4.f});
        auto output = std::make_shared<ov::op::v1::Multiply>(normalized, gamma);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true, /*restrict_last_axis_gamma=*/true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 1});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1.f, 2.f, 3.f, 4.f});
        auto output = std::make_shared<ov::op::v1::Multiply>(rms, gamma);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, RMSNormFusionFeatureAxisGammaExpandsNormalizedAxisNotAbsorbed) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 2});
        auto square = std::make_shared<ov::op::v1::Multiply>(input, input);
        auto mean =
            std::make_shared<ov::op::v1::ReduceMean>(square,
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                     true);
        auto eps = ov::op::v0::Constant::create(ov::element::f32, {}, {1e-5f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);
        auto normalized = std::make_shared<ov::op::v1::Divide>(input, sqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 1, 1}, {1.f, 2.f, 3.f});
        auto output = std::make_shared<ov::op::v1::Multiply>(normalized, gamma);

        model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
        manager.register_pass<RMSFusion>(false, true, true);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 2});
        auto rms = std::make_shared<ov::op::internal::RMS>(input, 1e-5f, ov::element::f32, 1);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 1, 1}, {1.f, 2.f, 3.f});
        auto output = std::make_shared<ov::op::v1::Multiply>(rms, gamma);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

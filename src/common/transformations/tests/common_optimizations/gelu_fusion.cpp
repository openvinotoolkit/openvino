// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#define _USE_MATH_DEFINES

#include "transformations/common_optimizations/gelu_fusion.hpp"

#include <gtest/gtest.h>
#include <math.h>

#include <cmath>
#include <memory>
#include <queue>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/erf.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v7 = ov::op::v7;
enum Mode { DIV, MUL };
class GeluTestsP : public TransformationTestsF, public WithParamInterface<Mode> {};
INSTANTIATE_TEST_SUITE_P(gelu_tests, GeluTestsP, Values(Mode::DIV, Mode::MUL));

Output<Node> div_or_mul(const Mode& mode, const std::shared_ptr<Node>& input, element::Type type) {
    if (mode == Mode::MUL) {
        auto mul_const = v0::Constant::create(type, Shape{1}, {M_SQRT1_2});
        return std::make_shared<v1::Multiply>(input, mul_const);
    } else {
        auto div_const = v0::Constant::create(type, Shape{1}, {M_SQRT2});
        return std::make_shared<v1::Divide>(input, div_const);
    }
}

TEST_P(GeluTestsP, GeluFusionPatternOne) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f32));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, mul_const);
        auto mul = std::make_shared<v1::Multiply>(mul_first, add);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfOne>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_P(GeluTestsP, GeluFusionPatternOneF16) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});

        auto add_const = v0::Constant::create(element::f16, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f16, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f16));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, mul_const);
        auto mul = std::make_shared<v1::Multiply>(mul_first, add);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfOne>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_P(GeluTestsP, GeluFusionPatternTwo) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});

        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f32));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, add);
        auto mul = std::make_shared<v1::Multiply>(mul_first, mul_const);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfTwo>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_P(GeluTestsP, GeluFusionPatternTwoF16) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});

        auto add_const = v0::Constant::create(element::f16, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f16, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f16));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, add);
        auto mul = std::make_shared<v1::Multiply>(mul_first, mul_const);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfTwo>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_P(GeluTestsP, GeluFusionPatternThree) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});

        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f32));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(add, mul_const);
        auto mul = std::make_shared<v1::Multiply>(data, mul_first);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfThree>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_P(GeluTestsP, GeluFusionPatternThreeF16) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});

        auto add_const = v0::Constant::create(element::f16, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f16, Shape{1}, {0.5});

        auto erf = std::make_shared<v0::Erf>(div_or_mul(GetParam(), data, element::f16));
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(add, mul_const);
        auto mul = std::make_shared<v1::Multiply>(data, mul_first);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfThree>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionPatternFour) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});

        auto mul1_const = v0::Constant::create(element::f32, Shape{1}, {1.0f / M_SQRT2});
        auto add_const = v0::Constant::create(element::f32, Shape{1}, {0.5f});
        auto mul2_const = v0::Constant::create(element::f32, Shape{1}, {0.5f});

        auto mul1 = std::make_shared<v1::Multiply>(data, mul1_const);
        auto erf = std::make_shared<v0::Erf>(mul1);
        auto mul2 = std::make_shared<v1::Multiply>(erf, mul2_const);
        auto add = std::make_shared<v1::Add>(mul2, add_const);
        auto mul3 = std::make_shared<v1::Multiply>(data, add);

        model = std::make_shared<Model>(OutputVector{mul3}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfFour>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionPatternFourF16) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});

        auto mul1_const = v0::Constant::create(element::f16, Shape{1}, {1.0f / M_SQRT2});
        auto add_const = v0::Constant::create(element::f16, Shape{1}, {0.5f});
        auto mul2_const = v0::Constant::create(element::f16, Shape{1}, {0.5f});

        auto mul1 = std::make_shared<v1::Multiply>(data, mul1_const);
        auto erf = std::make_shared<v0::Erf>(mul1);
        auto mul2 = std::make_shared<v1::Multiply>(erf, mul2_const);
        auto add = std::make_shared<v1::Add>(mul2, add_const);
        auto mul3 = std::make_shared<v1::Multiply>(data, add);

        model = std::make_shared<Model>(OutputVector{mul3}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfFour>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f16, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionPatternIncorrectDivConstValue) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});

        auto div_const = v0::Constant::create(element::f32, Shape{1}, {1.4149});
        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto div = std::make_shared<v1::Divide>(data, div_const);
        auto erf = std::make_shared<v0::Erf>(div);
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, add);
        auto mul = std::make_shared<v1::Multiply>(mul_first, mul_const);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});
        model_ref = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfTwo>();
    }
}

TEST_F(TransformationTestsF, GeluFusionPatternTooShortDivConstValue) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});

        auto div_const = v0::Constant::create(element::f32, Shape{1}, {1.4142});
        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto div = std::make_shared<v1::Divide>(data, div_const);
        auto erf = std::make_shared<v0::Erf>(div);
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(data, add);
        auto mul = std::make_shared<v1::Multiply>(mul_first, mul_const);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});
        model_ref = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfTwo>();
    }
}

TEST_F(TransformationTestsF, GeluFusionPatternVariadicSplitAsInput) {
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, PartialShape{-1, -1, 512});
        auto axis = std::make_shared<v0::Constant>(element::i64, Shape{});
        auto split_lengths = std::make_shared<v0::Constant>(element::i64, Shape{2});
        auto var_split = std::make_shared<v1::VariadicSplit>(data, axis, split_lengths);

        auto div_const = v0::Constant::create(element::f32, Shape{1}, {1.4142});
        auto add_const = v0::Constant::create(element::f32, Shape{1}, {1.0});
        auto mul_const = v0::Constant::create(element::f32, Shape{1}, {0.5});

        auto div = std::make_shared<v1::Divide>(var_split->output(1), div_const);
        auto erf = std::make_shared<v0::Erf>(div);
        auto add = std::make_shared<v1::Add>(erf, add_const);
        auto mul_first = std::make_shared<v1::Multiply>(var_split->output(1), add);
        auto mul = std::make_shared<v1::Multiply>(mul_first, mul_const);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});

        manager.register_pass<ov::pass::GeluFusionWithErfTwo>();
    }
    {
        auto data = std::make_shared<v0::Parameter>(element::f32, PartialShape{-1, -1, 512});
        auto axis = std::make_shared<v0::Constant>(element::i64, Shape{});
        auto split_lengths = std::make_shared<v0::Constant>(element::i64, Shape{2});
        auto var_split = std::make_shared<v1::VariadicSplit>(data, axis, split_lengths);

        auto gelu = std::make_shared<v7::Gelu>(var_split->output(1));
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_equal_const_values) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_params_no_conversion) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_param = std::make_shared<v0::Parameter>(element::f32, Shape{1});
        auto pow = std::make_shared<v1::Power>(input, pow_param);
        auto mul_0_param = std::make_shared<v0::Parameter>(element::f32, Shape{1});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_param);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_param = std::make_shared<v0::Parameter>(element::f32, Shape{1});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_param);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_param = std::make_shared<v0::Parameter>(element::f32, Shape{1});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_param);

        auto mul_2_param = std::make_shared<v0::Parameter>(element::f32, Shape{1});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_param);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(
            OutputVector{mul_3},
            ParameterVector{input, pow_param, mul_0_param, mul_1_param, add_1_param, mul_2_param});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_pow_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f + 1.0e-8f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_pow_value_2) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f + 1.0e-8f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(input, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(add_1, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_wrong_pow_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{2.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_mul_0_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.04515f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_wrong_mul_0_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.4715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_mul_1_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.7980868f});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_wrong_mul_1_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(10.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_add_1_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant =
            std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f + 1.0e-8f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_wrong_add_1_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{2.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_mul_2_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant =
            std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f + 1.0e-8f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_wrong_mul_2_value) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto pow_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{3.0f});
        auto pow = std::make_shared<v1::Power>(input, pow_constant);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(pow, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);

        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);

        auto tanh = std::make_shared<v0::Tanh>(mul_1);

        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);

        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{5.0f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);

        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);

        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanh>();
    }
}

TEST_F(TransformationTestsF, FoldGeluOperation) {
    {
        auto param = std::make_shared<v0::Parameter>(element::f32, Shape{1006, 2, 100, 3, 4096});
        auto const1 = v0::Constant::create(element::f32, Shape{1, 1, 1}, std::vector<float>{0.044715f});

        auto mul1 = std::make_shared<v1::Multiply>(param, const1);
        auto mul2 = std::make_shared<v1::Multiply>(mul1, param);

        auto const2 = v0::Constant::create(element::f32, Shape{1, 1, 1}, std::vector<float>{1.0});
        auto add1 = std::make_shared<v1::Add>(const2, mul2);

        auto const3 = v0::Constant::create(element::f32,
                                           Shape{1, 1, 1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul3 = std::make_shared<v1::Multiply>(param, const3);

        auto mul4 = std::make_shared<v1::Multiply>(add1, mul3);
        auto tan = std::make_shared<v0::Tanh>(mul4);

        auto const4 = v0::Constant::create(element::f32, Shape{1, 1, 1}, std::vector<float>{1.0});
        auto add2 = std::make_shared<v1::Add>(tan, const4);

        auto const5 = v0::Constant::create(element::f32, Shape{1, 1, 1}, std::vector<float>{0.5});
        auto mul5 = std::make_shared<v1::Multiply>(param, const5);

        auto mul6 = std::make_shared<v1::Multiply>(add2, mul5);

        auto result = std::make_shared<v0::Result>(mul6);
        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{param});

        manager.register_pass<ov::pass::GeluFusionWithTanhNoPower>();
    }

    {
        auto param = std::make_shared<v0::Parameter>(element::f32, Shape{1006, 2, 100, 3, 4096});
        auto gelu = std::make_shared<v7::Gelu>(param, ov::op::GeluApproximationMode::TANH);
        auto result = std::make_shared<v0::Result>(gelu);
        model_ref = std::make_shared<Model>(OutputVector{result}, ParameterVector{param});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_no_pow2_value1) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto mul_in2 = std::make_shared<v1::Multiply>(input, input);
        auto mul_in3 = std::make_shared<v1::Multiply>(input, mul_in2);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(mul_in3, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);
        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);
        auto tanh = std::make_shared<v0::Tanh>(mul_1);
        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);
        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(add_1, mul_2_constant);
        auto mul_3 = std::make_shared<v1::Multiply>(input, mul_2);
        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanhNoPower2>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_no_pow2_value2) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto mul_in2 = std::make_shared<v1::Multiply>(input, input);
        auto mul_in3 = std::make_shared<v1::Multiply>(input, mul_in2);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(mul_in3, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);
        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);
        auto tanh = std::make_shared<v0::Tanh>(mul_1);
        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);
        auto mul_2_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_2 = std::make_shared<v1::Multiply>(input, mul_2_constant);
        auto mul_3 = std::make_shared<v1::Multiply>(add_1, mul_2);
        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanhNoPower2>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, GeluFusionTanhWithTanh_epsilon_no_pow2_value3) {
    {
        auto input = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto mul_in2 = std::make_shared<v1::Multiply>(input, input);
        auto mul_in3 = std::make_shared<v1::Multiply>(input, mul_in2);
        auto mul_0_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.044715f});
        auto mul_0 = std::make_shared<v1::Multiply>(mul_in3, mul_0_constant);
        auto add_0 = std::make_shared<v1::Add>(input, mul_0);
        auto mul_1_constant =
            std::make_shared<v0::Constant>(element::f32,
                                           Shape{1},
                                           std::vector<float>{static_cast<float>(std::sqrt(2.0 / M_PI))});
        auto mul_1 = std::make_shared<v1::Multiply>(add_0, mul_1_constant);
        auto tanh = std::make_shared<v0::Tanh>(mul_1);
        auto add_1_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{1.0f});
        auto add_1 = std::make_shared<v1::Add>(tanh, add_1_constant);
        auto mul_2 = std::make_shared<v1::Multiply>(input, add_1);
        auto mul_3_constant = std::make_shared<v0::Constant>(element::f32, Shape{1}, std::vector<float>{0.5f});
        auto mul_3 = std::make_shared<v1::Multiply>(mul_2, mul_3_constant);
        model = std::make_shared<Model>(OutputVector{mul_3}, ParameterVector{input});
        manager.register_pass<ov::pass::GeluFusionWithTanhNoPower2>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(element::f32, Shape{2, 2});
        auto gelu = std::make_shared<v7::Gelu>(data, op::GeluApproximationMode::TANH);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{data});
    }
}

namespace {
struct GeluBroadcastCase {
    const char* name;
    PartialShape input_shape;
    Shape constant_shape;
    bool should_fuse;
};

class GeluFusionBroadcastTests : public TransformationTestsF, public WithParamInterface<GeluBroadcastCase> {};

TEST_P(GeluFusionBroadcastTests, PreservesOutputShape) {
    const auto& param = GetParam();
    auto x = std::make_shared<v0::Parameter>(element::f32, param.input_shape);
    auto divisor = v0::Constant::create(element::f32, Shape{}, {M_SQRT2});
    auto erf = std::make_shared<v0::Erf>(std::make_shared<v1::Divide>(x, divisor));
    auto add = std::make_shared<v1::Add>(erf, v0::Constant::create(element::f32, param.constant_shape, {1.f}));
    auto half_x = std::make_shared<v1::Multiply>(x, v0::Constant::create(element::f32, Shape{}, {0.5f}));
    auto root = std::make_shared<v1::Multiply>(half_x, add);
    model = std::make_shared<Model>(OutputVector{root}, ParameterVector{x});
    manager.register_pass<ov::pass::GeluFusion>();

    if (param.should_fuse) {
        auto ref_input = std::make_shared<v0::Parameter>(element::f32, param.input_shape);
        auto gelu = std::make_shared<v7::Gelu>(ref_input, op::GeluApproximationMode::ERF);
        model_ref = std::make_shared<Model>(OutputVector{gelu}, ParameterVector{ref_input});
    }
}

INSTANTIATE_TEST_SUITE_P(Broadcast,
                         GeluFusionBroadcastTests,
                         Values(GeluBroadcastCase{"StaticShapePreserved", {1, 4}, {1, 1}, true},
                                GeluBroadcastCase{"DynamicDimPreserved", {-1}, {1}, true},
                                GeluBroadcastCase{"DynamicRankNonScalar", PartialShape::dynamic(), {1}, false},
                                GeluBroadcastCase{"DynamicRankAllScalars", PartialShape::dynamic(), {}, true}),
                         [](const TestParamInfo<GeluBroadcastCase>& info) {
                             return info.param.name;
                         });

class GeluFusionRankExpansion : public TransformationTestsF, public WithParamInterface<float> {
protected:
    void TearDown() override {
        std::vector<float> data{-1.f, -0.25f, 0.5f, 2.f};
        const TensorVector inputs{Tensor(element::f32, Shape{4}, data.data())};
        TensorVector expected(2), actual(2);
        ASSERT_TRUE(model->evaluate(expected, inputs));
        // Fold Sqrt before the fixture clones the reference graph for GeluFusion.
        ov::pass::ConstantFolding().run_on_model(model);
        TransformationTestsF::TearDown();

        EXPECT_EQ(model->get_output_shape(0), (Shape{1, 4}));
        ASSERT_TRUE(model->evaluate(actual, inputs));
        ASSERT_EQ(actual[1].get_shape(), Shape{4});
        for (size_t i = 0; i < data.size(); ++i) {
            EXPECT_EQ(actual[1].data<float>()[i], expected[1].data<float>()[i]);
        }
    }
};

TEST_P(GeluFusionRankExpansion, PreservesReductionAndResidual) {
    const auto constant = [](float value) {
        return v0::Constant::create(element::f32, value == GetParam() ? Shape{1, 1} : Shape{}, {value});
    };
    auto x = std::make_shared<v0::Parameter>(element::f32, Shape{4});
    auto divisor = std::make_shared<v0::Sqrt>(constant(2.f));
    auto erf = std::make_shared<v0::Erf>(std::make_shared<v1::Divide>(x, divisor));
    auto add = std::make_shared<v1::Add>(erf, constant(1.f));
    auto half_x = std::make_shared<v1::Multiply>(x, constant(0.5f));
    auto prefix = std::make_shared<v1::Multiply>(half_x, add);
    auto axis = v0::Constant::create(element::i64, Shape{1}, {0});
    auto sum = std::make_shared<v1::ReduceSum>(prefix, axis, false);
    auto residual = std::make_shared<v1::Add>(sum, x);
    model = std::make_shared<Model>(OutputVector{prefix, residual}, ParameterVector{x});
    manager.register_pass<ov::pass::GeluFusion>();
}

INSTANTIATE_TEST_SUITE_P(Broadcast,
                         GeluFusionRankExpansion,
                         Values(0.5f, 1.f, 2.f),
                         [](const TestParamInfo<float>& info) {
                             return info.param == 0.5f ? "Multiply" : info.param == 1.f ? "Add" : "Sqrt";
                         });
}  // namespace

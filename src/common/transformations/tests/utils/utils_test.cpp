// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/utils.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <queue>
#include <string>

#include "openvino/core/model.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/match_repeated_branches.hpp"

using namespace ov;

namespace op_util = ov::op::util;
namespace ov {
namespace op {
namespace util {

template <>
bool has_constant_value<bool>(const std::shared_ptr<Node>& node, const bool value, bool epsilon) {
    if (!node) {
        return false;
    }

    auto constant = ov::as_type_ptr<opset4::Constant>(node);
    if (!constant) {
        return false;
    }

    const bool is_scalar_or_single_elem = is_scalar(constant->get_shape()) || shape_size(constant->get_shape()) == 1;
    if (!is_scalar_or_single_elem) {
        return false;
    }

    const auto data = constant->cast_vector<bool>();
    if (data[0] != value) {
        return false;
    }

    return true;
}
}  // namespace util
}  // namespace op
}  // namespace ov

TEST(TransformationTests, HasConstantValueHelper) {
    auto float32_scalar = opset4::Constant::create(element::f32, Shape{}, {1.234f});
    ASSERT_TRUE(op_util::has_constant_value<float>(float32_scalar, 1.234f));
    ASSERT_TRUE(op_util::has_constant_value<float>(float32_scalar, 1.23f, 0.005f));
    ASSERT_FALSE(op_util::has_constant_value<float>(float32_scalar, 1.23f, 0.003f));

    auto float32_1D = opset4::Constant::create(element::f32, Shape{1}, {1.234f});
    ASSERT_TRUE(op_util::has_constant_value<float>(float32_scalar, 1.234f));

    auto int64_scalar = opset4::Constant::create(element::i64, Shape{}, {12});
    ASSERT_TRUE(op_util::has_constant_value<int64_t>(int64_scalar, 12));

    auto bool_scalar = opset4::Constant::create(element::boolean, Shape{}, {true});
    ASSERT_TRUE(op_util::has_constant_value<bool>(bool_scalar, true));

    ASSERT_FALSE(op_util::has_constant_value<int8_t>(nullptr, 0));

    auto float32_2D = opset4::Constant::create(element::f32, Shape{2}, {1.2f, 3.4f});
    ASSERT_FALSE(op_util::has_constant_value<float>(float32_2D, 1.2f));

    float32_scalar = opset4::Constant::create(element::f32, Shape{}, {1.234f});
    ASSERT_FALSE(op_util::has_constant_value<float>(float32_scalar, 1.235f));

    float32_1D = opset4::Constant::create(element::f32, Shape{1}, {1.234f});
    ASSERT_FALSE(op_util::has_constant_value<float>(float32_scalar, 1.235f));

    int64_scalar = opset4::Constant::create(element::i64, Shape{}, {12});
    ASSERT_FALSE(op_util::has_constant_value<int64_t>(int64_scalar, 13));
}

TEST(TransformationTests, HasOpWithTypeHelper) {
    auto param = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto model = std::make_shared<Model>(OutputVector{relu}, ParameterVector{param});

    EXPECT_TRUE(op_util::has_op_with_type<ov::op::v0::Relu>(model));
    EXPECT_FALSE(op_util::has_op_with_type<ov::op::v0::Sigmoid>(model));
    EXPECT_TRUE((op_util::has_op_with_type<ov::op::v0::Sigmoid, ov::op::v0::Relu>(model)));
    EXPECT_FALSE((op_util::has_op_with_type<ov::op::v0::Sigmoid, ov::op::v0::Tanh>(model)));
}

TEST(TransformationTests, MatchRepeatedBranchesCapturesEachBranch) {
    using namespace ov::pass::pattern;

    const auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2});
    const auto w0 = ov::op::v0::Constant::create(element::f32, Shape{2}, {1.f, 2.f});
    const auto w1 = ov::op::v0::Constant::create(element::f32, Shape{2}, {3.f, 4.f});
    const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
    const auto mul0 = std::make_shared<ov::op::v1::Multiply>(data, w0);
    const auto mul1 = std::make_shared<ov::op::v1::Multiply>(w1, data);
    const auto sum0 = std::make_shared<ov::op::v1::ReduceSum>(mul0, axis);
    const auto sum1 = std::make_shared<ov::op::v1::ReduceSum>(mul1, axis);
    const auto relu = std::make_shared<ov::op::v0::Relu>(data);

    const auto data_m = any_input();
    const auto weight_m = any_input();
    const auto mul_m = wrap_type<ov::op::v1::Multiply>({data_m, weight_m});
    const auto sum_m = wrap_type<ov::op::v1::ReduceSum>({mul_m, any_input()});

    const auto matches = match_repeated_branches(sum_m, data_m, data, {sum1, relu, sum0, sum1});
    ASSERT_EQ(matches.size(), 2);
    EXPECT_EQ(matches[0].at(sum_m), sum1->output(0));
    EXPECT_EQ(matches[0].at(weight_m), w1->output(0));
    EXPECT_EQ(matches[1].at(sum_m), sum0->output(0));
    EXPECT_EQ(matches[1].at(weight_m), w0->output(0));
}

TEST(TransformationTests, MatchRepeatedBranchesDistinguishesOutputPorts) {
    using namespace ov::pass::pattern;

    const auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{4});
    const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
    const auto split = std::make_shared<ov::op::v1::Split>(data, axis, 2);
    const auto w = ov::op::v0::Constant::create(element::f32, Shape{2}, {1.f, 2.f});
    const auto mul0 = std::make_shared<ov::op::v1::Multiply>(split->output(0), w);
    const auto mul1 = std::make_shared<ov::op::v1::Multiply>(split->output(1), w);

    const auto data_m = any_input();
    const auto mul_m = wrap_type<ov::op::v1::Multiply>({data_m, any_input()});
    const auto matches = match_repeated_branches(mul_m, data_m, split->output(1), {mul0, mul1});
    ASSERT_EQ(matches.size(), 1);
    EXPECT_EQ(matches[0].at(mul_m), mul1->output(0));
}

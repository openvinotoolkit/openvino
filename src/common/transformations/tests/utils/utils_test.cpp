// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/utils.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <queue>
#include <string>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/matcher_pass.hpp"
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

namespace {
struct RepeatedBranchesPassState {
    size_t callback_count = 0;
    std::vector<size_t> group_sizes;
};
}  // namespace

class RepeatedBranchesMatcherPass : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RepeatedBranchesMatcherPass");

    explicit RepeatedBranchesMatcherPass(const std::shared_ptr<RepeatedBranchesPassState>& state) {
        using namespace ov::pass::pattern;

        const auto data_m = any_input();
        const auto weight_m = wrap_const();
        const auto axis_m = any_input();
        const auto multiply_m = wrap_type<ov::op::v1::Multiply>({data_m, weight_m});
        const auto sum_m = wrap_type<ov::op::v1::ReduceSum>({multiply_m, axis_m});

        matcher_pass_callback callback = [=](Matcher& matcher) {
            ++state->callback_count;
            const auto matches = match_repeated_branches(matcher, sum_m, data_m);
            state->group_sizes.push_back(matches.size());
            if (matches.size() < 2) {
                return false;
            }

            for (const auto& match : matches) {
                const auto sum = match.at(sum_m).get_node_shared_ptr();
                const auto mean = std::make_shared<ov::op::v1::ReduceMean>(match.at(multiply_m), match.at(axis_m));
                ov::replace_node(sum, mean);
            }
            return true;
        };
        register_matcher(std::make_shared<Matcher>(sum_m, "RepeatedBranchesMatcherPass"), callback);
    }
};

TEST(TransformationTests, MatchRepeatedBranchesInMatcherPass) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2});
    const auto other = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2});
    const auto w0 = ov::op::v0::Constant::create(element::f32, Shape{2}, {1.f, 2.f});
    const auto w1 = ov::op::v0::Constant::create(element::f32, Shape{2}, {3.f, 4.f});
    const auto w2 = ov::op::v0::Constant::create(element::f32, Shape{2}, {5.f, 6.f});
    const auto w3 = ov::op::v0::Constant::create(element::f32, Shape{2}, {7.f, 8.f});
    const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
    const auto make_sum = [&](const Output<Node>& input, const std::shared_ptr<Node>& weight) {
        return std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(input, weight), axis);
    };
    const auto model = std::make_shared<Model>(OutputVector{make_sum(data, w0),
                                                            make_sum(data, w1),
                                                            make_sum(data, w2),
                                                            make_sum(other, w3),
                                                            std::make_shared<ov::op::v0::Relu>(data)},
                                               ParameterVector{data, other});

    auto state = std::make_shared<RepeatedBranchesPassState>();
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::GraphRewrite>()->add_matcher<RepeatedBranchesMatcherPass>(state);
    EXPECT_TRUE(manager.run_passes(model));

    EXPECT_EQ(state->callback_count, 2);
    ASSERT_EQ(state->group_sizes.size(), 2);
    std::sort(state->group_sizes.begin(), state->group_sizes.end());
    EXPECT_EQ(state->group_sizes[0], 1);
    EXPECT_EQ(state->group_sizes[1], 3);

    size_t reduce_sums = 0;
    size_t reduce_means = 0;
    for (const auto& node : model->get_ordered_ops()) {
        reduce_sums += ov::is_type<ov::op::v1::ReduceSum>(node);
        reduce_means += ov::is_type<ov::op::v1::ReduceMean>(node);
    }
    EXPECT_EQ(reduce_sums, 1);
    EXPECT_EQ(reduce_means, 3);
}

TEST(TransformationTests, MatchRepeatedBranchesDistinguishesOutputPorts) {
    using namespace ov::pass::pattern;

    const auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{4});
    const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
    const auto split = std::make_shared<ov::op::v1::Split>(data, axis, 2);
    const auto w = ov::op::v0::Constant::create(element::f32, Shape{2}, {1.f, 2.f});
    const auto mul0 = std::make_shared<ov::op::v1::Multiply>(split->output(0), w);
    const auto mul1 = std::make_shared<ov::op::v1::Multiply>(split->output(1), w);
    const auto data_m = wrap_type<ov::op::v1::Split>();
    const auto mul_m = wrap_type<ov::op::v1::Multiply>({data_m, any_input()});

    Matcher matcher0(mul_m, "MatchRepeatedBranchesPort0");
    ASSERT_TRUE(matcher0.match(mul0->output(0)));
    const auto matches0 = match_repeated_branches(matcher0, mul_m, data_m);
    ASSERT_EQ(matches0.size(), 1);
    EXPECT_EQ(matches0[0].at(mul_m), mul0->output(0));
    EXPECT_EQ(matches0[0].at(data_m), split->output(0));

    Matcher matcher1(mul_m, "MatchRepeatedBranchesPort1");
    ASSERT_TRUE(matcher1.match(mul1->output(0)));
    const auto matches1 = match_repeated_branches(matcher1, mul_m, data_m);
    ASSERT_EQ(matches1.size(), 1);
    EXPECT_EQ(matches1[0].at(mul_m), mul1->output(0));
    EXPECT_EQ(matches1[0].at(data_m), split->output(1));
}

TEST(TransformationTests, MatchRepeatedBranchesGroupsBySharedInput) {
    using namespace ov::pass::pattern;

    const auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2});
    const auto other = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{2});
    const auto w0 = ov::op::v0::Constant::create(element::f32, Shape{2}, {1.f, 2.f});
    const auto w1 = ov::op::v0::Constant::create(element::f32, Shape{2}, {3.f, 4.f});
    const auto w2 = ov::op::v0::Constant::create(element::f32, Shape{2}, {5.f, 6.f});
    const auto axis = ov::op::v0::Constant::create(element::i64, Shape{}, {0});
    const auto sum0 = std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(data, w0), axis);
    const auto sum1 = std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(w1, data), axis);
    const auto sum2 = std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(other, w2), axis);
    const auto model = std::make_shared<Model>(OutputVector{sum0, sum1, sum2}, ParameterVector{data, other});

    const auto data_m = any_input();
    const auto weight_m = wrap_const();
    const auto sum_m =
        wrap_type<ov::op::v1::ReduceSum>({wrap_type<ov::op::v1::Multiply>({data_m, weight_m}), any_input()});
    Matcher matcher(sum_m, "MatchRepeatedBranchesGroupsBySharedInput");
    ASSERT_TRUE(matcher.match(sum0->output(0)));

    const auto matches = match_repeated_branches(matcher, sum_m, data_m);
    ASSERT_EQ(matches.size(), 2);
    EXPECT_EQ(matches[0].at(sum_m), sum0->output(0));
    EXPECT_EQ(matches[1].at(sum_m), sum1->output(0));
    EXPECT_EQ(matches[0].at(data_m), data);
    EXPECT_EQ(matches[1].at(data_m), data);
    EXPECT_EQ(matches[0].at(weight_m), w0->output(0));
    EXPECT_EQ(matches[1].at(weight_m), w1->output(0));
}

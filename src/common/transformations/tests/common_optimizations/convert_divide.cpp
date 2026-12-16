// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_divide.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <queue>
#include <string>
#include <tuple>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/round.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov;
using namespace testing;

namespace op_util = ov::op::util;
TEST_F(TransformationTestsF, ConvertDivide) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{3, 1, 2});
        auto divide_constant = opset1::Constant::create(element::f32, Shape{1}, {1.5});
        auto divide = std::make_shared<opset1::Divide>(data, divide_constant);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});

        manager.register_pass<ov::pass::ConvertDivide>();
    }

    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{3, 1, 2});
        auto divide_constant = opset1::Constant::create(element::f32, Shape{1}, {1. / 1.5});
        auto mul = std::make_shared<opset1::Multiply>(data, divide_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideInverse) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{3, 1, 2});
        auto divide_constant = opset1::Constant::create(element::f32, Shape{1}, {1});
        auto divide = std::make_shared<opset1::Divide>(divide_constant, data);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});

        manager.register_pass<ov::pass::ConvertDivide>();
    }

    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{3, 1, 2});
        auto constant = opset1::Constant::create(element::f32, Shape{}, {-1.0});
        auto pow = std::make_shared<opset1::Power>(data, constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{pow}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideNegative) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::i32, Shape{3, 1, 2});
        auto divide_constant = opset1::Constant::create(element::i32, Shape{1}, {2});
        auto divide = std::make_shared<opset1::Divide>(data, divide_constant);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});

        manager.register_pass<ov::pass::ConvertDivide>();
    }

    {
        auto data = std::make_shared<opset1::Parameter>(element::i32, Shape{3, 1, 2});
        auto divide_constant = opset1::Constant::create(element::i32, Shape{1}, {2});
        auto divide = std::make_shared<opset1::Divide>(data, divide_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideWithConstantOverflowingReciprocal) {
    auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{2});
    // 1e-40 is a nonzero f32 denormal whose reciprocal overflows to infinity.
    auto divisor = opset1::Constant::create(element::f32, Shape{2}, {2.0f, 1e-40f});
    auto divide = std::make_shared<opset1::Divide>(data, divisor);
    model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});
    manager.register_pass<ov::pass::ConvertDivideWithConstant>();
}

TEST_F(TransformationTestsF, ConvertDivideScalar) {
    {
        auto data1 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto data2 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto divide = std::make_shared<opset1::Divide>(data1, data2);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data1, data2});

        OPENVINO_ASSERT(divide->get_output_partial_shape(0).rank().get_length() == 0);

        manager.register_pass<ov::pass::ConvertDivide>();
    }

    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto pow_input = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto pow = std::make_shared<opset1::Power>(pow_input, opset1::Constant::create(element::f32, Shape{}, {-1}));
        auto mul = std::make_shared<opset1::Multiply>(data, pow);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{data, pow_input});

        OPENVINO_ASSERT(mul->get_output_partial_shape(0).rank().get_length() == 0);
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideWithConstantPositive) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto divide_constant = opset1::Constant::create(element::f32, Shape{}, {1.5});
        auto divide = std::make_shared<opset1::Divide>(data, divide_constant);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data});
        manager.register_pass<ov::pass::ConvertDivideWithConstant>();
    }

    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto divide_constant = opset1::Constant::create(element::f32, Shape{}, {1. / 1.5});
        auto mul = std::make_shared<opset1::Multiply>(data, divide_constant);

        model_ref = std::make_shared<ov::Model>(OutputVector{mul}, ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideWithConstantNegative) {
    {
        auto data1 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto data2 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto divide = std::make_shared<opset1::Divide>(data1, data2);

        model = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data1, data2});
        manager.register_pass<ov::pass::ConvertDivideWithConstant>();
    }

    {
        auto data1 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto data2 = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        auto divide = std::make_shared<opset1::Divide>(data1, data2);

        model_ref = std::make_shared<ov::Model>(OutputVector{divide}, ParameterVector{data1, data2});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

namespace {

enum class SensitiveConsumer { Floor, Ceiling, Round, Convert, ConvertLike };
using SensitiveDivideParams = std::tuple<SensitiveConsumer, bool>;

class ConvertDivideSensitiveConsumer : public TransformationTestsF,
                                       public testing::WithParamInterface<SensitiveDivideParams> {};

TEST_P(ConvertDivideSensitiveConsumer, PreserveDivide) {
    const auto [consumer_kind, constant_divisor] = GetParam();
    auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{4});
    ParameterVector params{data};
    std::shared_ptr<Node> divisor;
    if (constant_divisor) {
        divisor = opset1::Constant::create(element::f32, Shape{}, {41.0f});
    } else {
        auto divisor_param = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        params.push_back(divisor_param);
        divisor = divisor_param;
    }

    auto divide = std::make_shared<opset1::Divide>(data, divisor);
    std::shared_ptr<Node> consumer;
    switch (consumer_kind) {
    case SensitiveConsumer::Floor:
        consumer = std::make_shared<op::v0::Floor>(divide);
        break;
    case SensitiveConsumer::Ceiling:
        consumer = std::make_shared<op::v0::Ceiling>(divide);
        break;
    case SensitiveConsumer::Round:
        consumer = std::make_shared<op::v5::Round>(divide, op::v5::Round::RoundMode::HALF_TO_EVEN);
        break;
    case SensitiveConsumer::Convert:
        consumer = std::make_shared<op::v0::Convert>(divide, element::i64);
        break;
    case SensitiveConsumer::ConvertLike:
        consumer = std::make_shared<op::v1::ConvertLike>(divide, opset1::Constant::create(element::i64, Shape{}, {0}));
        break;
    }

    model = std::make_shared<Model>(OutputVector{divide, consumer}, params);
    if (constant_divisor) {
        manager.register_pass<pass::ConvertDivideWithConstant>();
    } else {
        manager.register_pass<pass::ConvertDivide>();
    }
}

INSTANTIATE_TEST_SUITE_P(PrecisionSensitive,
                         ConvertDivideSensitiveConsumer,
                         testing::Combine(testing::Values(SensitiveConsumer::Floor,
                                                          SensitiveConsumer::Ceiling,
                                                          SensitiveConsumer::Round,
                                                          SensitiveConsumer::Convert,
                                                          SensitiveConsumer::ConvertLike),
                                          testing::Bool()),
                         [](const testing::TestParamInfo<SensitiveDivideParams>& info) {
                             std::string consumer_name;
                             switch (std::get<0>(info.param)) {
                             case SensitiveConsumer::Floor:
                                 consumer_name = "Floor";
                                 break;
                             case SensitiveConsumer::Ceiling:
                                 consumer_name = "Ceiling";
                                 break;
                             case SensitiveConsumer::Round:
                                 consumer_name = "Round";
                                 break;
                             case SensitiveConsumer::Convert:
                                 consumer_name = "Convert";
                                 break;
                             case SensitiveConsumer::ConvertLike:
                                 consumer_name = "ConvertLike";
                                 break;
                             }
                             return consumer_name + (std::get<1>(info.param) ? "_Constant" : "_Dynamic");
                         });

}  // namespace

using ComparisonDivideParams = std::tuple<bool, bool>;

class ConvertDivideComparisonConsumer : public TransformationTestsF,
                                        public testing::WithParamInterface<ComparisonDivideParams> {};

TEST_P(ConvertDivideComparisonConsumer, PreserveDivide) {
    const auto [constant_divisor, reverse_operands] = GetParam();
    auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{1});
    ParameterVector params{data};
    std::shared_ptr<Node> divisor;
    if (constant_divisor) {
        divisor = opset1::Constant::create(element::f32, Shape{}, {41.0f});
    } else {
        auto divisor_parameter = std::make_shared<opset1::Parameter>(element::f32, Shape{});
        params.push_back(divisor_parameter);
        divisor = divisor_parameter;
    }

    auto divide = std::make_shared<opset1::Divide>(data, divisor);
    auto one = opset1::Constant::create(element::f32, Shape{}, {1.0f});
    auto equal =
        reverse_operands ? std::make_shared<opset1::Equal>(one, divide) : std::make_shared<opset1::Equal>(divide, one);
    model = std::make_shared<Model>(OutputVector{equal}, params);
    if (constant_divisor) {
        manager.register_pass<pass::ConvertDivideWithConstant>();
    } else {
        manager.register_pass<pass::ConvertDivide>();
    }
}

INSTANTIATE_TEST_SUITE_P(ComparisonConsumers,
                         ConvertDivideComparisonConsumer,
                         testing::Combine(testing::Bool(), testing::Bool()),
                         [](const testing::TestParamInfo<ComparisonDivideParams>& info) {
                             return std::string(std::get<0>(info.param) ? "Constant" : "Dynamic") +
                                    (std::get<1>(info.param) ? "_Reversed" : "_Forward");
                         });

TEST_F(TransformationTestsF, ConvertDivideComparisonBoundary) {
    auto numerator = opset1::Constant::create(element::f32, Shape{}, {41.0f});
    auto divisor = opset1::Constant::create(element::f32, Shape{}, {41.0f});
    auto divide = std::make_shared<opset1::Divide>(numerator, divisor);
    auto one = opset1::Constant::create(element::f32, Shape{}, {1.0f});
    auto equal = std::make_shared<opset1::Equal>(divide, one);
    model = std::make_shared<Model>(OutputVector{equal}, ParameterVector{});
    manager.register_pass<pass::ConvertDivideWithConstant>();
    comparator.enable(FunctionsComparator::ACCURACY);
}

TEST_F(TransformationTestsF, ConvertDivideBeforeFloatingConversion) {
    auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{4});
    auto divisor = opset1::Constant::create(element::f32, Shape{}, {41.0f});
    auto divide = std::make_shared<opset1::Divide>(data, divisor);
    auto convert = std::make_shared<opset1::Convert>(divide, element::f64);
    model = std::make_shared<Model>(OutputVector{convert}, ParameterVector{data});
    manager.register_pass<pass::ConvertDivideWithConstant>();

    auto ref_data = std::make_shared<opset1::Parameter>(element::f32, Shape{4});
    auto reciprocal = opset1::Constant::create(element::f32, Shape{}, {1.0f / 41.0f});
    auto multiply = std::make_shared<opset1::Multiply>(ref_data, reciprocal);
    auto ref_convert = std::make_shared<opset1::Convert>(multiply, element::f64);
    model_ref = std::make_shared<Model>(OutputVector{ref_convert}, ParameterVector{ref_data});
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, ConvertDivideFP16ShapeOfSubgraphNegative) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::f16, Shape{1, 3, 22, 22});
        auto gather = op_util::node_to_get_shape_value_of_indices_from_shape_source(data, {2, 3});
        auto convert = std::make_shared<opset1::Convert>(gather, element::f16);
        auto divide_constant = opset1::Constant::create(element::f16, Shape{1}, {0.5});
        auto divide = std::make_shared<opset1::Divide>(convert, divide_constant);
        auto convert_after = std::make_shared<opset1::Convert>(divide, element::i32);

        opset1::Interpolate::Attributes interp_attr;
        interp_attr.antialias = false;
        interp_attr.axes = {2, 3};
        interp_attr.mode = "nearest";
        interp_attr.pads_begin = {0, 0, 0, 0};
        interp_attr.pads_end = {0, 0, 0, 0};

        auto interpolate = std::make_shared<opset1::Interpolate>(data, convert_after, interp_attr);

        model = std::make_shared<ov::Model>(OutputVector{interpolate}, ParameterVector{data});

        manager.register_pass<ov::pass::MarkDividesInShapeSubgraphs>();
        manager.register_pass<ov::pass::ConvertDivide>();
    }
}

TEST_F(TransformationTestsF, ConvertDivide_If) {
    {
        auto data1 = opset1::Constant::create(element::f16, Shape{1}, {5});
        auto data2 = opset1::Constant::create(element::f16, Shape{1}, {1});
        auto data = std::make_shared<opset1::Parameter>(element::f16, Shape{1, 3, 22, 22});
        auto divide = std::make_shared<opset8::Divide>(data, data2);
        auto convert_after = std::make_shared<opset1::Convert>(divide, element::i32);

        opset1::Interpolate::Attributes interp_attr;
        interp_attr.antialias = false;
        interp_attr.axes = {2, 3};
        interp_attr.mode = "nearest";
        interp_attr.pads_begin = {0, 0, 0, 0};
        interp_attr.pads_end = {0, 0, 0, 0};

        auto interpolate = std::make_shared<opset1::Interpolate>(data, convert_after, interp_attr);
        auto then_op_result = std::make_shared<opset1::Result>(interpolate);

        auto body_then_function = std::make_shared<ov::Model>(OutputVector{then_op_result}, ParameterVector{data});

        // create else body
        auto input_else = std::make_shared<ov::opset8::Parameter>(ov::element::f16, ov::Shape{1, 3, 22, 22});
        auto else_op_result = std::make_shared<opset1::Result>(input_else);
        auto body_else_function =
            std::make_shared<ov::Model>(ov::OutputVector{else_op_result}, ov::ParameterVector{input_else});

        // create main graph
        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f16, ov::Shape{1, 3, 22, 22});
        auto cond = std::make_shared<opset1::Constant>(element::boolean, Shape{1}, true);
        auto if_op = std::make_shared<ov::opset8::If>(cond);
        if_op->set_then_body(body_then_function);
        if_op->set_else_body(body_else_function);
        if_op->set_input(input, data, input_else);
        if_op->set_output(then_op_result, else_op_result);
        auto if_result = std::make_shared<opset1::Result>(if_op);

        model = std::make_shared<ov::Model>(OutputVector{if_result}, ParameterVector{input});

        manager.register_pass<ov::pass::MarkDividesInShapeSubgraphs>();
        auto decomp = manager.register_pass<pass::GraphRewrite>();
        decomp->add_matcher<ov::pass::ConvertDivide>();
    }
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ConvertDivideShapeSensitiveThroughIfOutput) {
    auto shape_input = opset1::Constant::create(element::f32, Shape{1}, {41.0f});
    auto divisor_then = opset1::Constant::create(element::f32, Shape{1}, {41.0f});
    auto divisor_else = opset1::Constant::create(element::f32, Shape{1}, {41.0f});

    auto then_parameter = std::make_shared<opset1::Parameter>(element::f32, Shape{1});
    auto then_divide = std::make_shared<opset1::Divide>(then_parameter, divisor_then);
    auto then_result = std::make_shared<opset1::Result>(then_divide);
    auto then_body = std::make_shared<Model>(OutputVector{then_result}, ParameterVector{then_parameter});

    auto else_parameter = std::make_shared<opset1::Parameter>(element::f32, Shape{1});
    auto else_divide = std::make_shared<opset1::Divide>(else_parameter, divisor_else);
    auto else_result = std::make_shared<opset1::Result>(else_divide);
    auto else_body = std::make_shared<Model>(OutputVector{else_result}, ParameterVector{else_parameter});

    auto condition = opset1::Constant::create(element::boolean, Shape{}, {true});
    auto if_op = std::make_shared<opset8::If>(condition);
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(shape_input, then_parameter, else_parameter);
    auto if_output = if_op->set_output(then_result, else_result);

    auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{1});
    auto shape = std::make_shared<opset1::Convert>(if_output, element::i64);
    auto reshape = std::make_shared<opset1::Reshape>(data, shape, false);
    model = std::make_shared<Model>(OutputVector{reshape}, ParameterVector{data});

    manager.register_pass<ov::pass::MarkDividesInShapeSubgraphs>();
    manager.register_pass<ov::pass::ConvertDivide>();
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::ACCURACY);
}

TEST_F(TransformationTestsF, ConvertDivideFP16ShapeOfSubgraphNegative2) {
    {
        // This test case checks that MarkDividesInShapeSubgraphs works correctly when Divide is included
        // into precision sensitive and non precision sensitive sub-graphs. So the potential problem here is
        // that MarkDividesInShapeSubgraphs could traverse graph first form "add" output so all nodes including
        // Divide will be marked as visited, but Divide and other nodes must also be visited again because of
        // precision sensitive Interpolate second input. And to handle this MarkDividesInShapeSubgraphs has
        // special visited set for precision sensitive nodes which needs to be tested as well. So in the worst case
        // we will traverse each node twice.
        auto data = std::make_shared<opset1::Parameter>(element::f16, Shape{1, 3, 22, 22});
        auto gather = op_util::node_to_get_shape_value_of_indices_from_shape_source(data, {2, 3});
        auto convert = std::make_shared<opset1::Convert>(gather, element::f16);
        auto divide_constant = opset1::Constant::create(element::f16, Shape{1}, {0.5});
        auto divide = std::make_shared<opset1::Divide>(convert, divide_constant);
        auto convert_after = std::make_shared<opset1::Convert>(divide, element::i32);

        auto data2 = std::make_shared<opset1::Parameter>(element::i32, Shape{2});
        auto add = std::make_shared<opset1::Add>(data2, convert_after);

        opset1::Interpolate::Attributes interp_attr;
        interp_attr.antialias = false;
        interp_attr.axes = {2, 3};
        interp_attr.mode = "nearest";
        interp_attr.pads_begin = {0, 0, 0, 0};
        interp_attr.pads_end = {0, 0, 0, 0};

        auto interpolate = std::make_shared<opset1::Interpolate>(data, convert_after, interp_attr);

        // "add" node specially set as a first output, so MarkDividesInShapeSubgraphs will start graph traversal from
        // it and after all nodes above are visited it will start traverse from "interpolate"
        model = std::make_shared<ov::Model>(OutputVector{add, interpolate}, ParameterVector{data, data2});

        manager.register_pass<ov::pass::MarkDividesInShapeSubgraphs>();
        manager.register_pass<ov::pass::ConvertDivide>();
    }
}

TEST_F(TransformationTestsF, ConvertDivideFP32ShapeOfSubgraphNegative) {
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, Shape{1, 3, 22, 22});
        auto gather = op_util::node_to_get_shape_value_of_indices_from_shape_source(data, {2, 3});
        auto convert = std::make_shared<opset1::Convert>(gather, element::f32);
        auto divide_constant = opset1::Constant::create(element::f32, Shape{1}, {0.5});
        auto divide = std::make_shared<opset1::Divide>(convert, divide_constant);
        auto convert_after = std::make_shared<opset1::Convert>(divide, element::i32);

        opset1::Interpolate::Attributes interp_attr;
        interp_attr.antialias = false;
        interp_attr.axes = {2, 3};
        interp_attr.mode = "nearest";
        interp_attr.pads_begin = {0, 0, 0, 0};
        interp_attr.pads_end = {0, 0, 0, 0};

        auto interpolate = std::make_shared<opset1::Interpolate>(data, convert_after, interp_attr);

        model = std::make_shared<ov::Model>(OutputVector{interpolate}, ParameterVector{data});

        manager.register_pass<ov::pass::MarkDividesInShapeSubgraphs>();
        manager.register_pass<ov::pass::ConvertDivide>();
    }
}

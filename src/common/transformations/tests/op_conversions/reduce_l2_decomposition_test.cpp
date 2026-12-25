// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/reduce_l2_decomposition.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"
using namespace ov;
using namespace testing;

TEST_F(TransformationTestsF, ReduceL2DecompositionTest) {
    {
        auto data = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto axes = std::make_shared<opset4::Parameter>(element::i32, Shape{1});
        auto reduce_l2 = std::make_shared<opset4::ReduceL2>(data, axes, true);

        model = std::make_shared<ov::Model>(OutputVector{reduce_l2}, ParameterVector{data, axes});
        manager.register_pass<ov::pass::ReduceL2Decomposition>();
    }

    {
        auto data = std::make_shared<opset4::Parameter>(element::f32, PartialShape::dynamic(1));
        auto axes = std::make_shared<opset4::Parameter>(element::i32, Shape{1});
        auto pow = std::make_shared<opset4::Power>(data, opset4::Constant::create(element::f32, Shape{}, {2.0}));
        auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes, true);
        auto sqrt = std::make_shared<opset4::Sqrt>(reduce_sum);

        model_ref = std::make_shared<ov::Model>(OutputVector{sqrt}, ParameterVector{data, axes});
    }
}

namespace {

// ReduceL2 of a {2, -1, 8} input over axis 1
std::shared_ptr<ov::Model> getModel(const element::Type& type) {
    auto data = std::make_shared<opset4::Parameter>(type, PartialShape{2, -1, 8});
    auto axes = opset4::Constant::create(element::i64, Shape{1}, {1});
    auto reduce_l2 = std::make_shared<opset4::ReduceL2>(data, axes, true);
    return std::make_shared<ov::Model>(OutputVector{reduce_l2}, ParameterVector{data});
}

// The decomposition of an integer input: computed in f32, rounded and converted back
std::shared_ptr<ov::Model> getModelRef(const element::Type& type) {
    auto data = std::make_shared<opset4::Parameter>(type, PartialShape{2, -1, 8});
    auto data_f32 = std::make_shared<opset4::Convert>(data, element::f32);
    auto pow = std::make_shared<opset4::Power>(data_f32, opset4::Constant::create(element::f32, Shape{}, {2.0}));
    auto axes = opset4::Constant::create(element::i64, Shape{1}, {1});
    auto reduce_sum = std::make_shared<opset4::ReduceSum>(pow, axes, true);
    auto sqrt = std::make_shared<opset4::Sqrt>(reduce_sum);
    auto round = std::make_shared<op::v5::Round>(sqrt, op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
    auto result = std::make_shared<opset4::Convert>(round, type);
    return std::make_shared<ov::Model>(OutputVector{result}, ParameterVector{data});
}

}  // namespace

class ReduceL2DecompositionIntegerTest : public TransformationTestsF, public WithParamInterface<element::Type> {
public:
    static std::string getTestCaseName(const TestParamInfo<element::Type>& info) {
        return info.param.get_type_name();
    }
};

// The squares and their sum can be out of the range of the integer type
TEST_P(ReduceL2DecompositionIntegerTest, ComputedInF32) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    model = getModel(GetParam());
    model_ref = getModelRef(GetParam());
    manager.register_pass<ov::pass::ReduceL2Decomposition>();
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ReduceL2DecompositionIntegerTest,
                         Values(element::u8, element::i8, element::i32, element::i64),
                         ReduceL2DecompositionIntegerTest::getTestCaseName);

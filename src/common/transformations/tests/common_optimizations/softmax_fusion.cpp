// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/softmax_fusion.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/opsets/opset6_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"
#include "transformations/common_optimizations/moc_transformations.hpp"
#include "transformations/init_node_info.hpp"

using namespace testing;
using namespace ov;

class SoftmaxFusionFixture : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {};
class SoftmaxFusionSimplePatternFixture : public ::testing::TestWithParam<std::tuple<int64_t>> {};

TEST_P(SoftmaxFusionFixture, SoftmaxFusion) {
    Shape shape{1, 1, 256};
    auto params = GetParam();
    auto reduce_max_axis_val = std::get<0>(params);
    auto reduce_sum_axis_val = std::get<1>(params);
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, shape);
        auto reduce_max_axis = opset6::Constant::create(element::i64, Shape{}, {reduce_max_axis_val});
        auto reduce_max = std::make_shared<opset6::ReduceMax>(data, reduce_max_axis);
        auto sub = std::make_shared<opset6::Subtract>(data, reduce_max);
        auto exp = std::make_shared<opset6::Exp>(sub);
        auto reduce_sum_axis = opset6::Constant::create(element::i64, Shape{}, {reduce_sum_axis_val});
        auto reduce_sum = std::make_shared<opset6::ReduceSum>(exp, reduce_sum_axis);
        auto div = std::make_shared<opset6::Divide>(exp, reduce_sum);
        f = std::make_shared<Model>(OutputVector{div}, ParameterVector{data});

        auto unh = std::make_shared<ov::pass::UniqueNamesHolder>();
        pass::Manager m;
        m.register_pass<ov::pass::InitUniqueNames>(unh);
        m.register_pass<ov::pass::InitNodeInfo>();
        m.register_pass<ov::pass::SoftmaxFusion>();
        m.register_pass<ov::pass::CheckUniqueNames>(unh);
        m.run_passes(f);
        OV_ASSERT_NO_THROW(check_rt_info(f));
    }
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, shape);
        if (reduce_max_axis_val < 0)
            reduce_max_axis_val += shape.size();
        auto softmax = std::make_shared<opset6::Softmax>(data, reduce_max_axis_val);
        f_ref = std::make_shared<Model>(OutputVector{softmax}, ParameterVector{data});
    }

    auto fc =
        FunctionsComparator::no_default().enable(FunctionsComparator::PRECISIONS).enable(FunctionsComparator::NODES);
    auto res = fc.compare(f, f_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

INSTANTIATE_TEST_SUITE_P(SoftmaxFusionTests,
                         SoftmaxFusionFixture,
                         ::testing::Values(std::make_tuple(1, 1),
                                           std::make_tuple(1, -2),
                                           std::make_tuple(-1, -1),
                                           std::make_tuple(-1, 2),
                                           std::make_tuple(2, -1),
                                           std::make_tuple(2, 2)));

TEST_P(SoftmaxFusionSimplePatternFixture, SoftmaxFusionSimplePatternTest) {
    Shape shape{1, 3, 256, 256};
    auto params = GetParam();
    auto reduce_axis_val = std::get<0>(params);
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, shape);
        auto exp = std::make_shared<opset6::Exp>(data);
        auto reduce_axis = opset6::Constant::create(element::i64, Shape{}, {reduce_axis_val});
        auto reduce_sum = std::make_shared<opset6::ReduceSum>(exp, reduce_axis, true);
        auto div = std::make_shared<opset6::Divide>(exp, reduce_sum);
        f = std::make_shared<Model>(OutputVector{div}, ParameterVector{data});

        auto unh = std::make_shared<ov::pass::UniqueNamesHolder>();
        pass::Manager m;
        m.register_pass<ov::pass::InitUniqueNames>(unh);
        m.register_pass<ov::pass::InitNodeInfo>();
        m.register_pass<ov::pass::SoftmaxFusion>();
        m.register_pass<ov::pass::CheckUniqueNames>(unh);
        m.run_passes(f);
        OV_ASSERT_NO_THROW(check_rt_info(f));
    }
    {
        auto data = std::make_shared<opset6::Parameter>(element::f32, shape);
        if (reduce_axis_val < 0)
            reduce_axis_val += shape.size();
        auto softmax = std::make_shared<opset6::Softmax>(data, reduce_axis_val);
        f_ref = std::make_shared<Model>(OutputVector{softmax}, ParameterVector{data});
    }

    auto fc =
        FunctionsComparator::no_default().enable(FunctionsComparator::PRECISIONS).enable(FunctionsComparator::NODES);
    auto res = fc.compare(f, f_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

INSTANTIATE_TEST_SUITE_P(SoftmaxFusionSimplePatternTests,
                         SoftmaxFusionSimplePatternFixture,
                         ::testing::Values(std::make_tuple(0),
                                           std::make_tuple(1),
                                           std::make_tuple(2),
                                           std::make_tuple(-1),
                                           std::make_tuple(-2)));

namespace {
using namespace ov::opset6;

std::shared_ptr<Node> make_guarded_max(const Output<Node>& data,
                                       const Output<Node>& axis,
                                       const Output<Node>& checked_axis,
                                       int64_t length,
                                       bool keep_dims) {
    auto maximum = std::make_shared<ReduceMax>(data, axis, keep_dims);
    auto zero = Constant::create(element::i64, Shape{}, {0});
    auto size = std::make_shared<op::v8::Gather>(std::make_shared<ShapeOf>(data), checked_axis, zero);
    auto check = std::make_shared<Equal>(size, Constant::create(element::i64, Shape{}, {length}));
    auto condition = std::make_shared<ReduceLogicalOr>(check, Constant::create(element::i64, Shape{1}, {0}));
    auto neg_inf = Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()});
    return std::make_shared<Select>(condition, neg_inf, maximum);
}

std::shared_ptr<Node> make_softmax_division(const Output<Node>& sub, const Output<Node>& axis) {
    auto exp = std::make_shared<Exp>(sub);
    auto sum = std::make_shared<ReduceSum>(exp, axis, true);
    return std::make_shared<Divide>(exp, sum);
}

struct GuardedMaxCase {
    const char* name;
    int64_t length;
    bool keep_dims;
    bool same_axis;
    bool remove_subtract;
};

class GuardedSoftmaxFusion : public TransformationTestsF, public WithParamInterface<GuardedMaxCase> {
public:
    static std::string getTestCaseName(const TestParamInfo<GuardedMaxCase>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
        model = getModel(GetParam());
        model_ref = getModelRef(GetParam());
        manager.register_pass<pass::SoftmaxFusion>();
    }

private:
    static std::shared_ptr<Model> getModel(const GuardedMaxCase& p) {
        auto data = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(2));
        auto axis = Constant::create(element::i64, Shape{1}, {-1});
        auto checked_axis = p.same_axis ? axis : Constant::create(element::i64, Shape{1}, {0});
        auto guard = make_guarded_max(data, axis, checked_axis, p.length, p.keep_dims);
        auto div = make_softmax_division(std::make_shared<Subtract>(data, guard), axis);
        return std::make_shared<Model>(OutputVector{div, guard}, ParameterVector{data});
    }

    static std::shared_ptr<Model> getModelRef(const GuardedMaxCase& p) {
        auto data = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(2));
        auto axis = Constant::create(element::i64, Shape{1}, {-1});
        auto checked_axis = p.same_axis ? axis : Constant::create(element::i64, Shape{1}, {0});
        auto guard = make_guarded_max(data, axis, checked_axis, p.length, p.keep_dims);
        Output<Node> input = data;
        if (!p.remove_subtract)
            input = std::make_shared<Subtract>(data, guard);
        auto softmax = std::make_shared<Softmax>(input, 1);
        return std::make_shared<Model>(OutputVector{softmax, guard}, ParameterVector{data});
    }
};

TEST_P(GuardedSoftmaxFusion, PreserveSecondConsumer) {}

INSTANTIATE_TEST_SUITE_P(SoftmaxFusion,
                         GuardedSoftmaxFusion,
                         Values(GuardedMaxCase{"EmptyAxis", 0, true, true, true},
                                GuardedMaxCase{"NonzeroComparison", 1, true, true, false},
                                GuardedMaxCase{"DroppedDimension", 0, false, true, false},
                                GuardedMaxCase{"DifferentAxis", 0, true, false, false}),
                         GuardedSoftmaxFusion::getTestCaseName);

TEST_F(TransformationTestsF, SoftmaxFusion_RankOneGuardAfterShapeSimplification) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    auto data = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(1));
    auto axis = Constant::create(element::i64, Shape{1}, {0});
    auto guard = make_guarded_max(data, axis, axis, 0, true);
    auto div = make_softmax_division(std::make_shared<Subtract>(data, guard), axis);
    model = std::make_shared<Model>(OutputVector{div}, ParameterVector{data});
    manager.register_pass<pass::MOCTransformations>(true);

    auto ref_data = std::make_shared<Parameter>(element::f32, PartialShape::dynamic(1));
    auto softmax = std::make_shared<Softmax>(ref_data, 0);
    model_ref = std::make_shared<Model>(OutputVector{softmax}, ParameterVector{ref_data});
}
}  // namespace

class NegativeSoftmaxFusionFixture
    : public ::testing::TestWithParam<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> {};

TEST_P(NegativeSoftmaxFusionFixture, NegativeSoftmaxFusion) {
    // ReduceMax arguments do not match conditions, therefore these nodes
    // are not included into final SoftMax node
    Shape shape{1, 1, 256};
    auto params = GetParam();
    auto reduce_max_axes_val = std::get<0>(params);
    auto reduce_sum_axes_val = std::get<1>(params);
    std::shared_ptr<Model> f(nullptr);

    auto data = std::make_shared<opset6::Parameter>(element::f32, shape);
    auto reduce_max_axes =
        opset6::Constant::create(element::i64, Shape{reduce_max_axes_val.size()}, reduce_max_axes_val);
    auto reduce_max = std::make_shared<opset6::ReduceMax>(data, reduce_max_axes);
    auto sub = std::make_shared<opset6::Subtract>(data, reduce_max);
    auto exp = std::make_shared<opset6::Exp>(sub);
    auto reduce_sum_axes =
        opset6::Constant::create(element::i64, Shape{reduce_sum_axes_val.size()}, reduce_sum_axes_val);
    auto reduce_sum = std::make_shared<opset6::ReduceSum>(exp, reduce_sum_axes);
    auto div = std::make_shared<opset6::Divide>(exp, reduce_sum);
    f = std::make_shared<Model>(OutputVector{div}, ParameterVector{data});

    auto unh = std::make_shared<ov::pass::UniqueNamesHolder>();
    pass::Manager m;
    m.register_pass<ov::pass::InitUniqueNames>(unh);
    m.register_pass<ov::pass::InitNodeInfo>();
    m.register_pass<ov::pass::SoftmaxFusion>();
    m.register_pass<ov::pass::CheckUniqueNames>(unh);
    m.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_EQ(count_ops_of_type<opset6::ReduceMax>(f), 1);
    ASSERT_EQ(count_ops_of_type<opset6::Subtract>(f), 1);
}

INSTANTIATE_TEST_SUITE_P(NegativeSoftmaxFusionTests,
                         NegativeSoftmaxFusionFixture,
                         ::testing::ValuesIn(std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>>{
                             std::make_tuple<std::vector<int64_t>, std::vector<int64_t>>({2}, {1}),
                             std::make_tuple<std::vector<int64_t>, std::vector<int64_t>>({1}, {-1}),
                             std::make_tuple<std::vector<int64_t>, std::vector<int64_t>>({0, 1}, {0, 1})}));

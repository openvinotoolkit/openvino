// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/arm/pass/decompose_reduce_l2_f16.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"

using namespace ov::intel_cpu;

namespace {

std::shared_ptr<ov::Model> make_reduce_l2(ov::element::Type type, bool keep_dims) {
    auto data = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{2, -1, 8});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto reduce = std::make_shared<ov::op::v4::ReduceL2>(data, axes, keep_dims);
    return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{data});
}

}  // namespace

class DecomposeReduceL2F16Test : public TransformationTestsF {
public:
    DecomposeReduceL2F16Test() {
        // the exponent of the square and the keep_dims of the sum
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<DecomposeReduceL2F16>();
    }
};

class DecomposeReduceL2F16KeepDimsTest : public DecomposeReduceL2F16Test, public testing::WithParamInterface<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& info) {
        return info.param ? "KeepDims" : "DropDims";
    }
};

// f16: the input is converted to f32 first, so the squares, their sum and its square root are computed in f32
TEST_P(DecomposeReduceL2F16KeepDimsTest, F16SquareSumAndSqrtInF32) {
    const bool keep_dims = GetParam();
    model = make_reduce_l2(ov::element::f16, keep_dims);

    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 8});
    auto data_f32 = std::make_shared<ov::op::v0::Convert>(data, ov::element::f32);
    auto square =
        std::make_shared<ov::op::v1::Power>(data_f32,
                                            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0F}));
    auto sum =
        std::make_shared<ov::op::v1::ReduceSum>(square,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                keep_dims);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(sum);
    auto result = std::make_shared<ov::op::v0::Convert>(sqrt, ov::element::f16);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
}

// f32 does not overflow before the square root: left to ReduceL2Decomposition (which runs before)
TEST_P(DecomposeReduceL2F16KeepDimsTest, F32Unchanged) {
    model = make_reduce_l2(ov::element::f32, GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DecomposeReduceL2F16KeepDimsTest,
                         testing::Values(true, false),
                         DecomposeReduceL2F16KeepDimsTest::getTestCaseName);

// The transformation callback rejects the ReduceL2: the model is unchanged
TEST_F(DecomposeReduceL2F16Test, SkippedByCallback) {
    model = make_reduce_l2(ov::element::f16, true);
    manager.get_pass_config()->set_callback<DecomposeReduceL2F16>([](const std::shared_ptr<const ov::Node>&) {
        return true;
    });
}

// The comparator does not check the runtime info of Constants: the exponent of the square is checked after the
// comparison.
class DecomposeReduceL2F16RuntimeInfoTest : public DecomposeReduceL2F16Test {
public:
    void TearDown() override {
        DecomposeReduceL2F16Test::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        for (const auto& node : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v1::Power>(node)) {
                const auto& exponent_info = node->get_input_node_ptr(1)->get_rt_info();
                EXPECT_TRUE(exponent_info.count("from_reduce_l2"));
                EXPECT_TRUE(exponent_info.count("from_axes"));
                return;
            }
        }
        FAIL() << "no Power in the decomposed model";
    }
};

// Every node created by the decomposition, the exponent Constant included, gets the runtime info of the ReduceL2 and of
// its constant axes
TEST_F(DecomposeReduceL2F16RuntimeInfoTest, CopiesRuntimeInfo) {
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 8});
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        axes->get_rt_info()["from_axes"] = std::string("axes");
        auto reduce = std::make_shared<ov::op::v4::ReduceL2>(data, axes, true);
        reduce->get_rt_info()["from_reduce_l2"] = std::string("reduce_l2");
        model = std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{data});
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 8});
        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        axes->get_rt_info()["from_axes"] = std::string("axes");
        auto data_f32 = std::make_shared<ov::op::v0::Convert>(data, ov::element::f32);
        auto exponent = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0F});
        auto square = std::make_shared<ov::op::v1::Power>(data_f32, exponent);
        auto sum = std::make_shared<ov::op::v1::ReduceSum>(square, axes, true);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(sum);
        auto result = std::make_shared<ov::op::v0::Convert>(sqrt, ov::element::f16);
        for (const auto& node : ov::NodeVector{data_f32, exponent, square, sum, sqrt, result}) {
            node->get_rt_info()["from_reduce_l2"] = std::string("reduce_l2");
            node->get_rt_info()["from_axes"] = std::string("axes");
        }
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
}

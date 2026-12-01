// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/arm/pass/decompose_reduce_l2_f16.hpp"

#include <gtest/gtest.h>

#include <memory>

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

class DecomposeReduceL2F16Test : public TransformationTestsF, public testing::WithParamInterface<bool> {
public:
    DecomposeReduceL2F16Test() {
        // the exponent of the square and the keep_dims of the sum
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

// f16: the sum of squares and its square root are computed in f32
TEST_P(DecomposeReduceL2F16Test, F16SumAndSqrtInF32) {
    const bool keep_dims = GetParam();
    model = make_reduce_l2(ov::element::f16, keep_dims);
    manager.register_pass<DecomposeReduceL2F16>();

    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 8});
    auto square =
        std::make_shared<ov::op::v1::Power>(data, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0F}));
    auto square_f32 = std::make_shared<ov::op::v0::Convert>(square, ov::element::f32);
    auto sum =
        std::make_shared<ov::op::v1::ReduceSum>(square_f32,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                keep_dims);
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(sum);
    auto result = std::make_shared<ov::op::v0::Convert>(sqrt, ov::element::f16);
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
}

// f32 does not overflow before the square root: left to ReduceL2Decomposition
TEST_P(DecomposeReduceL2F16Test, F32Unchanged) {
    model = make_reduce_l2(ov::element::f32, GetParam());
    manager.register_pass<DecomposeReduceL2F16>();
}

INSTANTIATE_TEST_SUITE_P(TransformationTests, DecomposeReduceL2F16Test, testing::Values(true, false));

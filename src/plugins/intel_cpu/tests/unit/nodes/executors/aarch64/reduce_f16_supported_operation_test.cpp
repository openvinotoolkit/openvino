// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nodes/executors/aarch64/reduce_f16.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_l1.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"

namespace {

enum class ReduceType : uint8_t { Sum, Mean, Prod, L1, L2, Max };

struct SupportedOperationCase {
    std::string name;
    ReduceType type;
    ov::PartialShape shape;
    std::vector<int64_t> axes;
    bool keepDims;
    bool expected;
    ov::element::Type precision = ov::element::f16;
};

std::shared_ptr<ov::Node> makeReduce(ReduceType type,
                                     const ov::Output<ov::Node>& data,
                                     const ov::Output<ov::Node>& axes,
                                     bool keepDims) {
    switch (type) {
    case ReduceType::Sum:
        return std::make_shared<ov::op::v1::ReduceSum>(data, axes, keepDims);
    case ReduceType::Mean:
        return std::make_shared<ov::op::v1::ReduceMean>(data, axes, keepDims);
    case ReduceType::Prod:
        return std::make_shared<ov::op::v1::ReduceProd>(data, axes, keepDims);
    case ReduceType::L1:
        return std::make_shared<ov::op::v4::ReduceL1>(data, axes, keepDims);
    case ReduceType::L2:
        return std::make_shared<ov::op::v4::ReduceL2>(data, axes, keepDims);
    case ReduceType::Max:
    default:
        return std::make_shared<ov::op::v1::ReduceMax>(data, axes, keepDims);
    }
}

class ReduceF16SupportedOperationTest : public testing::TestWithParam<SupportedOperationCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SupportedOperationCase>& info) {
        return info.param.name;
    }
};

// The Reduce node offers the f16 executor the planar (ncsp) and channels-last (nspc) layouts: the reduction is kept
// whole only when the reduced axes are one run in memory in both, for the upper bounds of the dims.
TEST_P(ReduceF16SupportedOperationTest, MatchesExecutorInEveryLayout) {
#if !defined(OV_CPU_WITH_ACL)
    GTEST_SKIP() << "the Reduce node creates its executors only with ACL";
#endif
    const auto& c = GetParam();
    const auto data = std::make_shared<ov::op::v0::Parameter>(c.precision, c.shape);
    const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{c.axes.size()}, c.axes);
    EXPECT_EQ(ov::intel_cpu::isReduceF16SupportedOperation(makeReduce(c.type, data, axes, c.keepDims)), c.expected);
}

const ov::Dimension bounded(1, 8);

INSTANTIATE_TEST_SUITE_P(
    smoke_ReduceF16SupportedOperation,
    ReduceF16SupportedOperationTest,
    testing::Values(
        // rank 2: the channels-last layout is the planar one; without keep_dims the output is a scalar
        SupportedOperationCase{"Rank2_01_KeepDims", ReduceType::Sum, {8, 16}, {0, 1}, true, true},
        SupportedOperationCase{"Rank2_01_DropDims", ReduceType::Sum, {8, 16}, {0, 1}, false, true},
        SupportedOperationCase{"Rank2_1", ReduceType::Prod, {8, 16}, {1}, true, true},
        // rank 3: nspc is N, W, C in memory
        SupportedOperationCase{"Rank3_12", ReduceType::L2, {2, 3, 4}, {1, 2}, true, true},
        // rank 4: H, W adjacent in both; C, H, W adjacent in both (W, C in nspc)
        SupportedOperationCase{"Rank4_23", ReduceType::Sum, {2, 3, 4, 5}, {2, 3}, true, true},
        SupportedOperationCase{"Rank4_23_DropDims", ReduceType::Sum, {2, 3, 4, 5}, {2, 3}, false, true},
        SupportedOperationCase{"Rank4_123", ReduceType::Prod, {2, 3, 4, 5}, {1, 2, 3}, true, true},
        SupportedOperationCase{"Rank4_NegativeAxes", ReduceType::L2, {2, 3, 4, 5}, {-2, -1}, true, true},
        SupportedOperationCase{"Rank4_SingleAxis", ReduceType::L2, {2, 3, 4, 5}, {1}, true, true},
        // C, H adjacent in ncsp only (nspc: H, W, C)
        SupportedOperationCase{"Rank4_12", ReduceType::Sum, {2, 3, 4, 5}, {1, 2}, true, false},
        // N, C adjacent in ncsp only (nspc: N, H, W, C)
        SupportedOperationCase{"Rank4_01", ReduceType::Sum, {2, 3, 4, 5}, {0, 1}, true, false},
        // C, W adjacent in nspc only (ncsp: C, H, W)
        SupportedOperationCase{"Rank4_13", ReduceType::L2, {2, 3, 4, 5}, {1, 3}, true, false},
        // N, W adjacent in neither
        SupportedOperationCase{"Rank4_03", ReduceType::Prod, {2, 3, 4, 5}, {0, 3}, true, false},
        // an axis of size 1 takes no room: C, W adjacent in both when H is 1
        SupportedOperationCase{"Rank4_13_SizeOneBetween", ReduceType::L2, {2, 3, 1, 5}, {1, 3}, true, true},
        // dynamic dims: their upper bounds (none: Shape::UNDEFINED_DIM) are not 1
        SupportedOperationCase{"Unbounded_23", ReduceType::L2, ov::PartialShape::dynamic(4), {2, 3}, true, true},
        SupportedOperationCase{"Unbounded_12", ReduceType::L2, ov::PartialShape::dynamic(4), {1, 2}, true, false},
        SupportedOperationCase{"Bounded_23", ReduceType::Sum, {2, 3, bounded, 5}, {2, 3}, true, true},
        SupportedOperationCase{"Bounded_13", ReduceType::Sum, {2, 3, bounded, 5}, {1, 3}, true, false},
        // every algorithm of the f16 executor
        SupportedOperationCase{"Mean_23", ReduceType::Mean, {2, 3, 4, 5}, {2, 3}, true, true},
        SupportedOperationCase{"L1_23", ReduceType::L1, {2, 3, 4, 5}, {2, 3}, true, true},
        // not taken by the f16 executor
        SupportedOperationCase{"Max_23", ReduceType::Max, {2, 3, 4, 5}, {2, 3}, true, false},
        SupportedOperationCase{"F32_23", ReduceType::Sum, {2, 3, 4, 5}, {2, 3}, true, false, ov::element::f32},
        // a static empty input runs on the reference implementation
        SupportedOperationCase{"Empty_23", ReduceType::Sum, {2, 0, 4, 5}, {2, 3}, true, false},
        SupportedOperationCase{"DynamicRank", ReduceType::Sum, ov::PartialShape::dynamic(), {0}, true, false}),
    ReduceF16SupportedOperationTest::getTestCaseName);

// The Reduce node needs constant axes
TEST(ReduceF16SupportedOperationAxesTest, NonConstantAxes) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, 3, 4, 5});
    const auto axes = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{2});
    EXPECT_FALSE(
        ov::intel_cpu::isReduceF16SupportedOperation(std::make_shared<ov::op::v1::ReduceSum>(data, axes, true)));
}

}  // namespace

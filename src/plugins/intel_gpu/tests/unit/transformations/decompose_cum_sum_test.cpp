// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <openvino/core/model.hpp>
#include <plugin/transformations/decompose_cum_sum.hpp>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

constexpr int64_t block_size = 4;

class DecomposeCumSumTests : public TransformationTestsF {
public:
    DecomposeCumSumTests() {
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<DecomposeCumSum>(block_size);
    }
};

std::shared_ptr<ov::Model> build_cum_sum_model(const ov::element::Type& element_type,
                                               const ov::PartialShape& input_shape,
                                               int64_t axis = 0) {
    auto input = std::make_shared<ov::op::v0::Parameter>(element_type, input_shape);
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    auto cum_sum = std::make_shared<ov::op::v0::CumSum>(input, axis_const);
    return std::make_shared<ov::Model>(ov::OutputVector{cum_sum}, ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> build_1d_dynamic_clamped_ref() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    auto zero_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 0);
    auto one_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
    auto block_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, block_size);

    auto orig_shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
    auto nonzero_axis_len = std::make_shared<ov::op::v1::Maximum>(orig_shape, one_1d);
    auto effective_block = std::make_shared<ov::op::v1::Minimum>(nonzero_axis_len, block_1d);

    auto neg_len = std::make_shared<ov::op::v0::Negative>(orig_shape);
    auto pad_len = std::make_shared<ov::op::v1::FloorMod>(neg_len, effective_block);
    auto padded_len = std::make_shared<ov::op::v1::Add>(orig_shape, pad_len);
    auto num_blocks = std::make_shared<ov::op::v1::Divide>(padded_len, effective_block, true);

    auto pads_begin = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 0);
    auto pad_value = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
    auto padded_input =
        std::make_shared<ov::op::v1::Pad>(input, pads_begin, pad_len, pad_value, ov::op::PadMode::CONSTANT);

    auto blocks_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{num_blocks, effective_block}, 0);
    auto blocks = std::make_shared<ov::op::v1::Reshape>(padded_input, blocks_shape, false);

    auto in_block_axis_scalar = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 1);
    auto in_block_axis_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
    auto block_axis_scalar = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);

    auto in_block = std::make_shared<ov::op::v0::CumSum>(blocks, in_block_axis_scalar, false, false);
    auto edge_start = std::make_shared<ov::op::v1::Subtract>(effective_block, one_1d);
    auto block_total =
        std::make_shared<ov::op::v8::Slice>(in_block, edge_start, effective_block, one_1d, in_block_axis_1d);

    auto block_offset = std::make_shared<ov::op::v0::CumSum>(block_total, block_axis_scalar, true, false);
    auto block_sums = std::make_shared<ov::op::v1::Add>(in_block, block_offset);
    auto unblocked = std::make_shared<ov::op::v1::Reshape>(block_sums, padded_len, false);

    auto work_axis_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 0);
    auto output_node = std::make_shared<ov::op::v8::Slice>(unblocked, zero_1d, orig_shape, one_1d, work_axis_1d);

    return std::make_shared<ov::Model>(ov::OutputVector{output_node}, ov::ParameterVector{input});
}

}  // namespace

TEST_F(DecomposeCumSumTests, UnboundedDynamicClampsEffectiveBlock) {
    model = build_cum_sum_model(ov::element::i64, ov::PartialShape{-1});
    model_ref = build_1d_dynamic_clamped_ref();
}

TEST_F(DecomposeCumSumTests, RepeatedPassIsIdempotent) {
    model = build_cum_sum_model(ov::element::i64, ov::PartialShape{-1});
    manager.register_pass<DecomposeCumSum>(block_size);
    model_ref = build_1d_dynamic_clamped_ref();
}

TEST_F(DecomposeCumSumTests, Static2DLastAxisExclusiveReverseUsesStaticBlock) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2, 10});
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {-1});
        auto cum_sum = std::make_shared<ov::op::v0::CumSum>(input, axis, true, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{cum_sum}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2, 10});
        auto zero_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 0);
        auto one_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
        auto block_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, block_size);

        auto orig_shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        auto axis_idx = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
        auto zero_scalar = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto axis_len = std::make_shared<ov::op::v8::Gather>(orig_shape, axis_idx, zero_scalar);

        auto axis_end = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
        auto outer_dim = std::make_shared<ov::op::v8::Slice>(orig_shape, zero_1d, axis_end, one_1d);

        auto neg_len = std::make_shared<ov::op::v0::Negative>(axis_len);
        auto pad_len = std::make_shared<ov::op::v1::FloorMod>(neg_len, block_1d);
        auto padded_len = std::make_shared<ov::op::v1::Add>(axis_len, pad_len);
        auto num_blocks = std::make_shared<ov::op::v1::Divide>(padded_len, block_1d, true);

        auto pads_begin = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, 0);
        auto pads_end = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{zero_1d, pad_len}, 0);
        auto pad_value = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto padded_input =
            std::make_shared<ov::op::v1::Pad>(input, pads_begin, pads_end, pad_value, ov::op::PadMode::CONSTANT);

        auto blocks_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{outer_dim, num_blocks, block_1d}, 0);
        auto blocks = std::make_shared<ov::op::v1::Reshape>(padded_input, blocks_shape, false);

        auto in_block_axis_scalar = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 2);
        auto in_block_axis_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 2);
        auto block_axis_scalar = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 1);

        auto in_block = std::make_shared<ov::op::v0::CumSum>(blocks, in_block_axis_scalar, true, true);
        auto edge_sum = std::make_shared<ov::op::v8::Slice>(in_block, zero_1d, one_1d, one_1d, in_block_axis_1d);
        auto edge_val = std::make_shared<ov::op::v8::Slice>(blocks, zero_1d, one_1d, one_1d, in_block_axis_1d);
        auto block_total = std::make_shared<ov::op::v1::Add>(edge_sum, edge_val);

        auto block_offset = std::make_shared<ov::op::v0::CumSum>(block_total, block_axis_scalar, true, true);
        auto block_sums = std::make_shared<ov::op::v1::Add>(in_block, block_offset);
        auto unblocked_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{outer_dim, padded_len}, 0);
        auto unblocked = std::make_shared<ov::op::v1::Reshape>(block_sums, unblocked_shape, false);

        auto work_axis_1d = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
        auto output_node = std::make_shared<ov::op::v8::Slice>(unblocked, zero_1d, axis_len, one_1d, work_axis_1d);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{output_node}, ov::ParameterVector{input});
    }
}

using NoopParams = std::tuple<std::string,        // test case name
                              ov::element::Type,  // input precision
                              ov::PartialShape,   // input shape
                              int64_t>;           // axis

class DecomposeCumSumNoopTests : public DecomposeCumSumTests, public WithParamInterface<NoopParams> {
public:
    static std::string getTestCaseName(const TestParamInfo<NoopParams>& info) {
        return std::get<0>(info.param);
    }

protected:
    void SetUp() override {
        DecomposeCumSumTests::SetUp();
        const auto& [name, element_type, input_shape, axis] = GetParam();
        model = build_cum_sum_model(element_type, input_shape, axis);
    }
};

TEST_P(DecomposeCumSumNoopTests, CompareWithRef) {}

INSTANTIATE_TEST_SUITE_P(
    DecomposeCumSum,
    DecomposeCumSumNoopTests,
    Values(NoopParams{"FloatInput", ov::element::f32, ov::PartialShape{16}, 0},
           NoopParams{"UnsupportedInt8Input", ov::element::i8, ov::PartialShape{16}, 0},
           NoopParams{"StaticAxisWithinBlock", ov::element::i64, ov::PartialShape{block_size}, 0},
           NoopParams{"BoundedDynamicWithinBlock", ov::element::i32, ov::PartialShape{ov::Dimension(1, block_size)}, 0},
           NoopParams{"StaticZeroDim", ov::element::i64, ov::PartialShape{0, 16}, 1},
           NoopParams{"RankAbove6", ov::element::i32, ov::PartialShape{1, 1, 1, 1, 1, 1, 16}, 6},
           NoopParams{"DynamicRank", ov::element::i32, ov::PartialShape::dynamic(), 0}),
    DecomposeCumSumNoopTests::getTestCaseName);

TEST_F(DecomposeCumSumTests, ConstantInputIsNoop) {
    std::vector<int64_t> values(16, 1);
    auto const_input = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{16}, values);
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto cum_sum = std::make_shared<ov::op::v0::CumSum>(const_input, axis_const);
    auto other_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{16});
    auto sum_node = std::make_shared<ov::op::v1::Add>(cum_sum, other_param);

    model = std::make_shared<ov::Model>(ov::OutputVector{sum_node}, ov::ParameterVector{other_param});
}

TEST_F(DecomposeCumSumTests, NonConstantAxisIsNoop) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    auto axis = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{});
    auto cum_sum = std::make_shared<ov::op::v0::CumSum>(input, axis);

    model = std::make_shared<ov::Model>(ov::OutputVector{cum_sum}, ov::ParameterVector{input, axis});
}

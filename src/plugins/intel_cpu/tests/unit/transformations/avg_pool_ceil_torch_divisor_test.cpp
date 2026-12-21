// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <transformations/cpu_opset/common/pass/avg_pool_ceil_torch_divisor.hpp>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/constant_folding.hpp"

using namespace testing;
using ov::op::RoundingType;
using ov::op::v0::Constant;

namespace {

std::shared_ptr<ov::op::v16::AvgPool> make_pool(const ov::Output<ov::Node>& data,
                                                const ov::Shape& kernel,
                                                const ov::Strides& strides,
                                                const ov::Shape& pads,
                                                bool exclude_pad,
                                                RoundingType rounding,
                                                ov::op::PadType auto_pad = ov::op::PadType::EXPLICIT,
                                                const ov::Strides& dilations = {}) {
    return std::make_shared<ov::op::v16::AvgPool>(data,
                                                  strides,
                                                  dilations,
                                                  pads,
                                                  pads,
                                                  kernel,
                                                  exclude_pad,
                                                  rounding,
                                                  auto_pad);
}

// The exclude_pad pool the pass puts in place of the original one.
std::shared_ptr<ov::op::v16::AvgPool> make_exclude_pad_pool(const ov::Output<ov::Node>& data,
                                                            const ov::Shape& kernel,
                                                            const ov::Strides& strides,
                                                            const ov::Shape& pads_begin,
                                                            const ov::Shape& pads_end,
                                                            const ov::Strides& dilations) {
    return std::make_shared<ov::op::v16::AvgPool>(data,
                                                  strides,
                                                  dilations,
                                                  pads_begin,
                                                  pads_end,
                                                  kernel,
                                                  true,
                                                  RoundingType::CEIL_TORCH,
                                                  ov::op::PadType::EXPLICIT);
}

// Select(ratio > 0, value, 0): the pass's guard for windows that hold only explicit padding.
ov::Output<ov::Node> zero_empty_windows(const ov::Output<ov::Node>& value, const ov::Output<ov::Node>& ratio) {
    const auto zero = Constant::create(ov::element::f32, {}, {0.0F});
    const auto has_real_positions = std::make_shared<ov::op::v1::Greater>(ratio, zero);
    return std::make_shared<ov::op::v1::Select>(has_real_positions, value, zero);
}

// The graph the pass builds for dynamic spatial dims of an f32 pool with symmetric pads: the exclude_pad pool
// times a ratio computed by pooling zero-padded ones, plus the empty-window guard when the pool is dilated.
std::shared_ptr<ov::Model> dynamic_reference(const ov::PartialShape& shape,
                                             const ov::Shape& kernel,
                                             const ov::Strides& strides,
                                             const ov::Shape& pads,
                                             const ov::Strides& dilations) {
    const auto i64 = ov::element::i64;
    const auto rank = static_cast<int64_t>(shape.size());
    const ov::Shape no_pads(kernel.size(), 0);
    std::vector<int64_t> full_pads{0, 0};
    full_pads.insert(full_pads.end(), pads.begin(), pads.end());

    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto exclude_pad_pool = make_exclude_pad_pool(data, kernel, strides, pads, pads, dilations);
    auto data_shape = std::make_shared<ov::op::v3::ShapeOf>(data, i64);
    auto spatial_shape = std::make_shared<ov::op::v8::Slice>(data_shape,
                                                             Constant::create(i64, {1}, {2}),
                                                             Constant::create(i64, {1}, {rank}),
                                                             Constant::create(i64, {1}, {1}));
    auto ones_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{Constant::create(i64, {2}, {1, 1}), spatial_shape}, 0);
    auto ones = std::make_shared<ov::op::v3::Broadcast>(Constant::create(ov::element::f32, {}, {1.0F}), ones_shape);
    auto padded_ones = std::make_shared<ov::op::v1::Pad>(ones,
                                                         Constant::create(i64, {full_pads.size()}, full_pads),
                                                         Constant::create(i64, {full_pads.size()}, full_pads),
                                                         Constant::create(ov::element::f32, {}, {0.0F}),
                                                         ov::op::PadMode::CONSTANT);
    auto ratio_pool = make_exclude_pad_pool(padded_ones, kernel, strides, no_pads, no_pads, dilations);
    auto ratio_f32 = std::make_shared<ov::op::v8::Slice>(
        ratio_pool,
        Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 0)),
        std::make_shared<ov::op::v3::ShapeOf>(exclude_pad_pool, i64),
        Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 1)));
    auto ratio = std::make_shared<ov::op::v0::Convert>(ratio_f32, ov::element::f32);
    ov::Output<ov::Node> result = std::make_shared<ov::op::v1::Multiply>(exclude_pad_pool, ratio);

    const bool dilated = std::any_of(dilations.begin(), dilations.end(), [](size_t dilation) {
        return dilation > 1;
    });
    if (dilated) {
        result = zero_empty_windows(result, ratio);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
}

}  // namespace

// The case from the issue: 1x1x2x4 input, kernel 2, stride 2, pads_begin {0,1}, pads_end {0,0}.
// W windows start at -1, 1, 3. The last one covers input 3 and position 4, which is beyond pads_end (overhang).
// ONNX / PyTorch divide it by 1 (the overhang is not counted), exclude_pad also by 1 -> ratio 1.
// The first window covers pad -1 and input 0: ONNX / PyTorch divide by 2, exclude_pad by 1 -> ratio 1/2.
// H has no padding, so all its ratios are 1 and it gets no factor.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_StaticOverhang) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 4});
        auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                           ov::Strides{2, 2},
                                                           ov::Shape{0, 1},
                                                           ov::Shape{0, 0},
                                                           ov::Shape{2, 2},
                                                           false,
                                                           RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 4});
        auto pool = make_exclude_pad_pool(data, {2, 2}, {2, 2}, {0, 1}, {0, 0}, {1, 1});
        auto w_ratio = Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 3}, {0.5F, 1.0F, 1.0F});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(pool, w_ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Same pool in f64: the pass runs before f64 is lowered to f32, so f64 pools are rewritten too, with f64 ratios.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_StaticOverhangF64) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f64, ov::Shape{1, 1, 2, 4});
        auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                           ov::Strides{2, 2},
                                                           ov::Shape{0, 1},
                                                           ov::Shape{0, 0},
                                                           ov::Shape{2, 2},
                                                           false,
                                                           RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f64, ov::Shape{1, 1, 2, 4});
        auto pool = make_exclude_pad_pool(data, {2, 2}, {2, 2}, {0, 1}, {0, 0}, {1, 1});
        auto w_ratio = Constant::create(ov::element::f64, ov::Shape{1, 1, 1, 3}, {0.5, 1.0, 1.0});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(pool, w_ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// 6x6 input, kernel 3, stride 3, pads 1: on both axes windows start at -1, 2, 5. The first holds one padding
// position (2/3 real), the last holds input 5, padding 6 and overhang 7 (1/2 real). Each axis gets its own
// small factor instead of one dense 3x3 constant.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_StaticSeparableAxes) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 6, 6});
        auto pool = make_pool(data, {3, 3}, {3, 3}, {1, 1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    {
        const std::vector<float> ratios{2.0F / 3.0F, 1.0F, 0.5F};
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 6, 6});
        auto pool = make_exclude_pad_pool(data, {3, 3}, {3, 3}, {1, 1}, {1, 1}, {1, 1});
        auto h_ratio = Constant::create(ov::element::f32, ov::Shape{1, 1, 3, 1}, ratios);
        auto w_ratio = Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 3}, ratios);
        auto h_multiply = std::make_shared<ov::op::v1::Multiply>(pool, h_ratio);
        auto w_multiply = std::make_shared<ov::op::v1::Multiply>(h_multiply, w_ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{w_multiply}, ov::ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Dilated pool with a window made only of explicit padding: 1x1x3 input, kernel 2, dilation 4, stride 2,
// pads 3/2. Windows start at -3, -1, 1 with taps (-3, 1), (-1, 3), (1, 5). The middle one has no real input,
// so exclude_pad gives 0/0 there; its ratio is 0 and the guard selects 0. Ratios: 1/2, 0, 1 (tap 5 is overhang).
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_StaticDilatedEmptyWindow) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 3});
        auto pool = std::make_shared<ov::op::v16::AvgPool>(data,
                                                           ov::Strides{2},
                                                           ov::Strides{4},
                                                           ov::Shape{3},
                                                           ov::Shape{2},
                                                           ov::Shape{2},
                                                           false,
                                                           RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 3});
        auto pool = make_exclude_pad_pool(data, {2}, {2}, {3}, {2}, {4});
        auto ratio = Constant::create(ov::element::f32, ov::Shape{1, 1, 3}, {0.5F, 0.0F, 1.0F});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(pool, ratio);
        auto result = zero_empty_windows(multiply, ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Dynamic spatial dims: the ratio is computed in the graph. Without dilation no window can be empty, so there
// is no guard. Kernel 3, stride 2, pads 1: pads_end is below span - 1, so some input sizes overhang (e.g. 6).
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_DynamicSpatial) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, -1, -1});
        auto pool = make_pool(data, {3, 3}, {2, 2}, {1, 1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 3, -1, -1}, {3, 3}, {2, 2}, {1, 1}, {1, 1});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Dynamic and dilated: some input sizes give windows made only of padding, so the guard is added.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_DynamicDilated) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
        auto pool = make_pool(data, {2}, {2}, {3}, false, RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, {4});
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 1, -1}, {2}, {2}, {3}, {4});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Bounded size 6..8, k3 s3 p1: size 6 keeps the windows starting at -1, 2, 5, and the last one reaches 7, past
// the explicit padding, so the bounds still get the ratio graph.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_DynamicBoundedOverhang) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, {6, 8}});
        auto pool = make_pool(data, {3}, {3}, {1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 1, {6, 8}}, {3}, {3}, {1}, {1});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Pools the pass must leave untouched. model_ref stays unset: the fixture then compares against a copy of model.
struct UntouchedCase {
    std::string name;
    ov::PartialShape shape;
    ov::element::Type type;
    ov::Shape kernel;
    ov::Strides strides;
    ov::Shape pads;
    bool exclude_pad;
    RoundingType rounding;
    ov::op::PadType auto_pad;
};

class AvgPoolCeilTorchDivisorUntouched : public TransformationTestsF, public WithParamInterface<UntouchedCase> {};

TEST_P(AvgPoolCeilTorchDivisorUntouched, CompareWithRef) {
    const auto& param = GetParam();
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    auto data = std::make_shared<ov::op::v0::Parameter>(param.type, param.shape);
    auto pool =
        make_pool(data, param.kernel, param.strides, param.pads, param.exclude_pad, param.rounding, param.auto_pad);
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
}

const auto explicit_pad = ov::op::PadType::EXPLICIT;
const std::vector<UntouchedCase> untouched_cases = {
    // already exclude_pad: every executor is correct
    {"ExcludePad",
     {1, 3, 6, 6},
     ov::element::f32,
     {3, 3},
     {3, 3},
     {1, 1},
     true,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // plain CEIL keeps its own semantics
    {"CeilRounding", {1, 3, 6, 6}, ov::element::f32, {3, 3}, {3, 3}, {1, 1}, false, RoundingType::CEIL, explicit_pad},
    {"FloorRounding", {1, 3, 6, 6}, ov::element::f32, {3, 3}, {3, 3}, {1, 1}, false, RoundingType::FLOOR, explicit_pad},
    // without padding include_pad and exclude_pad are the same
    {"NoPads", {1, 3, 7, 7}, ov::element::f32, {2, 2}, {2, 2}, {0, 0}, false, RoundingType::CEIL_TORCH, explicit_pad},
    // 7x7, k3 s2 p1: last window ends exactly at size + pad_end, no overhang
    {"NoOverhang",
     {1, 3, 7, 7},
     ov::element::f32,
     {3, 3},
     {2, 2},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // stride 1 never overhangs; large static shape: nothing may be computed per output position
    {"StaticStrideOneLarge",
     {1, 1, 512, 512, 512},
     ov::element::f32,
     {3, 3, 3},
     {1, 1, 1},
     {1, 1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // pads_end == span - 1 covers the last window for every input size, so dynamic dims need no ratio graph
    {"DynamicPadEndCoversLastWindow",
     {1, 3, -1, -1},
     ov::element::f32,
     {2, 2},
     {2, 2},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // sizes 7..8, k3 s3 p1: both sizes keep the windows starting at -1, 2, 5, whose last tap (7) lies in the
    // explicit padding, so the bounded dims need no ratio graph
    {"DynamicBoundedNoOverhang",
     {1, 3, ov::Dimension(7, 8), ov::Dimension(7, 8)},
     ov::element::f32,
     {3, 3},
     {3, 3},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // stride 1 never overhangs, whatever the input size
    {"DynamicStrideOne",
     {1, 3, -1, -1},
     ov::element::f32,
     {3, 3},
     {1, 1},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // auto padding resolves pads itself, there is no ceil overhang
    {"SameUpper",
     {1, 3, 6, 6},
     ov::element::f32,
     {3, 3},
     {3, 3},
     {0, 0},
     false,
     RoundingType::CEIL_TORCH,
     ov::op::PadType::SAME_UPPER},
    // padding >= kernel: an exclude_pad pool would be invalid, so the pool is kept
    {"PadNotSmallerThanKernelDynamic",
     {1, 3, -1, -1},
     ov::element::f32,
     {2, 2},
     {2, 2},
     {2, 2},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
    // integer pools are not rewritten (the ratio would be truncated)
    {"Integer", {1, 3, 6, 6}, ov::element::i32, {3, 3}, {3, 3}, {1, 1}, false, RoundingType::CEIL_TORCH, explicit_pad},
    // unknown rank: spatial axes unknown
    {"DynamicRank",
     ov::PartialShape::dynamic(),
     ov::element::f32,
     {3, 3},
     {3, 3},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
};

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         AvgPoolCeilTorchDivisorUntouched,
                         ValuesIn(untouched_cases),
                         [](const TestParamInfo<UntouchedCase>& info) {
                             return info.param.name;
                         });

// The same bound with dilation: kernel 2, dilation 2 (span 3), stride 2, pads 2 = span - 1. Left untouched for
// every input size.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_DynamicDilatedPadEndCoversLastWindow) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
    auto pool = make_pool(data, {2}, {2}, {2}, false, RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, {2});
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
}

// Static pool whose last window overhangs, but pads_begin is not smaller than the kernel: the exclude_pad
// rewrite would fail validation, so the pool is kept. 1x1x3 input, k2 s2, pads {2}/{0}: windows start at -2, 0, 2.
TEST_F(TransformationTestsF, AvgPoolCeilTorchDivisor_StaticPadNotSmallerThanKernel) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 3});
    auto pool = std::make_shared<ov::op::v14::AvgPool>(data,
                                                       ov::Strides{2},
                                                       ov::Shape{2},
                                                       ov::Shape{0},
                                                       ov::Shape{2},
                                                       false,
                                                       RoundingType::CEIL_TORCH);
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
}

class AvgPoolLargePaddingTest
    : public TransformationTestsF,
      public WithParamInterface<std::tuple<ov::Shape, ov::Shape, ov::Shape, ov::Shape, ov::Shape>> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchLargePadding>();
        manager.register_pass<ov::pass::ConstantFolding>();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

TEST_P(AvgPoolLargePaddingTest, ExplicitPaddingAndOutputShape) {
    const auto& [shape, begin, end, expected, kernel] = GetParam();
    const ov::Strides stride(kernel.begin(), kernel.end());
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto pool =
        std::make_shared<ov::op::v14::AvgPool>(data, stride, begin, end, kernel, false, RoundingType::CEIL_TORCH);
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});

    auto reference_data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    std::vector<int64_t> full_begin{0, 0};
    std::vector<int64_t> full_end{0, 0};
    full_begin.insert(full_begin.end(), begin.begin(), begin.end());
    full_end.insert(full_end.end(), end.begin(), end.end());
    auto padded = std::make_shared<ov::op::v1::Pad>(reference_data,
                                                    Constant::create(ov::element::i64, {shape.size()}, full_begin),
                                                    Constant::create(ov::element::i64, {shape.size()}, full_end),
                                                    Constant::create(ov::element::f32, {}, {0}),
                                                    ov::op::PadMode::CONSTANT);
    auto average = make_exclude_pad_pool(padded,
                                         kernel,
                                         stride,
                                         ov::Shape(begin.size(), 0),
                                         ov::Shape(begin.size(), 0),
                                         ov::Strides(begin.size(), 1));
    auto result = std::make_shared<ov::op::v8::Slice>(
        average,
        Constant::create(ov::element::i64, {shape.size()}, std::vector<int64_t>(shape.size(), 0)),
        Constant::create(ov::element::i64, {shape.size()}, expected),
        Constant::create(ov::element::i64, {shape.size()}, std::vector<int64_t>(shape.size(), 1)));
    model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{reference_data});
}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    AvgPoolLargePaddingTest,
    Values(std::make_tuple(ov::Shape{1, 1, 4}, ov::Shape{3}, ov::Shape{1}, ov::Shape{1, 1, 3}, ov::Shape{3}),
           std::make_tuple(ov::Shape{1, 1, 7}, ov::Shape{3}, ov::Shape{1}, ov::Shape{1, 1, 4}, ov::Shape{3}),
           std::make_tuple(ov::Shape{1, 1, 4, 4},
                           ov::Shape{3, 1},
                           ov::Shape{1, 3},
                           ov::Shape{1, 1, 3, 2},
                           ov::Shape{3, 3}),
           std::make_tuple(ov::Shape{1, 1, 0, 6},
                           ov::Shape{0, 1},
                           ov::Shape{1, 1},
                           ov::Shape{1, 1, 1, 3},
                           ov::Shape{1, 3}),
           std::make_tuple(ov::Shape{1, 1, 6, 0},
                           ov::Shape{1, 0},
                           ov::Shape{1, 1},
                           ov::Shape{1, 1, 3, 1},
                           ov::Shape{3, 1})));

TEST_F(TransformationTestsF, AvgPoolLargePadding_EndPaddingCoversOverhang) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchLargePadding>();
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
    auto pool = make_pool(data, {3}, {3}, {3}, false, RoundingType::CEIL_TORCH);
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
}

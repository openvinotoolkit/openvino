// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <transformations/cpu_opset/common/pass/avg_pool_ceil_torch_divisor.hpp>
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

// Select(ratio > 0, value, 0): the pass's guard for windows that hold only explicit padding, on dynamic dims.
ov::Output<ov::Node> zero_empty_windows(const ov::Output<ov::Node>& value, const ov::Output<ov::Node>& ratio) {
    const auto zero = Constant::create(ov::element::f32, {}, {0.0F});
    const auto has_real_positions = std::make_shared<ov::op::v1::Greater>(ratio, zero);
    return std::make_shared<ov::op::v1::Select>(has_real_positions, value, zero);
}

// The same guard on static dims: the ratio is a constant, so ratio > 0 is folded into a boolean constant.
ov::Output<ov::Node> zero_empty_windows(const ov::Output<ov::Node>& value,
                                        const ov::Shape& shape,
                                        const std::vector<bool>& has_real_positions) {
    const auto mask = Constant::create(ov::element::boolean, shape, has_real_positions);
    const auto zero = Constant::create(ov::element::f32, {}, {0.0F});
    return std::make_shared<ov::op::v1::Select>(mask, value, zero);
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
    auto padded_ones = std::make_shared<ov::op::v12::Pad>(ones,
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

// Every test runs the pass once and compares constant values and attributes as well as the graph.
class AvgPoolCeilTorchDivisorTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

// The case from the issue: 1x1x2x4 input, kernel 2, stride 2, pads_begin {0,1}, pads_end {0,0}.
// W windows start at -1, 1, 3. The last one covers input 3 and position 4, which is beyond pads_end (overhang).
// ONNX / PyTorch divide it by 1 (the overhang is not counted), exclude_pad also by 1 -> ratio 1.
// The first window covers pad -1 and input 0: ONNX / PyTorch divide by 2, exclude_pad by 1 -> ratio 1/2.
// H has no padding, so all its ratios are 1 and it gets no factor.
// The pass runs before f64 is lowered to f32, so f64 pools are rewritten too; the ratios take the pool's type.
class AvgPoolCeilTorchDivisorStaticOverhang : public AvgPoolCeilTorchDivisorTest,
                                              public WithParamInterface<ov::element::Type> {};

TEST_P(AvgPoolCeilTorchDivisorStaticOverhang, CompareWithRef) {
    const auto type = GetParam();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1, 1, 2, 4});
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
        auto data = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1, 1, 2, 4});
        auto pool = make_exclude_pad_pool(data, {2, 2}, {2, 2}, {0, 1}, {0, 0}, {1, 1});
        auto w_ratio = Constant::create(type, ov::Shape{1, 1, 1, 3}, {0.5F, 1.0F, 1.0F});
        auto multiply = std::make_shared<ov::op::v1::Multiply>(pool, w_ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{data});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         AvgPoolCeilTorchDivisorStaticOverhang,
                         Values(ov::element::f32, ov::element::f64, ov::element::f16, ov::element::bf16),
                         [](const TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

// 6x6 input, kernel 3, stride 3, pads 1: on both axes windows start at -1, 2, 5. The first holds one padding
// position (2/3 real), the last holds input 5, padding 6 and overhang 7 (1/2 real). Each axis gets its own
// small factor instead of one dense 3x3 constant.
TEST_F(AvgPoolCeilTorchDivisorTest, StaticSeparableAxes) {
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
}

// Large kernel and many windows: size 1000001, kernel 500000, stride 2, pads 1 give 250003 windows, too many to
// visit every tap of each one. Windows start at -1, 1, ..., 500001, 500003. Only the first holds pads_begin (one
// position) and only the last reaches past the input: 499998 real positions, one of pads_end, one of overhang.
TEST_F(AvgPoolCeilTorchDivisorTest, StaticLargeKernel) {
    const ov::Shape shape{1, 1, 1000001};
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto pool = make_pool(data, {500000}, {2}, {1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    {
        std::vector<float> ratios(250003, 1.0F);
        ratios.front() = 499999.0F / 500000.0F;
        ratios.back() = 499998.0F / 499999.0F;
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto pool = make_exclude_pad_pool(data, {500000}, {2}, {1}, {1}, {1});
        auto ratio = Constant::create(ov::element::f32, ov::Shape{1, 1, ratios.size()}, ratios);
        auto multiply = std::make_shared<ov::op::v1::Multiply>(pool, ratio);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{data});
    }
}

// Dilated pool with a window made only of explicit padding: 1x1x3 input, kernel 2, dilation 4, stride 2,
// pads 3/2. Windows start at -3, -1, 1 with taps (-3, 1), (-1, 3), (1, 5). The middle one has no real input,
// so exclude_pad gives 0/0 there; its ratio is 0 and the guard selects 0. Ratios: 1/2, 0, 1 (tap 5 is overhang).
TEST_F(AvgPoolCeilTorchDivisorTest, StaticDilatedEmptyWindow) {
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
        auto result = zero_empty_windows(multiply, ov::Shape{1, 1, 3}, {true, false, true});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
}

// Dynamic spatial dims: the ratio is computed in the graph. Without dilation no window can be empty, so there
// is no guard. Kernel 3, stride 2, pads 1: pads_end is below span - 1, so some input sizes overhang (e.g. 6).
TEST_F(AvgPoolCeilTorchDivisorTest, DynamicSpatial) {
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, -1, -1});
        auto pool = make_pool(data, {3, 3}, {2, 2}, {1, 1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 3, -1, -1}, {3, 3}, {2, 2}, {1, 1}, {1, 1});
}

// Dynamic and dilated: some input sizes give windows made only of padding, so the guard is added.
TEST_F(AvgPoolCeilTorchDivisorTest, DynamicDilated) {
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
        auto pool = make_pool(data, {2}, {2}, {3}, false, RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, {4});
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 1, -1}, {2}, {2}, {3}, {4});
}

// Bounded size 6..8, k3 s3 p1: size 6 keeps the windows starting at -1, 2, 5, and the last one reaches 7, past
// the explicit padding, so the bounds still get the ratio graph.
TEST_F(AvgPoolCeilTorchDivisorTest, DynamicBoundedOverhang) {
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, {6, 8}});
        auto pool = make_pool(data, {3}, {3}, {1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 1, {6, 8}}, {3}, {3}, {1}, {1});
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
    ov::Strides dilations = {};
};

class AvgPoolCeilTorchDivisorUntouched : public AvgPoolCeilTorchDivisorTest,
                                         public WithParamInterface<UntouchedCase> {};

TEST_P(AvgPoolCeilTorchDivisorUntouched, CompareWithRef) {
    const auto& param = GetParam();
    auto data = std::make_shared<ov::op::v0::Parameter>(param.type, param.shape);
    auto pool = make_pool(data,
                          param.kernel,
                          param.strides,
                          param.pads,
                          param.exclude_pad,
                          param.rounding,
                          param.auto_pad,
                          param.dilations);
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
    // a static size of 2^61 is above the pass's limit; the static rewrite would build a constant per output
    {"StaticSizeAboveLimit",
     {1, 1, int64_t{1} << 61},
     ov::element::f32,
     {3},
     {2},
     {1},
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

// Attributes are size_t, so these values exist only where it has 64 bits.
#if SIZE_MAX > UINT32_MAX
constexpr size_t span_overflow_dilation = size_t{1} << 62;
const std::vector<UntouchedCase> untouched_cases_64_bit = {
    // (5 - 1) * 2^62 + 1 overflows int64_t, so the dilated kernel span cannot be computed: left unchanged.
    // Core accepts these pools because its own span computation wraps around.
    {"DilatedSpanOverflowsStatic",
     {1, 1, 8, 8},
     ov::element::f32,
     {5, 1},
     {2, 2},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad,
     {span_overflow_dilation, 1}},
    {"DilatedSpanOverflowsDynamic",
     {1, 1, -1, -1},
     ov::element::f32,
     {5, 1},
     {2, 2},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad,
     {span_overflow_dilation, 1}},
    // a stride of 2^63 does not fit in int64_t
    {"StrideAboveInt64Max",
     {1, 1, -1, -1},
     ov::element::f32,
     {3, 3},
     {size_t{1} << 63, 2},
     {1, 1},
     false,
     RoundingType::CEIL_TORCH,
     explicit_pad},
};

INSTANTIATE_TEST_SUITE_P(TransformationTests64Bit,
                         AvgPoolCeilTorchDivisorUntouched,
                         ValuesIn(untouched_cases_64_bit),
                         [](const TestParamInfo<UntouchedCase>& info) {
                             return info.param.name;
                         });
#endif  // SIZE_MAX > UINT32_MAX

// The same bound with dilation: kernel 2, dilation 2 (span 3), stride 2, pads 2 = span - 1. Left untouched for
// every input size.
TEST_F(AvgPoolCeilTorchDivisorTest, DynamicDilatedPadEndCoversLastWindow) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
    auto pool = make_pool(data, {2}, {2}, {2}, false, RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, {2});
    model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
}

// Static pool whose last window overhangs, but pads_begin is not smaller than the kernel: the exclude_pad
// rewrite would fail validation, so the pool is kept. 1x1x3 input, k2 s2, pads {2}/{0}: windows start at -2, 0, 2.
TEST_F(AvgPoolCeilTorchDivisorTest, StaticPadNotSmallerThanKernel) {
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

// Bounded size 3..2^30 with stride 2^31: the range holds fewer sizes than the stride, so each size would have to
// be checked, 2^30 of them. The pass does not check a range that wide and assumes a size overhangs; the dynamic
// rewrite is right for every size, so the pool gets the ratio graph.
TEST_F(AvgPoolCeilTorchDivisorTest, DynamicWideRangeHugeStride) {
    const ov::PartialShape shape{1, 1, {3, int64_t{1} << 30}};
    const ov::Strides strides{size_t{1} << 31};
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto pool = make_pool(data, {3}, strides, {1}, false, RoundingType::CEIL_TORCH);
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference(shape, {3}, strides, {1}, {1});
}

// The rewritten pools are exclude_pad, so running the pass a second time changes nothing.
TEST_F(AvgPoolCeilTorchDivisorTest, AppliedTwice) {
    manager.register_pass<ov::intel_cpu::AvgPoolCeilTorchDivisor>();
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1});
        auto pool = make_pool(data, {2}, {2}, {3}, false, RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, {4});
        model = std::make_shared<ov::Model>(ov::OutputVector{pool}, ov::ParameterVector{data});
    }
    model_ref = dynamic_reference({1, 1, -1}, {2}, {2}, {3}, {4});
}

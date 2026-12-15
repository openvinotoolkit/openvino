// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/x64/pass/fp8_activation_quant_fc.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/fully_connected_compressed.hpp"

using namespace ov;
using namespace ov::intel_cpu;

namespace {

constexpr size_t IC = 64;
constexpr size_t OC = 32;

std::shared_ptr<op::v0::Constant> scalar(element::Type type, float value) {
    return op::v0::Constant::create(type, Shape{}, {value});
}

std::shared_ptr<Node> noBias() {
    return std::make_shared<op::v0::Constant>(element::dynamic, Shape{0});
}

// The weights are a Parameter: the pass only checks their type, and fp8 constants can't be compared by value
std::shared_ptr<Node> makeFc(const Output<Node>& src,
                             const Output<Node>& bias,
                             element::Type outType,
                             element::Type weiType = element::f8e4m3) {
    auto weights = std::make_shared<op::v0::Parameter>(weiType, Shape{OC, IC});
    auto scales = op::v0::Constant::create(element::f32, Shape{OC, 1}, std::vector<float>(OC, 0.5F));
    return std::make_shared<op::internal::FullyConnectedCompressed>(src, weights, bias, scales, outType);
}

// x -> Multiply(s) -> Clamp -> Convert(f8)
std::shared_ptr<Node> makeQuantize(const Output<Node>& x, float s) {
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(x.get_element_type(), s));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, -448.0, 448.0);
    return std::make_shared<op::v0::Convert>(clamp, element::f8e4m3);
}

// decomposed FakeConvert (scale s) [-> Multiply(c)]
std::shared_ptr<Node> makeFakeConvert(const Output<Node>& x, float s, float c = 1.0F) {
    const auto type = x.get_element_type();
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, s), type);
    std::shared_ptr<Node> out = std::make_shared<op::v1::Multiply>(back, scalar(type, 1.0F / s));
    if (c != 1.0F) {
        out = std::make_shared<op::v1::Multiply>(out, scalar(type, c));
    }
    return out;
}

// x -> Multiply(s) -> Clamp(lo, hi) -> Convert(f8e4m3) -> Convert -> Multiply(1 / s): a Clamp other than the fp8 range
std::shared_ptr<Node> makeClampedFakeConvert(const Output<Node>& x, float s, double lo, double hi) {
    const auto type = x.get_element_type();
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(type, s));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, lo, hi);
    auto back = std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e4m3), type);
    return std::make_shared<op::v1::Multiply>(back, scalar(type, 1.0F / s));
}

// [B, L, IC] -> [B, 1, IC]: the last token, as GenAI slices the lm_head src
std::shared_ptr<Node> makeLastTokenSlice(const Output<Node>& x) {
    auto i64 = [](int64_t v) {
        return op::v0::Constant::create(element::i64, Shape{1}, {v});
    };
    return std::make_shared<op::v8::Slice>(x, i64(-1), i64(-2), i64(-1), i64(1));
}

std::shared_ptr<Node> makeLastTokenStridedSlice(const Output<Node>& x) {
    auto i64 = [](std::vector<int64_t> v) {
        return op::v0::Constant::create(element::i64, Shape{v.size()}, v);
    };
    return std::make_shared<op::v1::StridedSlice>(x,
                                                  i64({0, -1, 0}),
                                                  i64({0, 0, 0}),
                                                  i64({1, 1, 1}),
                                                  std::vector<int64_t>{1, 0, 1},
                                                  std::vector<int64_t>{1, 1, 1});
}

std::shared_ptr<Model> makeModel(const OutputVector& outputs, const std::shared_ptr<op::v0::Parameter>& x) {
    // the src first, then the weights Parameters in topological order
    ParameterVector params{x};
    NodeVector roots;
    for (const auto& output : outputs) {
        roots.push_back(output.get_node_shared_ptr());
    }
    for (const auto& node : ov::topological_sort(roots)) {
        if (auto p = ov::as_type_ptr<op::v0::Parameter>(node); p && p != x) {
            params.push_back(p);
        }
    }
    return std::make_shared<Model>(outputs, params);
}

class Fp8ActivationQuantizationFCTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        // e.g. the rescale Multiply(x, s * d) of the dynamic quantization. The static scales in the FC rt_info are
        // compared as RUNTIME_KEYS values.
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        // RUNTIME_KEYS only compares the keys of model_ref: the dynamic (and unchanged) results must not have the
        // static quantization either
        if (!HasFatalFailure() && model && model_ref) {
            EXPECT_EQ(countStaticQuantizedFcs(model), countStaticQuantizedFcs(model_ref));
        }
    }

private:
    static size_t countStaticQuantizedFcs(const std::shared_ptr<Model>& m) {
        size_t count = 0;
        for (const auto& node : m->get_ops()) {
            if (getFp8StaticSrcQuantization(node).has_value()) {
                count++;
            }
        }
        return count;
    }
};

}  // namespace

// Static, quantized by the FC: the FC takes x, the scales go to its rt_info
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFC) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        // the comparator checks the rt_info values of the reference
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// The scale-down Multiply of ActivationsScaling (f16) goes to the dequantization scale: the FC takes x, the bias is
// unchanged, no Multiply is added
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCWithScaleDownAndBias) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto fc = makeFc(x, bias, element::f16);
        // q = x * s, d = 0.25 * 0.125
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.03125F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// One quantized activation shared by several FCs (q / k / v projections): every FC takes x and quantizes it
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCSharedActivation) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fq = makeFakeConvert(x, 2.0F);
        auto fc0 = makeFc(fq, noBias(), element::f32);
        auto fc1 = makeFc(fq, noBias(), element::f32);
        model = makeModel(OutputVector{fc0, fc1}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc0 = makeFc(x, noBias(), element::f32);
        auto fc1 = makeFc(x, noBias(), element::f32);
        setFp8StaticSrcQuantization(fc0, {element::f8e4m3, 2.0F, 0.5F});
        setFp8StaticSrcQuantization(fc1, {element::f8e4m3, 2.0F, 0.5F});
        model_ref = makeModel(OutputVector{fc0, fc1}, x);
    }
}

// A Clamp narrower than the fp8 range clips outliers: it stays on x (Clamp(x * s, lo, hi) == Clamp(x, lo / s, hi / s) *
// s), the FC quantizes the clipped x with the static scale
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCNarrowClamp) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(makeClampedFakeConvert(x, 4.0F, -240.0, 240.0), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto clamp = std::make_shared<op::v0::Clamp>(x, -60.0, 60.0);
        auto fc = makeFc(clamp, noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, Dynamic) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, DynamicWithScaleDown) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), noBias(), element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto scaled = std::make_shared<op::v1::Multiply>(x, scalar(element::f16, 0.125F));
        auto fc = makeFc(scaled, noBias(), element::f16);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// f16 graph: 1 / s rounded to f16 makes s * d slightly differ from 1 (here 120 * f16(1 / 120) = 0.99976), which is
// within the f16 rounding: no Multiply is added
TEST_F(Fp8ActivationQuantizationFCTest, DynamicF16RoundedScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, 120.0F), noBias(), element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(x, noBias(), element::f16);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// Dynamic: a Clamp narrower than the fp8 range clips outliers, which the runtime quantization would not do: it stays
// on x, the rest of the FakeConvert is removed
TEST_F(Fp8ActivationQuantizationFCTest, DynamicNarrowClamp) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(makeClampedFakeConvert(x, 4.0F, 0.0, 240.0), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto clamp = std::make_shared<op::v0::Clamp>(x, 0.0, 60.0);
        auto fc = makeFc(clamp, noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// A Clamp beyond the fp8 range: the Convert to fp8 is not a saturation the FC reproduces, unchanged
TEST_F(Fp8ActivationQuantizationFCTest, WideClampUnchanged) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(makeClampedFakeConvert(x, 4.0F, -1000.0, 1000.0), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// A narrow Clamp with a negative scale (the bounds on x would swap, not handled): unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NarrowClampNegativeScaleUnchanged) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(makeClampedFakeConvert(x, -4.0F, -240.0, 240.0), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// FakeConvert with a shift (Add / Subtract in the decomposition): unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeShift) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 4.0F));
    auto sub = std::make_shared<op::v1::Subtract>(mul, scalar(element::f32, 1.0F));
    auto clamp = std::make_shared<op::v0::Clamp>(sub, -448.0, 448.0);
    auto back =
        std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e4m3), element::f32);
    auto add = std::make_shared<op::v1::Add>(back, scalar(element::f32, 1.0F));
    auto dq = std::make_shared<op::v1::Multiply>(add, scalar(element::f32, 0.25F));
    auto fc = makeFc(dq, noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// A not shared Slice between the chain and the FC stays on x, the FC quantizes x with the static scale
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCThroughSlice) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenSlice(makeFakeConvert(x, 4.0F)), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenSlice(x), noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, DynamicThroughStridedSlice) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenStridedSlice(makeFakeConvert(x, 4.0F)), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenStridedSlice(x), noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// The Slice output or the chain output is shared: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, SliceSharedUnchanged) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
    auto fq = makeFakeConvert(x, 4.0F);
    // the chain output also goes to the model output
    auto fc0 = makeFc(makeLastTokenSlice(fq), noBias(), element::f32);
    // the Slice output goes to two FCs
    auto slice = makeLastTokenSlice(makeFakeConvert(x, 2.0F));
    auto fc1 = makeFc(slice, noBias(), element::f32);
    auto fc2 = makeFc(slice, noBias(), element::f32);
    model = makeModel(OutputVector{fc0, fq, fc1, fc2}, x);
}

// A narrow Clamp in front of a not shared Slice: the Clamp stays on x, in front of the Slice
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCNarrowClampThroughSlice) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fq = makeClampedFakeConvert(x, 4.0F, -240.0, 240.0);
        auto fc = makeFc(makeLastTokenSlice(fq), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto clamp = std::make_shared<op::v0::Clamp>(x, -60.0, 60.0);
        auto fc = makeFc(makeLastTokenSlice(clamp), noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// Not fp8 weights: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNonFp8Weights) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32, element::u8);
    model = makeModel(OutputVector{fc}, x);
}

// Per-channel dequantization scale: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativePerChannelScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f32);
    auto perChannel = op::v0::Constant::create(element::f32, Shape{1, IC}, std::vector<float>(IC, 0.25F));
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(back, perChannel), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// No static quantization in front of the FC: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNoFakeConvert) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 0.25F)), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// The FC keeps the static scales as f32: a dequantization scale below the f16 normal range is fine
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCSmallDequantScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        // 1 / s = 2^-15 is an f16 subnormal
        auto fc = makeFc(makeFakeConvert(x, 32768.0F), noBias(), element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(x, noBias(), element::f16);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 32768.0F, 0x1p-15F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// A static dequantization scale beyond f32 (here 1e-30 * 1e-10): the FakeConvert is removed, the FC quantizes per
// token, x * (s * d) = x * 1e-10
TEST_F(Fp8ActivationQuantizationFCTest, StaticScaleBeyondF32FallsBackToDynamic) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, 1e30F, 1e-10F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto scaled = std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 1e-10F));
        auto fc = makeFc(scaled, noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// e5m2 activations with e4m3 weights: the activation type in the FC rt_info comes from the FakeConvert
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCE5M2Activation) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto mul = std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 8.0F));
        auto clamp = std::make_shared<op::v0::Clamp>(mul, -57344.0, 57344.0);
        auto back =
            std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e5m2), element::f32);
        auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 0.125F));
        model = makeModel(OutputVector{makeFc(dq, noBias(), element::f32, element::f8e4m3)}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(x, noBias(), element::f32, element::f8e4m3);
        setFp8StaticSrcQuantization(fc, {element::f8e5m2, 8.0F, 0.125F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// A widening Convert in the chain (f16 dequantization, f32 FC src) is absorbed: the FC takes x converted to f32
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCWideningConvert) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto toF32 = std::make_shared<op::v0::Convert>(makeFakeConvert(x, 4.0F), element::f32);
        model = makeModel(OutputVector{makeFc(toF32, noBias(), element::f32)}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(std::make_shared<op::v0::Convert>(x, element::f32), noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// A narrowing Convert in the chain can change values (here 1e-8 underflows in f16): unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNarrowingConvert) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f32);
    auto tiny = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 1e-8F));
    auto toF16 = std::make_shared<op::v0::Convert>(tiny, element::f16);
    auto toF32 = std::make_shared<op::v0::Convert>(toF16, element::f32);
    model = makeModel(OutputVector{makeFc(toF32, noBias(), element::f32)}, x);
}

// A single-element constant of a higher rank broadcasts [-1, IC] to [1, -1, IC]: removing the Multiply would change
// the FC output rank, unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeRankPromotingScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f32);
    auto dq = std::make_shared<op::v1::Multiply>(back, op::v0::Constant::create(element::f32, Shape{1, 1, 1}, {0.25F}));
    model = makeModel(OutputVector{makeFc(dq, noBias(), element::f32)}, x);
}

// The same in the quantization: x [-1, IC] * [1, 1, 1] is [1, -1, IC], unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeRankPromotingQuantizeScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto mul = std::make_shared<op::v1::Multiply>(x, op::v0::Constant::create(element::f32, Shape{1, 1, 1}, {4.0F}));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, -448.0, 448.0);
    auto back =
        std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e4m3), element::f32);
    auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 0.25F));
    model = makeModel(OutputVector{makeFc(dq, noBias(), element::f32)}, x);
}

// The dequantization in another precision than x (f16 here, x f32): the Convert of x to f16 would not have the Clamp of
// x * s, unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeDequantizationTypeDiffersFromX) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f16);
    auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f16, 0.25F));
    model = makeModel(OutputVector{makeFc(dq, noBias(), element::f16)}, x);
}

// The scale as the first input of the quantization Multiply
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCScaleFirst) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto mul = std::make_shared<op::v1::Multiply>(scalar(element::f32, 4.0F), x);
        auto clamp = std::make_shared<op::v0::Clamp>(mul, -448.0, 448.0);
        auto back =
            std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e4m3), element::f32);
        auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 0.25F));
        model = makeModel(OutputVector{makeFc(dq, noBias(), element::f32)}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// A Slice without the axes input (it only stays so when the start shape is dynamic)
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCThroughSliceWithoutAxes) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    const auto makeSlice = [](const Output<Node>& src) {
        auto start = std::make_shared<op::v0::Parameter>(element::i64, PartialShape{-1});
        auto stop = std::make_shared<op::v0::Parameter>(element::i64, PartialShape{-1});
        auto step = std::make_shared<op::v0::Parameter>(element::i64, PartialShape{-1});
        auto slice = std::make_shared<op::v8::Slice>(src, start, stop, step);
        EXPECT_EQ(slice->get_input_size(), 4);
        return slice;
    };
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeSlice(makeFakeConvert(x, 4.0F)), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeSlice(x), noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// The rt_info value is a string (survives the model cache) and round trips exactly
TEST(Fp8StaticSrcQuantizationRtInfo, RoundTrip) {
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(x, noBias(), element::f32);
    EXPECT_FALSE(getFp8StaticSrcQuantization(fc).has_value());

    const Fp8StaticSrcQuantization quantization{element::f8e5m2, 74.6666717529296875F, 0.0133928572F};
    setFp8StaticSrcQuantization(fc, quantization);
    EXPECT_TRUE(fc->get_rt_info().begin()->second.is<std::string>());
    // as read back from a serialized model
    const auto value = fc->get_rt_info().begin()->second.as<std::string>();
    fc->get_rt_info().begin()->second = ov::Any(value);
    const auto restored = getFp8StaticSrcQuantization(fc);
    ASSERT_TRUE(restored.has_value());
    EXPECT_EQ(restored->type, element::f8e5m2);
    EXPECT_EQ(restored->scale, quantization.scale);
    EXPECT_EQ(restored->dequantScale, quantization.dequantScale);

    // the IEEE bits as hexadecimal integers: no decimal separator, so the locale can't change the value
    EXPECT_EQ(value, "f8e5m2;42955556;3c5b6db7");

    fc->get_rt_info().begin()->second = std::string("f8e4m3;garbage");
    EXPECT_FALSE(getFp8StaticSrcQuantization(fc).has_value());
    fc->get_rt_info().begin()->second = std::string("f8e4m3;40800000;3e80000g");
    EXPECT_FALSE(getFp8StaticSrcQuantization(fc).has_value());
}

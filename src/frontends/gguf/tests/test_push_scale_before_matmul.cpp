// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tests for ov::frontend::gguf::pass::PushScaleBeforeMatMul, the opt-in rewrite
// MatMul(A, W) * c -> MatMul(A * c, W) that keeps f16 plugins in range.

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/frontend/gguf/push_scale_before_matmul.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

using namespace ov::op;
using ov::Output;

using ScaleBuilder = std::function<Output<ov::Node>(const Output<ov::Node>& matmul)>;

const ov::Shape default_input_shape{1, 3, 8};

std::shared_ptr<v0::Constant> weights() {
    std::vector<float> w(8 * 6);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = 0.01f * static_cast<float>(i % 13) - 0.05f;
    }
    return v0::Constant::create(ov::element::f32, {8, 6}, w);
}

std::shared_ptr<v0::Constant> scalar(float value, ov::element::Type type = ov::element::f32) {
    return v0::Constant::create(type, {}, {value});
}

// GGML_PREC_F32, as the MUL_MAT translator marks it.
void mark_prec_f32(const std::shared_ptr<ov::Node>& node) {
    ov::disable_conversion(node, ov::element::f16);
    ov::disable_conversion(node, ov::element::bf16);
}

// a -> MatMul(a, W) -> Multiply(MatMul, scale(MatMul)) -> Result.
std::shared_ptr<ov::Model> matmul_then_scale(const ScaleBuilder& scale,
                                             bool prec_f32 = false,
                                             const ov::Shape& input_shape = default_input_shape) {
    const auto a = std::make_shared<v0::Parameter>(ov::element::f32, input_shape);
    const auto matmul = std::make_shared<v0::MatMul>(a, weights());
    if (prec_f32)
        mark_prec_f32(matmul);
    const auto multiply = std::make_shared<v1::Multiply>(matmul, scale(matmul));
    return std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{a});
}

ScaleBuilder constant_scale(float value) {
    return [value](const Output<ov::Node>&) -> Output<ov::Node> {
        return scalar(value);
    };
}

// a -> Multiply(a, c) -> MatMul(scaled, W) -> Result: the expected rewrite.
std::shared_ptr<ov::Model> scale_then_matmul(float value, bool prec_f32 = false) {
    const auto a = std::make_shared<v0::Parameter>(ov::element::f32, default_input_shape);
    const auto scaled = std::make_shared<v1::Multiply>(a, scalar(value));
    const auto matmul = std::make_shared<v0::MatMul>(scaled, weights());
    if (prec_f32)
        mark_prec_f32(matmul);
    return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{a});
}

// silu(gate) * up (or up * silu(gate)) -> MatMul -> optional * c; with `scale_up` the expected rewrite, where
// the scale sits on `up` because silu(c * x) != c * silu(x).
std::shared_ptr<ov::Model> gated_ffn(bool swish_first, bool scale_after_matmul, bool scale_up) {
    const auto a = std::make_shared<v0::Parameter>(ov::element::f32, default_input_shape);
    const auto gate = std::make_shared<v4::Swish>(a);
    Output<ov::Node> up = std::make_shared<v1::Multiply>(a, scalar(1.5f));
    if (scale_up)
        up = std::make_shared<v1::Multiply>(up, scalar(0.5f));
    const auto product =
        swish_first ? std::make_shared<v1::Multiply>(gate, up) : std::make_shared<v1::Multiply>(up, gate);
    Output<ov::Node> out = std::make_shared<v0::MatMul>(product, weights());
    if (scale_after_matmul)
        out = std::make_shared<v1::Multiply>(out, scalar(0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{a});
}

class GGUFPushScaleBeforeMatMul : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::frontend::gguf::pass::PushScaleBeforeMatMul>();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        // The rewrite must be exact: compare the outputs of the original and the rewritten model.
        comparator.enable(FunctionsComparator::ACCURACY);
    }
};

TEST_F(GGUFPushScaleBeforeMatMul, ScaleMovesInFrontOfMatMul) {
    model = matmul_then_scale(constant_scale(0.25f));
    model_ref = scale_then_matmul(0.25f);
}

TEST_F(GGUFPushScaleBeforeMatMul, ScaleBehindUnsqueezeIsFound) {
    // The residual multiplier reaches the Multiply as Unsqueeze(scalar), not as a bare scalar.
    model = matmul_then_scale([](const Output<ov::Node>&) -> Output<ov::Node> {
        return std::make_shared<v0::Unsqueeze>(scalar(0.263f), v0::Constant::create(ov::element::i64, {1}, {0}));
    });
    model_ref = scale_then_matmul(0.263f);
}

TEST_F(GGUFPushScaleBeforeMatMul, ScaleBehindConvertLikeIsFound) {
    // SCALE emits Multiply(x, ConvertLike(c, x)); the ConvertLike only takes the MatMul's element type.
    model = matmul_then_scale([](const Output<ov::Node>& matmul) -> Output<ov::Node> {
        return std::make_shared<v1::ConvertLike>(scalar(0.25f), matmul);
    });
    model_ref = scale_then_matmul(0.25f);
}

TEST_F(GGUFPushScaleBeforeMatMul, OneElementScaleOfSameRankMoves) {
    model = matmul_then_scale([](const Output<ov::Node>&) -> Output<ov::Node> {
        return v0::Constant::create(ov::element::f32, {1, 1, 1}, {0.25f});
    });
    model_ref = scale_then_matmul(0.25f);
}

TEST_F(GGUFPushScaleBeforeMatMul, ScaleConversionsAreEvaluated) {
    // The moved scale is the converted value (0.7 rounded to bf16, 0.69921875), not the source constant's.
    model = matmul_then_scale([](const Output<ov::Node>&) -> Output<ov::Node> {
        return std::make_shared<v0::Convert>(std::make_shared<v0::Convert>(scalar(0.7f), ov::element::bf16),
                                             ov::element::f32);
    });
    model_ref = scale_then_matmul(static_cast<float>(ov::bfloat16(0.7f)));
}

TEST_F(GGUFPushScaleBeforeMatMul, ScaleConvertedToZeroIsLeftAlone) {
    // Convert(Convert(0.25f, i32), f32) is 0: the product is zero and must stay zero.
    model = matmul_then_scale([](const Output<ov::Node>&) -> Output<ov::Node> {
        return std::make_shared<v0::Convert>(std::make_shared<v0::Convert>(scalar(0.25f), ov::element::i32),
                                             ov::element::f32);
    });
}

TEST_F(GGUFPushScaleBeforeMatMul, RankIncreasingScaleIsLeftAlone) {
    // A [1,1,1,1] scale on a rank-2 MatMul broadcasts the result to rank 4.
    model = matmul_then_scale(
        [](const Output<ov::Node>&) -> Output<ov::Node> {
            return v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {0.25f});
        },
        false,
        ov::Shape{3, 8});
}

TEST_F(GGUFPushScaleBeforeMatMul, PrecF32MatMulKeepsPrecisionRestriction) {
    // DisablePrecisionConversion is not copyable: the replacement MatMul must carry it deliberately.
    model = matmul_then_scale(constant_scale(0.25f), true);
    model_ref = scale_then_matmul(0.25f, true);
}

TEST_F(GGUFPushScaleBeforeMatMul, GatedProductScalesTheNonSwishFactor) {
    model = gated_ffn(true, true, false);
    model_ref = gated_ffn(true, false, true);
}

TEST_F(GGUFPushScaleBeforeMatMul, GatedProductScalesTheNonSwishFactorSwishSecond) {
    model = gated_ffn(false, true, false);
    model_ref = gated_ffn(false, false, true);
}

TEST_F(GGUFPushScaleBeforeMatMul, MatMulWithAnotherConsumerIsLeftAlone) {
    const auto a = std::make_shared<v0::Parameter>(ov::element::f32, default_input_shape);
    const auto matmul = std::make_shared<v0::MatMul>(a, weights());
    const auto scaled = std::make_shared<v1::Multiply>(matmul, scalar(0.25f));
    const auto outer = std::make_shared<v1::Multiply>(scaled, matmul);
    model = std::make_shared<ov::Model>(ov::OutputVector{outer}, ov::ParameterVector{a});
}

class GGUFPushScaleBeforeMatMulOutOfRange : public GGUFPushScaleBeforeMatMul,
                                            public testing::WithParamInterface<float> {};

TEST_P(GGUFPushScaleBeforeMatMulOutOfRange, ScaleIsLeftAlone) {
    model = matmul_then_scale(constant_scale(GetParam()));
}

std::string out_of_range_scale_name(const testing::TestParamInfo<float>& info) {
    static const std::vector<std::string> names{"two", "one", "minus_one", "tiny"};
    return names.at(info.index);
}

INSTANTIATE_TEST_SUITE_P(GGUFPushScaleBeforeMatMul,
                         GGUFPushScaleBeforeMatMulOutOfRange,
                         testing::Values(2.0f, 1.0f, -1.0f, 0.001f),
                         out_of_range_scale_name);

}  // namespace

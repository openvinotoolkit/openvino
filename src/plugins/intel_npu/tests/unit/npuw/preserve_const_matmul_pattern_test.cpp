// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/pass/manager.hpp"
#include "npuw_transformations/insert_vocab_sub128.hpp"
#include "partitioning/patterns/opt.hpp"

namespace {

using ResultNodes = std::vector<std::shared_ptr<ov::op::v0::Constant>>;

// Build the subgraph matched by PreserveConstDictMatMulAsymm:
//   Const(W:u8) -> Convert(f16) ------+
//   Const(Z:u8) -> Convert(f16) -> Subtract -> Multiply -> [Convert(f32) ->] MatMul -> Result
//   Const(S:f16) ----------------------------+
//   Parameter(act:f32) -------------------------------------------->
// The Convert between Multiply and MatMul is optional (convert_before_matmul controls it).
struct SubgraphNodes {
    std::shared_ptr<ov::op::v0::Constant> qweight;
    std::shared_ptr<ov::op::v0::Constant> qzerop;
    std::shared_ptr<ov::op::v0::Constant> qcoeff;
    std::shared_ptr<ov::Model> model;
};

SubgraphNodes build_asymm_matmul_subgraph(const ov::Shape& weight_shape,
                                          const ov::element::Type& weight_type,
                                          const ov::Shape& zerop_shape,
                                          const ov::Shape& scale_shape,
                                          bool transpose_b,
                                          bool convert_before_matmul = true,
                                          std::optional<float> weight_shift = std::nullopt,
                                          std::optional<float> zerop_shift = std::nullopt) {
    auto qweight = std::make_shared<ov::op::v0::Constant>(weight_type, weight_shape, 0);
    auto qzerop = std::make_shared<ov::op::v0::Constant>(weight_type, zerop_shape, 0);
    // When there is no Convert after Multiply, Multiply must produce f32 directly, which
    // requires scale (qcoeff) to be f32 — matching real onnx-converted model behaviour.
    const auto scale_type = convert_before_matmul ? ov::element::f16 : ov::element::f32;
    auto qcoeff = std::make_shared<ov::op::v0::Constant>(scale_type, scale_shape, 1.0f);

    // When convert_before_matmul=true (optimum-intel style):
    //   u8 → Convert(f16) → Subtract → Multiply(f16) → Convert(f32) → MatMul(f32)
    //   scale (qcoeff) is f16
    // When convert_before_matmul=false (onnx-converted style):
    //   u8 → Convert(f32) → Subtract → Multiply(f32) → MatMul(f32)  [no final Convert]
    //   scale (qcoeff) is f32
    const auto mid_type = convert_before_matmul ? ov::element::f16 : ov::element::f32;
    auto cvtw = std::make_shared<ov::op::v0::Convert>(qweight, mid_type);
    auto cvtz = std::make_shared<ov::op::v0::Convert>(qzerop, mid_type);
    ov::Output<ov::Node> shifted_weight = cvtw;
    ov::Output<ov::Node> shifted_zerop = cvtz;
    if (weight_shift.has_value()) {
        auto shift = ov::op::v0::Constant::create(mid_type, ov::Shape{}, {weight_shift.value()});
        shifted_weight = std::make_shared<ov::op::v1::Subtract>(cvtw, shift);
        if (weight_shift.value() == 128.0f) {
            shifted_weight.get_node_shared_ptr()->get_rt_info()[ov::npuw::NPUW_SUB128_SHIFT_RT_INFO] = true;
        }
    }
    if (zerop_shift.has_value()) {
        auto shift = ov::op::v0::Constant::create(mid_type, ov::Shape{}, {zerop_shift.value()});
        shifted_zerop = std::make_shared<ov::op::v1::Subtract>(cvtz, shift);
        if (zerop_shift.value() == 128.0f) {
            shifted_zerop.get_node_shared_ptr()->get_rt_info()[ov::npuw::NPUW_SUB128_SHIFT_RT_INFO] = true;
        }
    }
    auto sub = std::make_shared<ov::op::v1::Subtract>(shifted_weight, shifted_zerop);
    auto mul = std::make_shared<ov::op::v1::Multiply>(sub, qcoeff);

    std::shared_ptr<ov::Node> mm_weight_input;
    if (convert_before_matmul) {
        mm_weight_input = std::make_shared<ov::op::v0::Convert>(mul, ov::element::f32);
    } else {
        mm_weight_input = mul;
    }

    const size_t IC = transpose_b ? weight_shape[1] : weight_shape[0];
    auto act = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, IC});

    auto mm = std::make_shared<ov::op::v0::MatMul>(act, mm_weight_input, false, transpose_b);
    auto result = std::make_shared<ov::op::v0::Result>(mm);

    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{act});
    return {qweight, qzerop, qcoeff, model};
}

void run_preserve_pattern(std::shared_ptr<ov::Model>& model, ResultNodes& to_keep) {
    ov::pass::Manager manager;
    using namespace ov::npuw::patterns::opt;
    Context ctx(model, 0);
    ctx.mm_gate = false;
    manager.register_pass<PreserveConstDictMatMulAsymm>(std::ref(ctx), std::ref(to_keep));
    manager.run_passes(model);
}

// ─────────────────────────────────────────────
// Test 1: Standard layout [OC, IC] + scale [OC, 1] + transpose_b=true → 3 consts kept
// ─────────────────────────────────────────────
TEST(OptPatterns, StandardLayout_MatchesAndPreservesConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] =
        build_asymm_matmul_subgraph(weight_shape, ov::element::u8, weight_shape, scale_shape, /*transpose_b=*/true);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    ASSERT_EQ(to_keep.size(), 3u);
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qweight) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qzerop) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qcoeff) != to_keep.end());
}

// ─────────────────────────────────────────────
// Test 2: Pre-transposed layout [IC, OC] + scale [1, OC] + transpose_b=false → 3 consts kept
// ─────────────────────────────────────────────
TEST(OptPatterns, PreTransposedLayout_MatchesAndPreservesConsts) {
    const ov::Shape weight_shape{3072, 32064};
    const ov::Shape scale_shape{1, 32064};
    auto [qweight, qzerop, qcoeff, model] =
        build_asymm_matmul_subgraph(weight_shape, ov::element::u8, weight_shape, scale_shape, /*transpose_b=*/false);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    ASSERT_EQ(to_keep.size(), 3u);
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qweight) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qzerop) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qcoeff) != to_keep.end());
}

// ─────────────────────────────────────────────
// Test 3: Wrong scale layout [IC, OC] (per-element, not per-channel) → no match
// ─────────────────────────────────────────────
TEST(OptPatterns, WrongLayout_ScaleNotPerChannel_NoMatch) {
    const ov::Shape weight_shape{3072, 32064};
    const ov::Shape scale_shape{3072, 32064};  // full per-element: neither [OC,1] nor [1,OC]
    auto [qweight, qzerop, qcoeff, model] =
        build_asymm_matmul_subgraph(weight_shape, ov::element::u8, weight_shape, scale_shape, /*transpose_b=*/false);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

// ─────────────────────────────────────────────
// Test 4: Wrong element type (i8 instead of u8) → no match
// ─────────────────────────────────────────────
TEST(OptPatterns, WrongElemType_NotU8_NoMatch) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] =
        build_asymm_matmul_subgraph(weight_shape, ov::element::i8, weight_shape, scale_shape, /*transpose_b=*/true);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

// ─────────────────────────────────────────────
// Test 5: Pre-transposed layout without Convert before MatMul (onnx-exported model pattern)
// ─────────────────────────────────────────────
TEST(OptPatterns, PreTransposedLayout_NoConvert_MatchesAndPreservesConsts) {
    const ov::Shape weight_shape{3072, 32064};
    const ov::Shape scale_shape{1, 32064};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/false,
                                                                        /*convert_before_matmul=*/false);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    ASSERT_EQ(to_keep.size(), 3u);
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qweight) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qzerop) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qcoeff) != to_keep.end());
}

// ─────────────────────────────────────────────
// Test 6: Standard layout without Convert before MatMul
// ─────────────────────────────────────────────
TEST(OptPatterns, StandardLayout_NoConvert_MatchesAndPreservesConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/true,
                                                                        /*convert_before_matmul=*/false);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    ASSERT_EQ(to_keep.size(), 3u);
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qweight) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qzerop) != to_keep.end());
    EXPECT_TRUE(std::find(to_keep.begin(), to_keep.end(), qcoeff) != to_keep.end());
}

TEST(OptPatterns, PairedSub128_DoesNotPreserveConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/true,
                                                                        /*convert_before_matmul=*/true,
                                                                        128.0f,
                                                                        128.0f);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

TEST(OptPatterns, Non128Subtraction_DoesNotPreserveConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/true,
                                                                        /*convert_before_matmul=*/true,
                                                                        127.0f,
                                                                        127.0f);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

TEST(OptPatterns, OneSidedSub128_DoesNotPreserveConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/true,
                                                                        /*convert_before_matmul=*/true,
                                                                        128.0f,
                                                                        std::nullopt);

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

TEST(OptPatterns, UnmarkedSub128_DoesNotPreserveConsts) {
    const ov::Shape weight_shape{32064, 3072};
    const ov::Shape scale_shape{32064, 1};
    auto [qweight, qzerop, qcoeff, model] = build_asymm_matmul_subgraph(weight_shape,
                                                                        ov::element::u8,
                                                                        weight_shape,
                                                                        scale_shape,
                                                                        /*transpose_b=*/true,
                                                                        /*convert_before_matmul=*/true,
                                                                        128.0f,
                                                                        128.0f);

    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v1::Subtract>(node)) {
            node->get_rt_info().erase(ov::npuw::NPUW_SUB128_SHIFT_RT_INFO);
        }
    }

    ResultNodes to_keep;
    run_preserve_pattern(model, to_keep);

    EXPECT_TRUE(to_keep.empty());
}

// ─────────────────────────────────────────────
// Logits softcapping after the vocabulary MatMul (NPUW_MM_GATED):
//   MatMul -> Scale x N -> Tanh -> Multiply -> Result
// The first scale is a Divide, the others are Multiply. One or two scales are supported.
// ─────────────────────────────────────────────
void append_softcap_tail(const std::shared_ptr<ov::Model>& model, std::size_t num_scales) {
    const auto scalar = [](float v) {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {v});
    };
    const auto result = model->get_results().front();
    ov::Output<ov::Node> out = result->input_value(0);
    for (std::size_t i = 1; i < num_scales; ++i) {
        out = std::make_shared<ov::op::v1::Multiply>(out, scalar(0.5f));
    }
    out = std::make_shared<ov::op::v1::Divide>(out, scalar(30.0f));
    out = std::make_shared<ov::op::v0::Tanh>(out);
    out = std::make_shared<ov::op::v1::Multiply>(out, scalar(30.0f));
    result->input(0).replace_source_output(out);
    model->validate_nodes_and_infer_types();
}

class PreserveConstDictMatMulSoftcapTest : public ::testing::TestWithParam<std::size_t> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<std::size_t>& info) {
        return "Scales" + std::to_string(info.param);
    }

protected:
    // Only one or two scales before Tanh are an LM head tail.
    bool expect_match() const {
        return GetParam() <= 2;
    }
};

TEST_P(PreserveConstDictMatMulSoftcapTest, Asymm) {
    const ov::Shape weight_shape{32, 16};
    const ov::Shape scale_shape{32, 1};
    auto [qweight, qzerop, qcoeff, model] =
        build_asymm_matmul_subgraph(weight_shape, ov::element::u8, weight_shape, scale_shape, /*transpose_b=*/true);
    append_softcap_tail(model, GetParam());

    ResultNodes to_keep;
    ov::pass::Manager manager;
    using namespace ov::npuw::patterns::opt;
    Context ctx(model, 0);
    ctx.mm_gate = true;
    manager.register_pass<PreserveConstDictMatMulAsymm>(std::ref(ctx), std::ref(to_keep));
    manager.run_passes(model);

    EXPECT_EQ(to_keep.size(), expect_match() ? 3u : 0u);
}

TEST_P(PreserveConstDictMatMulSoftcapTest, FP8) {
    // Const(W:f8) -> Convert(f16) -> Multiply(S) -> Convert(f32) -> MatMul -> Result
    auto qweight = std::make_shared<ov::op::v0::Constant>(ov::element::f8e4m3, ov::Shape{32, 16}, 0);
    auto qcoeff = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, 1}, 1.0f);
    auto cvtw = std::make_shared<ov::op::v0::Convert>(qweight, ov::element::f16);
    auto mul = std::make_shared<ov::op::v1::Multiply>(cvtw, qcoeff);
    auto cvtm = std::make_shared<ov::op::v0::Convert>(mul, ov::element::f32);
    auto act = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto mm = std::make_shared<ov::op::v0::MatMul>(act, cvtm, false, true);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(mm)},
                                             ov::ParameterVector{act});
    append_softcap_tail(model, GetParam());

    ResultNodes to_keep;
    ov::pass::Manager manager;
    using namespace ov::npuw::patterns::opt;
    Context ctx(model, 0);
    ctx.mm_gate = true;
    manager.register_pass<PreserveConstDictMatMulFP8>(std::ref(ctx), std::ref(to_keep));
    manager.run_passes(model);

    EXPECT_EQ(to_keep.size(), expect_match() ? 2u : 0u);
}

TEST_P(PreserveConstDictMatMulSoftcapTest, SliceLastMatmulMultiply) {
    auto act = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8, 16});
    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{32, 16}, 0.0f);
    auto mm = std::make_shared<ov::op::v0::MatMul>(act, weights, false, true);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(mm)},
                                             ov::ParameterVector{act});
    append_softcap_tail(model, GetParam());

    ov::pass::Manager manager;
    manager.register_pass<ov::npuw::patterns::opt::SliceLastMatmulMultiply>();
    manager.run_passes(model);

    // The MatMul reads only the last token.
    EXPECT_EQ(ov::is_type<ov::op::v8::Slice>(mm->input_value(0).get_node()), expect_match());
}

INSTANTIATE_TEST_SUITE_P(LogitsTail,
                         PreserveConstDictMatMulSoftcapTest,
                         ::testing::Values(1, 2, 3),
                         PreserveConstDictMatMulSoftcapTest::getTestCaseName);

}  // namespace

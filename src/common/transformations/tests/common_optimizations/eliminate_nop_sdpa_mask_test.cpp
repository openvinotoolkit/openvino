// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/eliminate_nop_sdpa_mask.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/common_optimizations/moc_transformations.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"

using namespace ov;

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;

std::shared_ptr<v0::Constant> make_nop_const(const element::Type& et, const Shape& shape) {
    if (et == element::boolean) {
        return v0::Constant::create(element::boolean, shape, std::vector<char>(shape_size(shape), 1));
    }
    return v0::Constant::create(et, shape, std::vector<float>(shape_size(shape), 0.0f));
}

struct EliminateFourInputCase {
    std::string name;
    element::Type data_et;
    element::Type mask_et;
    PartialShape q_shape;
    PartialShape k_shape;
    PartialShape v_shape;
    Shape mask_shape;
};

}  // namespace

class EliminateNopSDPAMaskTest : public TransformationTestsF {
public:
    EliminateNopSDPAMaskTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

class EliminateNopSDPAMaskFourInputPositive : public TransformationTestsF,
                                              public testing::WithParamInterface<EliminateFourInputCase> {
public:
    EliminateNopSDPAMaskFourInputPositive() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskFourInputPositive, EliminatesMaskToThreeInputs) {
    const auto& p = GetParam();
    {
        auto q = std::make_shared<v0::Parameter>(p.data_et, p.q_shape);
        auto k = std::make_shared<v0::Parameter>(p.data_et, p.k_shape);
        auto v = std::make_shared<v0::Parameter>(p.data_et, p.v_shape);
        auto mask = make_nop_const(p.mask_et, p.mask_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(p.data_et, p.q_shape);
        auto k = std::make_shared<v0::Parameter>(p.data_et, p.k_shape);
        auto v = std::make_shared<v0::Parameter>(p.data_et, p.v_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskFourInputPositive,
                         testing::Values(EliminateFourInputCase{"bool_all_true_4d_f32",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"bool_all_true_4d_f16",
                                                                element::f16,
                                                                element::boolean,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"bool_all_true_4d_bf16",
                                                                element::bf16,
                                                                element::boolean,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"bool_all_true_scalar",
                                                                element::f16,
                                                                element::boolean,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{}},
                                         EliminateFourInputCase{"bool_all_true_2d",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{2, 6, 32, 64},
                                                                PartialShape{2, 6, 16, 64},
                                                                PartialShape{2, 6, 16, 64},
                                                                Shape{32, 16}},
                                         EliminateFourInputCase{"bool_all_true_3d",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{2, 6, 32, 64},
                                                                PartialShape{2, 6, 32, 64},
                                                                PartialShape{2, 6, 32, 64},
                                                                Shape{6, 32, 32}},
                                         EliminateFourInputCase{"bool_all_true_ones_on_dynamic_qkv",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape::dynamic(4),
                                                                PartialShape::dynamic(4),
                                                                PartialShape::dynamic(4),
                                                                Shape{1, 1, 1, 1}},
                                         EliminateFourInputCase{"f32_all_zero_4d",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"f16_all_zero_4d",
                                                                element::f16,
                                                                element::f16,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"bf16_all_zero_4d",
                                                                element::bf16,
                                                                element::bf16,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{1, 1, 32, 32}},
                                         EliminateFourInputCase{"f64_all_zero_4d",
                                                                element::f64,
                                                                element::f64,
                                                                PartialShape{1, 6, 16, 32},
                                                                PartialShape{1, 6, 16, 32},
                                                                PartialShape{1, 6, 16, 32},
                                                                Shape{1, 1, 16, 16}},
                                         EliminateFourInputCase{"f32_scalar_zero_4_inputs",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{1, 6, 32, 64},
                                                                Shape{}},
                                         EliminateFourInputCase{"cross_input_qkv_batch_broadcast",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{1, 6, 32, 64},
                                                                PartialShape{4, 1, 32, 64},
                                                                PartialShape{1, 1, 32, 64},
                                                                Shape{4, 6, 32, 32}},
                                         EliminateFourInputCase{"different_qkv_ranks_4d_3d",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{2, 6, 32, 64},
                                                                PartialShape{6, 32, 64},
                                                                PartialShape{6, 32, 64},
                                                                Shape{1, 6, 32, 32}}),
                         [](const testing::TestParamInfo<EliminateFourInputCase>& info) {
                             return info.param.name;
                         });

// ----------------------------- Standalone positive tests -----------------------------

TEST_F(EliminateNopSDPAMaskTest, FiveInputs_BoolAllTrueToScalarZero_DepthAnythingPattern) {
    comparator.enable(FunctionsComparator::NAMES);
    const PartialShape qkv_shape{1, 6, 37, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{1, 1, 37, 37});
        auto scale = v0::Constant::create(element::bf16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        sdpa->set_friendly_name("depth_anything_sdpa");
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto zero_mask = v0::Constant::create(element::bf16, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::bf16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        sdpa->set_friendly_name("depth_anything_sdpa");
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, FiveInputs_ScalarBoolTrueToScalarZero) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto zero_mask = v0::Constant::create(element::f16, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, FiveInputs_NonScalarFloatZeroToScalarZero) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto mask = make_nop_const(element::f16, Shape{1, 1, 16, 16});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto zero_mask = v0::Constant::create(element::f16, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, SixInputs_WithScaleAndSink_BoolAllTrueToScalarZero) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    const PartialShape sink_shape{1, 6, 1, 1};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sink = std::make_shared<v0::Parameter>(element::f16, sink_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, sink, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, sink});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto zero_mask = v0::Constant::create(element::f16, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
        auto sink = std::make_shared<v0::Parameter>(element::f16, sink_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, sink, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, sink});
    }
}

TEST_F(EliminateNopSDPAMaskTest, MixedPositiveAndNegativeZeroFloatMask) {
    const PartialShape qkv_shape{1, 4, 2, 8};
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto mask = v0::Constant::create(element::f32, Shape{1, 1, 2, 2}, std::vector<float>{0.0f, -0.0f, -0.0f, 0.0f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, DecompressionConvertOnFloatZeroMask) {
    const PartialShape qkv_shape{1, 4, 16, 32};
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto mask_f16 = make_nop_const(element::f16, Shape{1, 1, 16, 16});
        auto mask_convert = std::make_shared<v0::Convert>(mask_f16, element::f32);
        ov::mark_as_decompression(mask_convert);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask_convert, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, UnfoldedV3BroadcastOfAllTrueConstant) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto scalar_true = make_nop_const(element::boolean, Shape{});
        auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
        auto mask = std::make_shared<v3::Broadcast>(scalar_true, target_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, UnfoldedV1BroadcastWithAxesMapping) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto mask_1d = make_nop_const(element::boolean, Shape{1, 1, 1, 1});
        auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
        auto axes_mapping = v0::Constant::create(element::i64, Shape{4}, {0, 1, 2, 3});
        auto mask = std::make_shared<v1::Broadcast>(mask_1d, target_shape, axes_mapping, op::AutoBroadcastType::NUMPY);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_SymbolicDynamicBroadcastMask) {
    // Dynamic Q/K/V whose sequence lengths match a broadcasted all-true mask via shape symbols.
    const PartialShape q_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    const PartialShape k_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);

        auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
        auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
        auto axis = v0::Constant::create(element::i64, Shape{}, {0});
        auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
        auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
        auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
        auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
        auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
        auto scalar_true = make_nop_const(element::boolean, Shape{});
        auto mask = std::make_shared<v3::Broadcast>(scalar_true, mask_target_shape);

        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, SharedMaskConstantUsedByOtherConsumerIsPreserved) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(
            ResultVector{std::make_shared<v0::Result>(sdpa), std::make_shared<v0::Result>(mask)},
            ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(
            ResultVector{std::make_shared<v0::Result>(sdpa), std::make_shared<v0::Result>(mask)},
            ParameterVector{q, k, v});
    }
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_MOCTransformationsFoldsAndEliminatesExportedMask) {
    // Reproduces the transformers torch.export pattern:
    //   (Range(0, S, 1) >= 0) -> Broadcast([1, 1, S, S]) -> SDPA(Q, K, V, mask, scale, causal=false)
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto range = std::make_shared<v4::Range>(v0::Constant::create(element::i64, Shape{}, {0}),
                                                 v0::Constant::create(element::i64, Shape{}, {16}),
                                                 v0::Constant::create(element::i64, Shape{}, {1}),
                                                 element::i64);
        auto ge = std::make_shared<v1::GreaterEqual>(range, v0::Constant::create(element::i64, Shape{}, {0}));
        auto mask = std::make_shared<v3::Broadcast>(ge, v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16}));
        auto scale = v0::Constant::create(element::bf16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.register_pass<ov::pass::MOCTransformations>(true, false);
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::bf16, qkv_shape);
        auto zero_mask = v0::Constant::create(element::bf16, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::bf16, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_MOCTransformationsEliminatesDynamicSymbolicMask) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    const PartialShape q_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    const PartialShape k_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);

        auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
        auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
        auto axis = v0::Constant::create(element::i64, Shape{}, {0});
        auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
        auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
        auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
        auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
        auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
        auto scalar_true = make_nop_const(element::boolean, Shape{});
        auto mask = std::make_shared<v3::Broadcast>(scalar_true, mask_target_shape);

        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.register_pass<ov::pass::MOCTransformations>(false, false);
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST(EliminateNopSDPAMaskIdempotency, SecondRunReturnsFalse) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
    auto model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});

    ov::pass::GraphRewrite rewrite;
    rewrite.add_matcher<ov::pass::EliminateNopSDPAMask>();
    EXPECT_TRUE(rewrite.run_on_model(model));
    EXPECT_FALSE(rewrite.run_on_model(model));
}

// ----------------------------- Negative tests (must NOT fire) -----------------------------

TEST_F(EliminateNopSDPAMaskTest, Negative_BoolMaskWithFalseElement) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    std::vector<char> vals(16, 1);
    vals.back() = 0;
    auto mask = v0::Constant::create(element::boolean, Shape{1, 1, 4, 4}, vals);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_FloatMaskWithNonZeroElement) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    std::vector<float> vals(16, 0.0f);
    vals[5] = -std::numeric_limits<float>::infinity();
    auto mask = v0::Constant::create(element::f32, Shape{1, 1, 4, 4}, vals);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_FloatMaskWithNaN) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    std::vector<float> vals(16, 0.0f);
    vals[0] = std::numeric_limits<float>::quiet_NaN();
    auto mask = v0::Constant::create(element::f32, Shape{1, 1, 4, 4}, vals);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_F64SmallNonZeroDoesNotUnderflow) {
    const PartialShape qkv_shape{1, 2, 2, 8};
    auto q = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    std::vector<double> vals{0.0, 1e-300, 0.0, 0.0};
    auto mask = v0::Constant::create(element::f64, Shape{1, 1, 2, 2}, vals);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_BoolTrueConvertedToFloat) {
    // Convert(bool(true) -> f32) produces 1.0f, not 0.0f.
    const PartialShape qkv_shape{1, 6, 4, 16};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto mask_bool = make_nop_const(element::boolean, Shape{1, 1, 4, 4});
    auto mask_f32 = std::make_shared<v0::Convert>(mask_bool, element::f32);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask_f32, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_CausalSDPA) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, true);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_DynamicMaskParameter) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = std::make_shared<v0::Parameter>(element::boolean, PartialShape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, mask});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_BatchBroadcast) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{4, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_HeadBroadcast) {
    const PartialShape qkv_shape{1, 1, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto mask = make_nop_const(element::f32, Shape{1, 6, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_QuerySeqBroadcast) {
    auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 1, 64});
    auto k = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 16, 64});
    auto v = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 16, 64});
    auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_KeySeqBroadcast) {
    auto q = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 16, 64});
    auto k = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 1, 64});
    auto v = std::make_shared<v0::Parameter>(element::f32, PartialShape{1, 6, 1, 64});
    auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_RankExpansion) {
    const PartialShape qkv_shape{6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Negative_DynamicQKVWithNonOneStaticMask) {
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_DifferentSymbolBroadcastMask) {
    const PartialShape q_shape{1, 6, Dimension::dynamic(), 64};
    const PartialShape other_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, q_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, q_shape);
    auto other = std::make_shared<v0::Parameter>(element::f16, other_shape);

    auto other_shape_of = std::make_shared<v3::ShapeOf>(other);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
    auto m_dim = std::make_shared<v8::Gather>(other_shape_of, seq_idx, axis);
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, m_dim, m_dim}, 0);
    auto scalar_true = make_nop_const(element::boolean, Shape{});
    auto mask = std::make_shared<v3::Broadcast>(scalar_true, mask_target_shape);

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, other});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(EliminateNopSDPAMaskTest, Negative_AlreadyCanonicalScalarZeroWithScale) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
    auto zero_mask = v0::Constant::create(element::f32, Shape{}, {0.0f});
    auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

// ----------------------------- Broadcast compatibility & dynamic-type regressions -----------------------------

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_NumpyBroadcastNonUnitConstToDynamicTarget) {
    // [16, 16] all-true constant broadcast in NUMPY mode to [1, 1, Q[-2], K[-2]] fails at runtime
    // when sequence lengths are e.g. 8, so the Broadcast must NOT be eliminated.
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);

    auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
    auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
    auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
    auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
    auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
    auto mask = std::make_shared<v3::Broadcast>(non_unit_true, mask_target_shape, op::BroadcastType::NUMPY);

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_BidirectionalBroadcastNonUnitConstToDynamicTarget) {
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);

    auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
    auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
    auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
    auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
    auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
    auto mask = std::make_shared<v3::Broadcast>(non_unit_true, mask_target_shape, op::BroadcastType::BIDIRECTIONAL);

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_PdpdBroadcastNonUnitConstToDynamicTarget) {
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);

    auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
    auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
    auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
    auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
    auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
    auto mask = std::make_shared<v3::Broadcast>(non_unit_true,
                                                mask_target_shape,
                                                op::BroadcastModeSpec(op::BroadcastType::PDPD, -1));

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_ExplicitBroadcastNonUnitConstToDynamicTarget) {
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);

    auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
    auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
    auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
    auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
    auto axes_mapping = v0::Constant::create(element::i64, Shape{2}, {2, 3});
    auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
    auto mask =
        std::make_shared<v3::Broadcast>(non_unit_true, mask_target_shape, axes_mapping, op::BroadcastType::EXPLICIT);

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(EliminateNopSDPAMaskTest, Negative_ExplicitBroadcastDynamicAxesMapping) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto axes_mapping = std::make_shared<v0::Parameter>(element::i64, Shape{2});
    auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
    auto unit_true = make_nop_const(element::boolean, Shape{1, 1});
    auto mask = std::make_shared<v3::Broadcast>(unit_true, target_shape, axes_mapping, op::BroadcastType::EXPLICIT);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, axes_mapping});
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_ExplicitBroadcastScalarWithDynamicMappedAxis) {
    const PartialShape qkv_shape{Dimension::dynamic(), 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);

    auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto batch_idx = v0::Constant::create(element::i64, Shape{1}, {0});
    auto b_dim = std::make_shared<v8::Gather>(q_shape_of, batch_idx, axis);
    auto rest = v0::Constant::create(element::i64, Shape{3}, {1, 16, 16});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{b_dim, rest}, 0);
    auto axes_mapping = v0::Constant::create(element::i64, Shape{1}, {0});
    auto scalar_true = make_nop_const(element::boolean, Shape{});
    auto mask =
        std::make_shared<v3::Broadcast>(scalar_true, mask_target_shape, axes_mapping, op::BroadcastType::EXPLICIT);

    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::SymbolicPropagation>();
    manager.register_pass<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Positive_ExplicitBroadcastOnesToDynamicSymbolicTarget) {
    const PartialShape q_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    const PartialShape k_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);

        auto q_shape_of = std::make_shared<v3::ShapeOf>(q);
        auto k_shape_of = std::make_shared<v3::ShapeOf>(k);
        auto axis = v0::Constant::create(element::i64, Shape{}, {0});
        auto seq_idx = v0::Constant::create(element::i64, Shape{1}, {2});
        auto l_dim = std::make_shared<v8::Gather>(q_shape_of, seq_idx, axis);
        auto s_dim = std::make_shared<v8::Gather>(k_shape_of, seq_idx, axis);
        auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
        auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{ones, l_dim, s_dim}, 0);
        auto axes_mapping = v0::Constant::create(element::i64, Shape{2}, {2, 3});
        auto unit_true = make_nop_const(element::boolean, Shape{1, 1});
        auto mask =
            std::make_shared<v3::Broadcast>(unit_true, mask_target_shape, axes_mapping, op::BroadcastType::EXPLICIT);

        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, Positive_NumpyBroadcastStaticMatchingNonUnitConst) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
        auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
        auto mask = std::make_shared<v3::Broadcast>(non_unit_true, target_shape, op::BroadcastType::NUMPY);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, Negative_DynamicTypedQKVWithFloatZeroMask_FourInputs) {
    // Original SDPA infers f32 output from the f32 mask; removing it would lose the f32 output type.
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
    auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, Positive_DynamicTypedQKVWithBoolTrueMask_FourInputs) {
    // Boolean mask does not constrain SDPA output element type (stays dynamic), so removal preserves it.
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, Positive_DynamicTypedQKVWithFloatZeroMaskAndScale_FiveInputs) {
    // Replacing the f32 mask with scalar f32 0.0 keeps the f32 output element type.
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
        auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto zero_mask = v0::Constant::create(element::f32, Shape{}, {0.0f});
        auto scale = v0::Constant::create(element::f32, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, Positive_MixedDynamicAndStaticQKVWithFloatZeroMask_FourInputs) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto mask = make_nop_const(element::f32, Shape{1, 1, 16, 16});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f32, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::dynamic, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

TEST_F(EliminateNopSDPAMaskTest, Negative_F64AllIdenticalSmallNonZero) {
    const PartialShape qkv_shape{1, 2, 2, 8};
    auto q = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f64, qkv_shape);
    std::vector<double> vals{1e-300, 1e-300, 1e-300, 1e-300};
    auto mask = v0::Constant::create(element::f64, Shape{1, 1, 2, 2}, vals);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

TEST_F(EliminateNopSDPAMaskTest, MixedPositiveAndNegativeZeroF16Mask) {
    const PartialShape qkv_shape{1, 4, 2, 8};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto mask = v0::Constant::create(element::f16, Shape{1, 1, 2, 2}, std::vector<float>{0.0f, -0.0f, -0.0f, 0.0f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

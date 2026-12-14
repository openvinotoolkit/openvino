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
#include "transformations/common_optimizations/common_optimizations.hpp"
#include "transformations/common_optimizations/moc_transformations.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/symbolic_transformations/symbol_optimization.hpp"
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

std::shared_ptr<ov::Model> getModelRef3Input(const element::Type& q_et,
                                             const element::Type& k_et,
                                             const element::Type& v_et,
                                             const PartialShape& q_shape,
                                             const PartialShape& k_shape,
                                             const PartialShape& v_shape) {
    auto q = std::make_shared<v0::Parameter>(q_et, q_shape);
    auto k = std::make_shared<v0::Parameter>(k_et, k_shape);
    auto v = std::make_shared<v0::Parameter>(v_et, v_shape);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, false);
    return std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

std::shared_ptr<ov::Model> getModelRef3Input(const element::Type& data_et,
                                             const PartialShape& q_shape,
                                             const PartialShape& k_shape,
                                             const PartialShape& v_shape) {
    return getModelRef3Input(data_et, data_et, data_et, q_shape, k_shape, v_shape);
}

std::shared_ptr<ov::Model> getModel4Input(const element::Type& data_et,
                                          const PartialShape& q_shape,
                                          const PartialShape& k_shape,
                                          const PartialShape& v_shape,
                                          const Output<Node>& mask,
                                          bool causal = false,
                                          ParameterVector extra_params = {}) {
    auto q = std::make_shared<v0::Parameter>(data_et, q_shape);
    auto k = std::make_shared<v0::Parameter>(data_et, k_shape);
    auto v = std::make_shared<v0::Parameter>(data_et, v_shape);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, causal);
    ParameterVector params{q, k, v};
    params.insert(params.end(), extra_params.begin(), extra_params.end());
    return std::make_shared<ov::Model>(OutputVector{sdpa}, params);
}

Output<Node> gather_dim(const Output<Node>& tensor, int64_t dim_idx) {
    auto shape_of = std::make_shared<v3::ShapeOf>(tensor);
    auto axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto idx = v0::Constant::create(element::i64, Shape{1}, {dim_idx});
    return std::make_shared<v8::Gather>(shape_of, idx, axis);
}

Output<Node> make_dynamic_seq_broadcast_mask(const Output<Node>& l_src,
                                             const Output<Node>& s_src,
                                             const Shape& const_shape,
                                             const op::BroadcastModeSpec& mode,
                                             const std::vector<int64_t>& axes_mapping = {}) {
    auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
    auto target_shape = std::make_shared<v0::Concat>(OutputVector{ones, gather_dim(l_src, 2), gather_dim(s_src, 2)}, 0);
    auto mask_const = make_nop_const(element::boolean, const_shape);
    if (mode.m_type == op::BroadcastType::EXPLICIT) {
        auto axes_const = v0::Constant::create(element::i64, Shape{axes_mapping.size()}, axes_mapping);
        return std::make_shared<v3::Broadcast>(mask_const, target_shape, axes_const, mode);
    }
    return std::make_shared<v3::Broadcast>(mask_const, target_shape, mode);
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

struct DynamicBroadcastCase {
    std::string name;
    op::BroadcastModeSpec mode;
    std::vector<int64_t> axes_mapping = {};
};

enum class BoundedMaskAxis { L, S, Batch };

struct BoundedDimNegativeCase {
    std::string name;
    PartialShape q_shape;
    PartialShape k_shape;
    PartialShape v_shape;
    PartialShape other_shape;
    BoundedMaskAxis axis;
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
    model = getModel4Input(p.data_et, p.q_shape, p.k_shape, p.v_shape, make_nop_const(p.mask_et, p.mask_shape));
    model_ref = getModelRef3Input(p.data_et, p.q_shape, p.k_shape, p.v_shape);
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

struct EliminateFiveInputCase {
    std::string name;
    element::Type data_et;
    element::Type mask_et;
    element::Type scale_et;
    PartialShape qkv_shape;
    Shape mask_shape;
};

class EliminateNopSDPAMaskFiveInputPositive : public TransformationTestsF,
                                              public testing::WithParamInterface<EliminateFiveInputCase> {
public:
    EliminateNopSDPAMaskFiveInputPositive() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::NAMES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskFiveInputPositive, CollapsesMaskToScalarZero) {
    const auto& p = GetParam();
    const std::string friendly_name = "sdpa_" + p.name;
    {
        auto q = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto k = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto v = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto mask = make_nop_const(p.mask_et, p.mask_shape);
        auto scale = v0::Constant::create(p.scale_et, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
        sdpa->set_friendly_name(friendly_name);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
    {
        auto q = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto k = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto v = std::make_shared<v0::Parameter>(p.data_et, p.qkv_shape);
        auto zero_mask = v0::Constant::create(p.scale_et, Shape{}, {0.0f});
        auto scale = v0::Constant::create(p.scale_et, Shape{}, {0.125f});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale, false);
        sdpa->set_friendly_name(friendly_name);
        model_ref = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
    }
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskFiveInputPositive,
                         testing::Values(EliminateFiveInputCase{"bool_all_true_4d_bf16_depth_anything",
                                                                element::bf16,
                                                                element::boolean,
                                                                element::bf16,
                                                                PartialShape{1, 6, 37, 64},
                                                                Shape{1, 1, 37, 37}},
                                         EliminateFiveInputCase{"scalar_bool_true_f16",
                                                                element::f16,
                                                                element::boolean,
                                                                element::f16,
                                                                PartialShape{1, 6, 16, 64},
                                                                Shape{}},
                                         EliminateFiveInputCase{"non_scalar_float_zero_f16",
                                                                element::f16,
                                                                element::f16,
                                                                element::f16,
                                                                PartialShape{1, 6, 16, 64},
                                                                Shape{1, 1, 16, 16}},
                                         EliminateFiveInputCase{"dynamic_typed_qkv_float_zero_f32",
                                                                element::dynamic,
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 6, 16, 64},
                                                                Shape{1, 1, 16, 16}}),
                         [](const testing::TestParamInfo<EliminateFiveInputCase>& info) {
                             return info.param.name;
                         });

// ----------------------------- Standalone positive tests -----------------------------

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

class EliminateNopSDPAMaskMixedZeroPositive : public TransformationTestsF,
                                              public testing::WithParamInterface<element::Type> {
public:
    EliminateNopSDPAMaskMixedZeroPositive() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskMixedZeroPositive, EliminatesMixedSignedZeroMask) {
    const auto et = GetParam();
    const PartialShape qkv_shape{1, 4, 2, 8};
    auto mask = v0::Constant::create(et, Shape{1, 1, 2, 2}, std::vector<float>{0.0f, -0.0f, -0.0f, 0.0f});
    model = getModel4Input(et, qkv_shape, qkv_shape, qkv_shape, mask);
    model_ref = getModelRef3Input(et, qkv_shape, qkv_shape, qkv_shape);
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskMixedZeroPositive,
                         testing::Values(element::f32, element::f16),
                         [](const testing::TestParamInfo<element::Type>& info) {
                             return info.param.get_type_name();
                         });

TEST_F(EliminateNopSDPAMaskTest, DecompressionConvertOnFloatZeroMask) {
    const PartialShape qkv_shape{1, 4, 16, 32};
    auto mask_f16 = make_nop_const(element::f16, Shape{1, 1, 16, 16});
    auto mask_convert = std::make_shared<v0::Convert>(mask_f16, element::f32);
    ov::mark_as_decompression(mask_convert);
    model = getModel4Input(element::f32, qkv_shape, qkv_shape, qkv_shape, mask_convert);
    model_ref = getModelRef3Input(element::f32, qkv_shape, qkv_shape, qkv_shape);
}

TEST_F(EliminateNopSDPAMaskTest, UnfoldedV3BroadcastOfAllTrueConstant) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto scalar_true = make_nop_const(element::boolean, Shape{});
    auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
    auto mask = std::make_shared<v3::Broadcast>(scalar_true, target_shape);
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask);
    model_ref = getModelRef3Input(element::f16, qkv_shape, qkv_shape, qkv_shape);
}

TEST_F(EliminateNopSDPAMaskTest, UnfoldedV1BroadcastWithAxesMapping) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto mask_1d = make_nop_const(element::boolean, Shape{1, 1, 1, 1});
    auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
    auto axes_mapping = v0::Constant::create(element::i64, Shape{4}, {0, 1, 2, 3});
    auto mask = std::make_shared<v1::Broadcast>(mask_1d, target_shape, axes_mapping, op::AutoBroadcastType::NUMPY);
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask);
    model_ref = getModelRef3Input(element::f16, qkv_shape, qkv_shape, qkv_shape);
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_SymbolicDynamicBroadcastMask) {
    // Dynamic Q/K/V whose sequence lengths match a broadcasted all-true mask via shape symbols.
    const PartialShape q_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    const PartialShape k_shape{Dimension::dynamic(), 6, Dimension::dynamic(), 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto mask = make_dynamic_seq_broadcast_mask(q, k, Shape{}, op::BroadcastType::NUMPY);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
    model_ref = getModelRef3Input(element::f16, q_shape, k_shape, k_shape);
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
        auto mask = make_dynamic_seq_broadcast_mask(q, k, Shape{}, op::BroadcastType::NUMPY);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.register_pass<ov::pass::MOCTransformations>(false, false);
    }
    model_ref = getModelRef3Input(element::f16, q_shape, k_shape, k_shape);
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

class EliminateNopSDPAMaskShapeNegative : public TransformationTestsF,
                                          public testing::WithParamInterface<EliminateFourInputCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskShapeNegative, KeepsShapeExpandingOrUnprovenMask) {
    const auto& p = GetParam();
    model = getModel4Input(p.data_et, p.q_shape, p.k_shape, p.v_shape, make_nop_const(p.mask_et, p.mask_shape));
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskShapeNegative,
                         testing::Values(EliminateFourInputCase{"batch_broadcast",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                Shape{4, 1, 16, 16}},
                                         EliminateFourInputCase{"head_broadcast",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 1, 16, 64},
                                                                PartialShape{1, 1, 16, 64},
                                                                PartialShape{1, 1, 16, 64},
                                                                Shape{1, 6, 16, 16}},
                                         EliminateFourInputCase{"query_seq_broadcast",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 6, 1, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                Shape{1, 1, 16, 16}},
                                         EliminateFourInputCase{"key_seq_broadcast",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 1, 64},
                                                                PartialShape{1, 6, 1, 64},
                                                                Shape{1, 1, 16, 16}},
                                         EliminateFourInputCase{"rank_expansion",
                                                                element::f32,
                                                                element::f32,
                                                                PartialShape{6, 16, 64},
                                                                PartialShape{6, 16, 64},
                                                                PartialShape{6, 16, 64},
                                                                Shape{1, 1, 16, 16}},
                                         EliminateFourInputCase{"dynamic_qkv_with_non_one_static_mask",
                                                                element::f32,
                                                                element::boolean,
                                                                PartialShape{1, 6, Dimension::dynamic(), 64},
                                                                PartialShape{1, 6, Dimension::dynamic(), 64},
                                                                PartialShape{1, 6, Dimension::dynamic(), 64},
                                                                Shape{1, 1, 16, 16}}),
                         [](const testing::TestParamInfo<EliminateFourInputCase>& info) {
                             return info.param.name;
                         });

TEST_F(EliminateNopSDPAMaskTest, Negative_BoolMaskWithFalseElement) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    std::vector<char> vals(16, 1);
    vals.back() = 0;
    auto mask = v0::Constant::create(element::boolean, Shape{1, 1, 4, 4}, vals);
    model = getModel4Input(element::f32, qkv_shape, qkv_shape, qkv_shape, mask);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_FloatMaskWithNonZeroElement) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    std::vector<float> vals(16, 0.0f);
    vals[5] = -std::numeric_limits<float>::infinity();
    auto mask = v0::Constant::create(element::f32, Shape{1, 1, 4, 4}, vals);
    model = getModel4Input(element::f32, qkv_shape, qkv_shape, qkv_shape, mask);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_FloatMaskWithNaN) {
    const PartialShape qkv_shape{1, 6, 4, 16};
    std::vector<float> vals(16, 0.0f);
    vals[0] = std::numeric_limits<float>::quiet_NaN();
    auto mask = v0::Constant::create(element::f32, Shape{1, 1, 4, 4}, vals);
    model = getModel4Input(element::f32, qkv_shape, qkv_shape, qkv_shape, mask);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_F64SmallNonZeroDoesNotUnderflow) {
    const PartialShape qkv_shape{1, 2, 2, 8};
    std::vector<double> vals{0.0, 1e-300, 0.0, 0.0};
    auto mask = v0::Constant::create(element::f64, Shape{1, 1, 2, 2}, vals);
    model = getModel4Input(element::f64, qkv_shape, qkv_shape, qkv_shape, mask);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_F64AllIdenticalSmallNonZero) {
    const PartialShape qkv_shape{1, 2, 2, 8};
    std::vector<double> vals{1e-300, 1e-300, 1e-300, 1e-300};
    auto mask = v0::Constant::create(element::f64, Shape{1, 1, 2, 2}, vals);
    model = getModel4Input(element::f64, qkv_shape, qkv_shape, qkv_shape, mask);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_BoolTrueConvertedToFloat) {
    // Convert(bool(true) -> f32) produces 1.0f, not 0.0f.
    const PartialShape qkv_shape{1, 6, 4, 16};
    auto mask_bool = make_nop_const(element::boolean, Shape{1, 1, 4, 4});
    auto mask_f32 = std::make_shared<v0::Convert>(mask_bool, element::f32);
    model = getModel4Input(element::f32, qkv_shape, qkv_shape, qkv_shape, mask_f32);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_CausalSDPA) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask, /*causal=*/true);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_DynamicMaskParameter) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto mask = std::make_shared<v0::Parameter>(element::boolean, PartialShape{1, 1, 16, 16});
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask, /*causal=*/false, {mask});
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_DifferentSymbolBroadcastMask) {
    const PartialShape q_shape{1, 6, Dimension::dynamic(), 64};
    const PartialShape other_shape{1, 6, Dimension::dynamic(), 64};
    auto other = std::make_shared<v0::Parameter>(element::f16, other_shape);
    auto mask = make_dynamic_seq_broadcast_mask(other, other, Shape{}, op::BroadcastType::NUMPY);
    model = getModel4Input(element::f16, q_shape, q_shape, q_shape, mask, /*causal=*/false, {other});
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

class EliminateNopSDPAMaskDynamicBroadcastNonUnitNegative : public TransformationTestsF,
                                                            public testing::WithParamInterface<DynamicBroadcastCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskDynamicBroadcastNonUnitNegative, KeepsNonUnitBroadcastToDynamicTarget) {
    // [16, 16] all-true constant broadcast to [1, 1, Q[-2], K[-2]] fails at runtime
    // when sequence lengths are e.g. 8, so the Broadcast must NOT be eliminated.
    const auto& p = GetParam();
    const PartialShape qkv_shape{1, 6, Dimension::dynamic(), 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_dynamic_seq_broadcast_mask(q, k, Shape{16, 16}, p.mode, p.axes_mapping);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskDynamicBroadcastNonUnitNegative,
                         testing::Values(DynamicBroadcastCase{"numpy", op::BroadcastType::NUMPY},
                                         DynamicBroadcastCase{"bidirectional", op::BroadcastType::BIDIRECTIONAL},
                                         DynamicBroadcastCase{"pdpd",
                                                              op::BroadcastModeSpec(op::BroadcastType::PDPD, -1)},
                                         DynamicBroadcastCase{"explicit", op::BroadcastType::EXPLICIT, {2, 3}}),
                         [](const testing::TestParamInfo<DynamicBroadcastCase>& info) {
                             return info.param.name;
                         });

TEST_F(EliminateNopSDPAMaskTest, Negative_ExplicitBroadcastDynamicAxesMapping) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto axes_mapping = std::make_shared<v0::Parameter>(element::i64, Shape{2});
    auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
    auto unit_true = make_nop_const(element::boolean, Shape{1, 1});
    auto mask = std::make_shared<v3::Broadcast>(unit_true, target_shape, axes_mapping, op::BroadcastType::EXPLICIT);
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask, /*causal=*/false, {axes_mapping});
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Negative_ExplicitBroadcastScalarWithDynamicMappedAxis) {
    const PartialShape qkv_shape{Dimension::dynamic(), 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto rest = v0::Constant::create(element::i64, Shape{3}, {1, 16, 16});
    auto mask_target_shape = std::make_shared<v0::Concat>(OutputVector{gather_dim(q, 0), rest}, 0);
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
        auto mask = make_dynamic_seq_broadcast_mask(q, k, Shape{1, 1}, op::BroadcastType::EXPLICIT, {2, 3});
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
    model_ref = getModelRef3Input(element::f16, q_shape, k_shape, k_shape);
}

TEST_F(EliminateNopSDPAMaskTest, Positive_NumpyBroadcastStaticMatchingNonUnitConst) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto non_unit_true = make_nop_const(element::boolean, Shape{16, 16});
    auto target_shape = v0::Constant::create(element::i64, Shape{4}, {1, 1, 16, 16});
    auto mask = std::make_shared<v3::Broadcast>(non_unit_true, target_shape, op::BroadcastType::NUMPY);
    model = getModel4Input(element::f16, qkv_shape, qkv_shape, qkv_shape, mask);
    model_ref = getModelRef3Input(element::f16, qkv_shape, qkv_shape, qkv_shape);
}

TEST_F(EliminateNopSDPAMaskTest, Negative_DynamicTypedQKVWithFloatZeroMask_FourInputs) {
    // Original SDPA infers f32 output from the f32 mask; removing it would lose the f32 output type.
    const PartialShape qkv_shape{1, 6, 16, 64};
    model = getModel4Input(element::dynamic,
                           qkv_shape,
                           qkv_shape,
                           qkv_shape,
                           make_nop_const(element::f32, Shape{1, 1, 16, 16}));
}

TEST_F(EliminateNopSDPAMaskTest, Positive_DynamicTypedQKVWithBoolTrueMask_FourInputs) {
    // Boolean mask does not constrain SDPA output element type (stays dynamic), so removal preserves it.
    const PartialShape qkv_shape{1, 6, 16, 64};
    model = getModel4Input(element::dynamic,
                           qkv_shape,
                           qkv_shape,
                           qkv_shape,
                           make_nop_const(element::boolean, Shape{1, 1, 16, 16}));
    model_ref = getModelRef3Input(element::dynamic, qkv_shape, qkv_shape, qkv_shape);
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
    model_ref = getModelRef3Input(element::f32, element::dynamic, element::dynamic, qkv_shape, qkv_shape, qkv_shape);
}

// ----------------------------- Bounded dynamic dimension regressions -----------------------------

class EliminateNopSDPAMaskBoundedDimNegative : public TransformationTestsF,
                                               public testing::WithParamInterface<BoundedDimNegativeCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::ApplySymbolEquivalence>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
};

TEST_P(EliminateNopSDPAMaskBoundedDimNegative, KeepsConstrainingBoundedMask) {
    // Independent bounded dynamic dimensions become symbol-equivalent via SDPA's own
    // Dimension::broadcast_merge during SymbolicPropagation. The mask must NOT be eliminated.
    const auto& p = GetParam();
    auto q = std::make_shared<v0::Parameter>(element::f16, p.q_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, p.k_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, p.v_shape);
    auto other = std::make_shared<v0::Parameter>(element::f16, p.other_shape);

    Output<Node> target_shape;
    if (p.axis == BoundedMaskAxis::L) {
        auto ones = v0::Constant::create(element::i64, Shape{2}, {1, 1});
        auto s_const = v0::Constant::create(element::i64, Shape{1}, {16});
        target_shape = std::make_shared<v0::Concat>(OutputVector{ones, gather_dim(other, 2), s_const}, 0);
    } else if (p.axis == BoundedMaskAxis::S) {
        auto ones = v0::Constant::create(element::i64, Shape{3}, {1, 1, 1});
        target_shape = std::make_shared<v0::Concat>(OutputVector{ones, gather_dim(other, 2)}, 0);
    } else {
        auto ones = v0::Constant::create(element::i64, Shape{3}, {1, 1, 1});
        target_shape = std::make_shared<v0::Concat>(OutputVector{gather_dim(other, 0), ones}, 0);
    }

    auto scalar_true = make_nop_const(element::boolean, Shape{});
    auto mask = std::make_shared<v3::Broadcast>(scalar_true, target_shape);
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v, other});
}

INSTANTIATE_TEST_SUITE_P(EliminateNopSDPAMask,
                         EliminateNopSDPAMaskBoundedDimNegative,
                         testing::Values(BoundedDimNegativeCase{"bounded_l_different_intervals",
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, Dimension(4, 32), 64},
                                                                BoundedMaskAxis::L},
                                         BoundedDimNegativeCase{"bounded_l_same_interval_independent_param",
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                BoundedMaskAxis::L},
                                         BoundedDimNegativeCase{"bounded_s_different_intervals",
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                PartialShape{1, 6, Dimension(4, 32), 64},
                                                                BoundedMaskAxis::S},
                                         BoundedDimNegativeCase{"bounded_s_mixed_unbounded_k_bounded_v",
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, Dimension::dynamic(), 64},
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                PartialShape{1, 6, Dimension(2, 16), 64},
                                                                BoundedMaskAxis::S},
                                         BoundedDimNegativeCase{"bounded_batch_different_intervals",
                                                                PartialShape{Dimension(2, 16), 6, 16, 64},
                                                                PartialShape{Dimension(2, 16), 6, 16, 64},
                                                                PartialShape{Dimension(2, 16), 6, 16, 64},
                                                                PartialShape{Dimension(4, 32), 6, 16, 64},
                                                                BoundedMaskAxis::Batch},
                                         BoundedDimNegativeCase{"bounded_batch_same_interval_independent_param",
                                                                PartialShape{Dimension(2, 16), 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{1, 6, 16, 64},
                                                                PartialShape{Dimension(2, 16), 6, 16, 64},
                                                                BoundedMaskAxis::Batch}),
                         [](const testing::TestParamInfo<BoundedDimNegativeCase>& info) {
                             return info.param.name;
                         });

TEST_F(TransformationTestsF, EliminateNopSDPAMask_Positive_BoundedDynamicLAndS_DirectShapeOfQK) {
    // Bounded dynamic dims derived directly from ShapeOf(Q) and ShapeOf(K) are structurally
    // proven equal independently of SDPA's own broadcast validation.
    const PartialShape q_shape{1, 6, Dimension(2, 16), 64};
    const PartialShape k_shape{1, 6, Dimension(4, 32), 64};
    {
        auto q = std::make_shared<v0::Parameter>(element::f16, q_shape);
        auto k = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto v = std::make_shared<v0::Parameter>(element::f16, k_shape);
        auto mask = make_dynamic_seq_broadcast_mask(q, k, Shape{}, op::BroadcastType::NUMPY);
        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
        model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});
        manager.set_per_pass_validation(false);
        manager.register_pass<ov::pass::SymbolicPropagation>();
        manager.register_pass<ov::pass::ApplySymbolEquivalence>();
        manager.register_pass<ov::pass::EliminateNopSDPAMask>();
    }
    model_ref = getModelRef3Input(element::f16, q_shape, k_shape, k_shape);
}

// ----------------------------- Pipeline PassConfig propagation regressions -----------------------------

TEST_F(TransformationTestsF, EliminateNopSDPAMask_CommonOptimizationsRespectsDisable) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});

    manager.register_pass<ov::pass::CommonOptimizations>();
    manager.get_pass_config()->disable<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.get_pass_config()->disable<ov::pass::EliminateNopSDPAMask>();
}

TEST_F(TransformationTestsF, EliminateNopSDPAMask_CommonOptimizationsRespectsVetoCallback) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto scale = v0::Constant::create(element::f16, Shape{}, {0.125f});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, scale, false);
    model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});

    manager.register_pass<ov::pass::CommonOptimizations>();
    manager.get_pass_config()->disable<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.get_pass_config()->set_callback<ov::pass::EliminateNopSDPAMask>([](const std::shared_ptr<const ov::Node>&) {
        return true;
    });
}

TEST(EliminateNopSDPAMaskPassConfig, SymbolicOptimizationsPreservesOuterConfigWithoutLeakingLocalOverrides) {
    const PartialShape qkv_shape{1, 6, 16, 64};
    auto q = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto k = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto v = std::make_shared<v0::Parameter>(element::f16, qkv_shape);
    auto mask = make_nop_const(element::boolean, Shape{1, 1, 16, 16});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k, v, mask, false);
    auto model = std::make_shared<ov::Model>(OutputVector{sdpa}, ParameterVector{q, k, v});

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SymbolicOptimizations>();
    auto outer_cfg = manager.get_pass_config();
    outer_cfg->disable<ov::pass::EliminateNopSDPAMask>();
    manager.run_passes(model);

    EXPECT_EQ(sdpa->get_input_size(), 4u);
    EXPECT_FALSE(outer_cfg->is_disabled<ov::pass::EliminateSqueeze>());
    EXPECT_FALSE(outer_cfg->is_disabled<ov::pass::EliminateUnsqueeze>());
}

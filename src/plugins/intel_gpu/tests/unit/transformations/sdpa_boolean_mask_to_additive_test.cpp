// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/sdpa_boolean_mask_to_additive.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::test::intel_gpu {

namespace {

constexpr int64_t batch = 1;
constexpr int64_t heads = 2;
constexpr int64_t seq_len = 8;
constexpr int64_t head_size = 4;

enum class ExtraInputs { none, scale, scale_sink };
enum class ScaleKind { constant, f32_convert, parameter };

struct SDPAGraph {
    ov::element::Type scores_et = ov::element::f16;
    ov::PartialShape qkv_shape{batch, heads, seq_len, head_size};
    ov::element::Type mask_et = ov::element::boolean;
    ov::PartialShape mask_shape{1, 1, seq_len, seq_len};
    bool causal = false;
    bool with_mask = true;
    ExtraInputs extras = ExtraInputs::none;
    ScaleKind scale_kind = ScaleKind::constant;
    float scale_value = 0.5f;
    // Dynamic rank -> the key and value shapes follow the query.
    ov::PartialShape kv_shape = ov::PartialShape::dynamic();
    ov::PartialShape sink_shape{1, heads, 1, 1};
};

std::string shape_to_name(const ov::PartialShape& shape) {
    std::ostringstream ss;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            ss << 'x';
        }
        ss << (shape[i].is_dynamic() ? "dyn" : std::to_string(shape[i].get_min_length()));
    }
    return ss.str();
}

void add_scale_input(const SDPAGraph& spec, ov::OutputVector& sdpa_inputs, ov::ParameterVector& parameters) {
    if (spec.scale_kind == ScaleKind::parameter) {
        const auto scale = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, ov::PartialShape{});
        parameters.emplace_back(scale);
        sdpa_inputs.emplace_back(scale);
    } else if (spec.scale_kind == ScaleKind::f32_convert) {
        const auto scale = std::make_shared<ov::op::v0::Convert>(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{spec.scale_value}), spec.scores_et);
        sdpa_inputs.emplace_back(scale);
    } else {
        sdpa_inputs.emplace_back(
            ov::op::v0::Constant::create(spec.scores_et, ov::Shape{}, std::vector<float>{spec.scale_value}));
    }
}

std::shared_ptr<ov::Model> getModel(const SDPAGraph& spec) {
    const auto query = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, spec.qkv_shape);
    const auto kv_shape = spec.kv_shape.rank().is_dynamic() ? spec.qkv_shape : spec.kv_shape;
    const auto key = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, kv_shape);
    const auto value = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, kv_shape);
    ov::OutputVector sdpa_inputs{query, key, value};
    ov::ParameterVector parameters{query, key, value};

    if (spec.with_mask) {
        const auto mask = std::make_shared<ov::op::v0::Parameter>(spec.mask_et, spec.mask_shape);
        parameters.emplace_back(mask);
        sdpa_inputs.emplace_back(mask);
    }
    if (spec.extras != ExtraInputs::none) {
        add_scale_input(spec, sdpa_inputs, parameters);
    }
    if (spec.extras == ExtraInputs::scale_sink) {
        const auto sink = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, spec.sink_shape);
        parameters.emplace_back(sink);
        sdpa_inputs.emplace_back(sink);
    }

    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa_inputs, spec.causal);
    sdpa->set_friendly_name("sdpa");
    return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, parameters, "sdpa_model");
}

std::shared_ptr<ov::Model> getModelRef(const SDPAGraph& spec) {
    const auto query = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, spec.qkv_shape);
    const auto kv_shape = spec.kv_shape.rank().is_dynamic() ? spec.qkv_shape : spec.kv_shape;
    const auto key = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, kv_shape);
    const auto value = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, kv_shape);
    ov::OutputVector sdpa_inputs{query, key, value};
    ov::ParameterVector parameters{query, key, value};

    if (spec.with_mask) {
        const auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, spec.mask_shape);
        parameters.emplace_back(mask);
        const auto zero = ov::op::v0::Constant::create(spec.scores_et, ov::Shape{}, std::vector<float>{0.f});
        // -inf is not an accepted Constant value for f16/bf16; fold it from an f32 Convert.
        const auto minus_inf = ov::util::get_constant_from_source(ov::op::util::make_try_fold<ov::op::v0::Convert>(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{-std::numeric_limits<float>::infinity()}),
            spec.scores_et));
        OPENVINO_ASSERT(minus_inf, "the -inf Convert is expected to fold to a Constant");
        sdpa_inputs.emplace_back(std::make_shared<ov::op::v1::Select>(mask, zero, minus_inf));
    }
    if (spec.extras != ExtraInputs::none) {
        add_scale_input(spec, sdpa_inputs, parameters);
    }
    if (spec.extras == ExtraInputs::scale_sink) {
        const auto sink = std::make_shared<ov::op::v0::Parameter>(spec.scores_et, spec.sink_shape);
        parameters.emplace_back(sink);
        sdpa_inputs.emplace_back(sink);
    }

    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa_inputs, spec.causal);
    sdpa->set_friendly_name("sdpa");
    return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, parameters, "sdpa_model");
}

}  // anonymous namespace

using SDPABooleanMaskToAdditiveParams = std::tuple<ov::element::Type, ov::PartialShape, ov::PartialShape, ExtraInputs, bool>;
std::vector<SDPABooleanMaskToAdditiveParams> getTestParams();

// bf16 with a sink is not applied (SkipsBF16Sink).
std::vector<SDPABooleanMaskToAdditiveParams> getTestParams() {
    std::vector<SDPABooleanMaskToAdditiveParams> params;
    const std::vector<ov::element::Type> scores_types{ov::element::f16, ov::element::bf16};
    const std::vector<ov::PartialShape> qkv_shapes{ov::PartialShape{batch, heads, seq_len, head_size}, ov::PartialShape{-1, heads, -1, head_size}};
    const std::vector<ov::PartialShape> mask_shapes{ov::PartialShape{1, 1, seq_len, seq_len},
                                                    ov::PartialShape{1, 1, -1, -1},
                                                    ov::PartialShape{seq_len, seq_len}};
    const std::vector<ExtraInputs> extras{ExtraInputs::none, ExtraInputs::scale, ExtraInputs::scale_sink};
    for (const auto& scores_et : scores_types) {
        for (const auto& qkv_shape : qkv_shapes) {
            for (const auto& mask_shape : mask_shapes) {
                for (const auto& extra : extras) {
                    if (scores_et == ov::element::bf16 && extra == ExtraInputs::scale_sink) {
                        continue;
                    }
                    // A static mask length widens the dynamic query length, so the rows no longer match the query.
                    const bool widens_rows = qkv_shape[qkv_shape.size() - 2].is_dynamic() &&
                                             mask_shape[mask_shape.size() - 2].is_static();
                    params.emplace_back(scores_et, qkv_shape, mask_shape, extra, !widens_rows);
                }
            }
        }
    }
    return params;
}

class SDPABooleanMaskToAdditiveTests : public testing::WithParamInterface<SDPABooleanMaskToAdditiveParams>, public TransformationTestsF {
public:
    SDPABooleanMaskToAdditiveTests() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<SDPABooleanMaskToAdditiveParams>& info) {
        const auto& [scores_et, qkv_shape, mask_shape, extras, applied] = info.param;
        std::ostringstream ss;
        ss << scores_et << '_' << shape_to_name(qkv_shape) << '_' << shape_to_name(mask_shape) << '_'
           << (extras == ExtraInputs::none    ? "noextras"
               : extras == ExtraInputs::scale ? "scale"
                                              : "scale_sink")
           << (applied ? "_applied" : "_widened_rows");
        return ss.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [scores_et, qkv_shape, mask_shape, extras, applied] = GetParam();
        SDPAGraph spec;
        spec.scores_et = scores_et;
        spec.qkv_shape = qkv_shape;
        spec.mask_shape = mask_shape;
        spec.extras = extras;
        model = getModel(spec);
        if (applied) {
            model_ref = getModelRef(spec);
        }
        manager.register_pass<ov::intel_gpu::SDPABooleanMaskToAdditive>();
    }
};

TEST_P(SDPABooleanMaskToAdditiveTests, Applied) {}

INSTANTIATE_TEST_SUITE_P(SDPABooleanMaskToAdditive,
                         SDPABooleanMaskToAdditiveTests,
                         ::testing::ValuesIn(getTestParams()),
                         SDPABooleanMaskToAdditiveTests::getTestCaseName);

class SDPABooleanMaskToAdditiveNotAppliedTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::SDPABooleanMaskToAdditive>();
    }
};

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsCausal) {
    SDPAGraph spec;
    spec.causal = true;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsAdditiveF16Mask) {
    SDPAGraph spec;
    spec.mask_et = ov::element::f16;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsMissingMask) {
    SDPAGraph spec;
    spec.with_mask = false;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsUnsupportedF32Scores) {
    SDPAGraph spec;
    spec.scores_et = ov::element::f32;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsPerQuerySink) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.sink_shape = ov::PartialShape{1, heads, seq_len, 1};
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsDynamicSink) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.sink_shape = ov::PartialShape{-1, heads, -1, 1};
    model = getModel(spec);
}

// Per-query sink whose element count equals the head count.
TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsSinkWithHeadCountElements) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.qkv_shape = ov::PartialShape{batch, heads, heads, head_size};
    spec.mask_shape = ov::PartialShape{1, 1, heads, heads};
    spec.sink_shape = ov::PartialShape{1, 1, heads, 1};
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsBF16Sink) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.scores_et = ov::element::bf16;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsPerHeadSinkWithRank3Query) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.qkv_shape = ov::PartialShape{batch, seq_len, head_size};
    spec.mask_shape = ov::PartialShape{seq_len, seq_len};
    spec.sink_shape = ov::PartialShape{1, 1, 1};
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsSinkWithDynamicRankQuery) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale_sink;
    spec.qkv_shape = ov::PartialShape::dynamic();
    spec.mask_shape = ov::PartialShape{seq_len, seq_len};
    spec.sink_shape = ov::PartialShape{1, heads, 1, 1};
    model = getModel(spec);
}

// The mask broadcasts the scores to more rows than the query has.
TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsExpandingMask) {
    SDPAGraph spec;
    spec.qkv_shape = ov::PartialShape{1, 4, 1, 64};
    spec.kv_shape = ov::PartialShape{1, 4, 16, 64};
    spec.mask_shape = ov::PartialShape{1, 1, 8, 16};
    model = getModel(spec);
}

// Only the scale is left as a reason not to apply.
TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsZeroConstantScale) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale;
    spec.scale_value = 0.f;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsNegativeConstantScale) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale;
    spec.scale_value = -0.5f;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsSubnormalBF16Scale) {
    SDPAGraph spec;
    spec.scores_et = ov::element::bf16;
    spec.extras = ExtraInputs::scale;
    spec.scale_value = 1e-39f;
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsScalarMask) {
    SDPAGraph spec;
    spec.mask_shape = ov::PartialShape{};
    model = getModel(spec);
}

TEST_F(SDPABooleanMaskToAdditiveNotAppliedTests, SkipsRuntimeScale) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale;
    spec.scale_kind = ScaleKind::parameter;
    model = getModel(spec);
}

class SDPABooleanMaskToAdditiveAppliedTests : public TransformationTestsF {
public:
    SDPABooleanMaskToAdditiveAppliedTests() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::SDPABooleanMaskToAdditive>();
    }
};

TEST_F(SDPABooleanMaskToAdditiveAppliedTests, AppliesScaleFoldedFromConvert) {
    SDPAGraph spec;
    spec.extras = ExtraInputs::scale;
    spec.scale_kind = ScaleKind::f32_convert;
    spec.scale_value = 0.125f;
    model = getModel(spec);
    model_ref = getModelRef(spec);
}

}  // namespace ov::test::intel_gpu

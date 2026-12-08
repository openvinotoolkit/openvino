// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/split_sdpa_concat_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <numeric>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"

using namespace ov;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace {

// Optional SDPA inputs beyond q/k/v: none, scale only, or mask + scale.
enum class SdpaInputs { None, Scale, MaskScale };

// How each [1, H, S, E] q/k/v operand is produced.
enum class OperandSource {
    Param,
    HeadTranspose,            // Unsqueeze(Transpose([S, H, E], {1, 0, 2}), 0), Qwen-VL vision attention
    HeadTransposeEmptyOrder,  // Unsqueeze(Transpose([E, S, H], {}), 0); an empty order reverses the axes
    DynamicReshape,           // Reshape([?, S, E] -> [1, H, S, E]): static output over a partially dynamic input
};

struct SplitSDPACase {
    Shape q, kv;                // full (pre-split) shapes, sequence axis = rank - 2
    size_t chunks;              // number of equal chunks the sequence axis is cut into
    bool variadic = true;       // VariadicSplit (FE aten::split_with_sizes) vs Split
    bool causal = false;        // causal flag given to every chunk's SDPA
    bool transpose_out = true;  // per-chunk Transpose(0, 2, 1, 3) before the Concat (HF sdpa_attention_forward)
    SdpaInputs sdpa_inputs = SdpaInputs::MaskScale;
    OperandSource operand_source = OperandSource::Param;
};

std::shared_ptr<Node> split_seq(const Output<Node>& pre_split, size_t chunks, bool variadic) {
    const auto rank = static_cast<int64_t>(pre_split.get_shape().size());
    const auto axis = v0::Constant::create(element::i64, Shape{}, {rank - 2});
    if (!variadic) {
        return std::make_shared<v1::Split>(pre_split, axis, chunks);
    }
    const auto chunk_len = static_cast<int64_t>(pre_split.get_shape()[rank - 2] / chunks);
    const auto lengths = v0::Constant::create(element::i64, Shape{chunks}, std::vector<int64_t>(chunks, chunk_len));
    return std::make_shared<v1::VariadicSplit>(pre_split, axis, lengths);
}

// Each SDPA gets its own scalar mask/scale Constant, as the PyTorch frontend emits them.
OutputVector sdpa_extra_inputs(SdpaInputs inputs) {
    OutputVector extra;
    if (inputs == SdpaInputs::MaskScale) {
        extra.push_back(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    }
    if (inputs == SdpaInputs::MaskScale || inputs == SdpaInputs::Scale) {
        extra.push_back(v0::Constant::create(element::f32, Shape{}, {0.125f}));
    }
    return extra;
}

std::shared_ptr<v13::ScaledDotProductAttention> make_sdpa(const Output<Node>& q,
                                                          const Output<Node>& k,
                                                          const Output<Node>& v,
                                                          const SplitSDPACase& test_case) {
    OutputVector inputs{q, k, v};
    const auto optional_inputs = sdpa_extra_inputs(test_case.sdpa_inputs);
    if (test_case.sdpa_inputs == SdpaInputs::Scale) {  // scale needs the mask input slot
        inputs.push_back(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    }
    inputs.insert(inputs.end(), optional_inputs.begin(), optional_inputs.end());
    return std::make_shared<v13::ScaledDotProductAttention>(inputs, test_case.causal);
}

Output<Node> to_seq_major(const Output<Node>& operand) {
    return std::make_shared<v1::Transpose>(operand, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
}

// Parameter whose produced operand has the full [.., seq, embed] shape given by operand_shape.
std::shared_ptr<v0::Parameter> make_param(const Shape& operand_shape, const SplitSDPACase& test_case) {
    switch (test_case.operand_source) {
    case OperandSource::HeadTranspose:
        return std::make_shared<v0::Parameter>(element::f32,
                                               Shape{operand_shape[2], operand_shape[1], operand_shape[3]});
    case OperandSource::HeadTransposeEmptyOrder:
        return std::make_shared<v0::Parameter>(element::f32,
                                               Shape{operand_shape[3], operand_shape[2], operand_shape[1]});
    case OperandSource::DynamicReshape: {
        PartialShape partial_operand_shape{Shape{operand_shape[1], operand_shape[2], operand_shape[3]}};
        partial_operand_shape[0] = Dimension::dynamic();
        return std::make_shared<v0::Parameter>(element::f32, partial_operand_shape);
    }
    default:
        return std::make_shared<v0::Parameter>(element::f32, operand_shape);
    }
}

// The [.., seq, embed] q/k/v operand as built by make_param's Parameter.
Output<Node> make_operand(const std::shared_ptr<v0::Parameter>& param,
                          const Shape& operand_shape,
                          const SplitSDPACase& test_case) {
    switch (test_case.operand_source) {
    case OperandSource::Param:
        return param;
    case OperandSource::DynamicReshape: {
        const std::vector<int64_t> target(operand_shape.begin(), operand_shape.end());
        return std::make_shared<v1::Reshape>(param, v0::Constant::create(element::i64, Shape{4}, target), false);
    }
    default: {
        const auto head_order = test_case.operand_source == OperandSource::HeadTranspose
                                    ? v0::Constant::create(element::i64, Shape{3}, {1, 0, 2})
                                    : v0::Constant::create(element::i64, Shape{0}, std::vector<int64_t>{});
        const auto head_transpose = std::make_shared<v1::Transpose>(param, head_order);
        return std::make_shared<v0::Unsqueeze>(head_transpose, v0::Constant::create(element::i64, Shape{}, {0}));
    }
    }
}

std::shared_ptr<Model> make_original(const SplitSDPACase& test_case) {
    const auto q = make_param(test_case.q, test_case);
    const auto k = make_param(test_case.kv, test_case);
    const auto v = make_param(test_case.kv, test_case);
    const auto qs = split_seq(make_operand(q, test_case.q, test_case), test_case.chunks, test_case.variadic);
    const auto ks = split_seq(make_operand(k, test_case.kv, test_case), test_case.chunks, test_case.variadic);
    const auto vs = split_seq(make_operand(v, test_case.kv, test_case), test_case.chunks, test_case.variadic);
    OutputVector parts;
    for (size_t i = 0; i < test_case.chunks; ++i) {
        const auto sdpa = make_sdpa(qs->output(i), ks->output(i), vs->output(i), test_case);
        parts.push_back(test_case.transpose_out ? to_seq_major(sdpa) : sdpa->output(0));
    }
    const auto rank = static_cast<int64_t>(test_case.q.size());
    const auto concat = std::make_shared<v0::Concat>(parts, test_case.transpose_out ? 1 : rank - 2);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(concat)}, ParameterVector{q, k, v});
}

std::shared_ptr<Model> make_reference(const SplitSDPACase& test_case, bool absorb_head = true) {
    const auto q = make_param(test_case.q, test_case);
    const auto k = make_param(test_case.kv, test_case);
    const auto v = make_param(test_case.kv, test_case);
    const auto i64 = [](const std::vector<int64_t>& values) {
        return v0::Constant::create(element::i64, Shape{values.size()}, values);
    };
    // chunk-major [N, P, L, E]; with HeadTranspose and absorb_head the Reshape goes on [S, H, E] and the
    // transposes merge; otherwise the Reshape follows the existing q/k/v operand
    const auto chunk_major = [&](const std::shared_ptr<v0::Parameter>& param,
                                 const Shape& operand_shape) -> Output<Node> {
        const auto batch =
            std::accumulate(operand_shape.begin(), operand_shape.end() - 2, int64_t{1}, std::multiplies<int64_t>());
        const auto chunks = static_cast<int64_t>(test_case.chunks);
        const auto chunk_len = static_cast<int64_t>(operand_shape[operand_shape.size() - 2]) / chunks;
        const auto embed = static_cast<int64_t>(operand_shape.back());
        if (test_case.operand_source == OperandSource::HeadTranspose && absorb_head) {
            const auto reshape =
                std::make_shared<v1::Reshape>(param,
                                              i64({chunks, chunk_len, static_cast<int64_t>(operand_shape[1]), embed}),
                                              false);
            return std::make_shared<v1::Transpose>(reshape, i64({0, 2, 1, 3}));
        }
        const auto reshape = std::make_shared<v1::Reshape>(make_operand(param, operand_shape, test_case),
                                                           i64({batch, chunks, chunk_len, embed}),
                                                           false);
        return std::make_shared<v1::Transpose>(reshape, i64({1, 0, 2, 3}));
    };
    const auto sdpa =
        make_sdpa(chunk_major(q, test_case.q), chunk_major(k, test_case.kv), chunk_major(v, test_case.kv), test_case);
    Shape out_shape = test_case.q;
    out_shape.back() = test_case.kv.back();
    if (test_case.transpose_out) {
        std::swap(out_shape[1], out_shape[2]);
    }
    const auto ordered = std::make_shared<v1::Transpose>(
        sdpa,
        i64(test_case.transpose_out ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{1, 0, 2, 3}));
    const auto out =
        std::make_shared<v1::Reshape>(ordered, i64(std::vector<int64_t>(out_shape.begin(), out_shape.end())), false);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(out)}, ParameterVector{q, k, v});
}

class SplitSDPAConcatFusionTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::SplitSDPAConcatFusion>();
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    }
};

}  // namespace

// Qwen3-VL vision attention on 4 equal images (transformers sdpa backend, per-image loop).
TEST_F(SplitSDPAConcatFusionTest, VisionPerImageLoop) {
    const SplitSDPACase test_case{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

// Same, with the upstream q/k/v layout: [S, H, E] -> transpose(0, 1) -> unsqueeze(0); the head transpose is absorbed.
TEST_F(SplitSDPAConcatFusionTest, VisionPerImageLoopHeadTranspose) {
    SplitSDPACase test_case{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    test_case.operand_source = OperandSource::HeadTranspose;
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

// An empty Transpose order is not role-matched, so the head transpose is kept.
TEST_F(SplitSDPAConcatFusionTest, HeadTransposeEmptyOrderNotAbsorbed) {
    SplitSDPACase test_case{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    test_case.operand_source = OperandSource::HeadTransposeEmptyOrder;
    model = make_original(test_case);
    model_ref = make_reference(test_case, /*absorb_head = */ false);
}

// The walk towards a head transpose stops at a Reshape whose input is partially dynamic.
TEST_F(SplitSDPAConcatFusionTest, ReshapeOfDynamicInputNotWalked) {
    SplitSDPACase test_case{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    test_case.operand_source = OperandSource::DynamicReshape;
    comparator.disable(FunctionsComparator::CmpValues::ACCURACY);  // no input data for dynamic Parameters
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

// Embed size 1 makes unit-dim axes ambiguous to role-match, so the head transpose is kept
// (the embed != 1 guard); fusion still happens through the non-absorbing path on [1, H, S, 1].
TEST_F(SplitSDPAConcatFusionTest, HeadTransposeEmbedSizeOneNotAbsorbed) {
    SplitSDPACase test_case{{1, 4, 12, 1}, {1, 4, 12, 1}, 3};
    test_case.operand_source = OperandSource::HeadTranspose;
    model = make_original(test_case);
    model_ref = make_reference(test_case, /*absorb_head = */ false);
}

TEST_F(SplitSDPAConcatFusionTest, SplitRank3NoTransposeNoMask) {
    SplitSDPACase test_case{{2, 24, 8}, {2, 24, 8}, 3, false};
    test_case.transpose_out = false;
    test_case.sdpa_inputs = SdpaInputs::None;
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, BatchedNoTranspose) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, CausalCrossLengthScaleOnly) {
    SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 15, 8}, 3};
    test_case.causal = true;
    test_case.sdpa_inputs = SdpaInputs::Scale;
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeUnequalChunks) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    const auto build = [&] {
        const auto q = std::make_shared<v0::Parameter>(element::f32, test_case.q);
        const auto axis = v0::Constant::create(element::i64, Shape{}, {2});
        const auto lengths = v0::Constant::create(element::i64, Shape{2}, {5, 7});
        const auto qs = std::make_shared<v1::VariadicSplit>(q, axis, lengths);
        OutputVector parts;
        for (size_t i = 0; i < 2; ++i) {
            parts.push_back(make_sdpa(qs->output(i), qs->output(i), qs->output(i), test_case));
        }
        return std::make_shared<Model>(OutputVector{std::make_shared<v0::Concat>(parts, 2)}, ParameterVector{q});
    };
    model = build();
}

TEST_F(SplitSDPAConcatFusionTest, NegativeDifferentScales) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    auto sdpa = model->get_result()->input_value(0).get_node()->input_value(0).get_node()->input_value(1).get_node();
    sdpa = sdpa->input_value(0).get_node();  // Transpose -> SDPA
    ASSERT_TRUE(ov::is_type<v13::ScaledDotProductAttention>(sdpa));
    sdpa->input(4).replace_source_output(v0::Constant::create(element::f32, Shape{}, {0.5f}));
}

TEST_F(SplitSDPAConcatFusionTest, NegativeConcatOrderSwapped) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    const auto first = concat->input_value(0);
    concat->input(0).replace_source_output(concat->input_value(1));
    concat->input(1).replace_source_output(first);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeChunkHasOtherConsumer) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    model->add_results({std::make_shared<v0::Result>(concat->input_value(0))});
}

TEST_F(SplitSDPAConcatFusionTest, NegativePerChunkMask) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    for (size_t i = 0; i < 2; ++i) {
        const auto sdpa = concat->input_value(i).get_node()->input_value(0).get_node();
        const auto mask = std::make_shared<v0::Parameter>(element::f32, Shape{1, 1, 6, 6});
        sdpa->input(3).replace_source_output(mask);
        model->add_parameters({mask});
    }
    model->validate_nodes_and_infer_types();
}

// A shared [B, 1, L, L] mask would broadcast over the new chunk axis instead of B.
TEST_F(SplitSDPAConcatFusionTest, NegativeSharedMaskWithBatchDims) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    model = make_original(test_case);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    const auto mask = std::make_shared<v0::Parameter>(element::f32, Shape{2, 1, 6, 6});
    for (size_t i = 0; i < 2; ++i) {
        concat->input_value(i).get_node()->input(3).replace_source_output(mask);
    }
    model->add_parameters({mask});
    model->validate_nodes_and_infer_types();
}

// [B, H, S, E] -> [B, S, H, E] per chunk: S separates the batch axes B and H, so they cannot form one P axis.
TEST_F(SplitSDPAConcatFusionTest, NegativeTransposeOutSplitsBatchAxes) {
    const SplitSDPACase test_case{{2, 4, 24, 8}, {2, 4, 24, 8}, 3};
    model = make_original(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeSplitOnHeadAxis) {
    const SplitSDPACase test_case{{1, 4, 12, 8}, {1, 4, 12, 8}, 2};
    const auto q = std::make_shared<v0::Parameter>(element::f32, test_case.q);
    const auto qs = std::make_shared<v1::Split>(q, v0::Constant::create(element::i64, Shape{}, {1}), 2);
    OutputVector parts;
    for (size_t i = 0; i < 2; ++i) {
        parts.push_back(make_sdpa(qs->output(i), qs->output(i), qs->output(i), test_case));
    }
    model = std::make_shared<Model>(OutputVector{std::make_shared<v0::Concat>(parts, 1)}, ParameterVector{q});
}

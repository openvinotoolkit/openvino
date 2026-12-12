// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/split_sdpa_concat_fusion.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <functional>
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
#include "transformations/common_optimizations/moc_transformations.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"

using namespace ov;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace {

// v13::ScaledDotProductAttention inputs: q, k, v, mask, scale, sink. VariadicSplit inputs: data, axis, split_lengths.
constexpr size_t kKeyPort = 1;
constexpr size_t kValuePort = 2;
constexpr size_t kMaskPort = 3;
constexpr size_t kScalePort = 4;
constexpr size_t kSplitLengthsPort = 2;

// Optional SDPA inputs beyond q/k/v: none, mask + scale, or mask + scale + sink.
enum class SdpaInputs { None, MaskScale, MaskScaleSink };

// How each [1, H, S, E] q/k/v operand is produced.
enum class OperandSource {
    Param,
    HeadTranspose,              // Unsqueeze(Transpose([S, H, E], {1, 0, 2}), 0), Qwen-VL vision attention
    HeadTransposeEmptyOrder,    // Unsqueeze(Transpose([E, S, H], {}), 0); an empty order reverses the axes
    DynamicReshape,             // Reshape([?, S, E] -> [1, H, S, E]): static output over a partially dynamic input
    HeadTransposeTwoBatchDims,  // Transpose([S, B, H, E], {1, 2, 0, 3})
};

struct SplitSDPACase {
    Shape query_shape, kv_shape;  // full (pre-split) shapes, sequence axis = rank - 2
    size_t chunks;                // number of equal chunks the sequence axis is cut into
    bool variadic = true;         // VariadicSplit (FE aten::split_with_sizes) vs Split
    bool causal = false;          // causal flag given to every chunk's SDPA
    bool transpose_out = true;    // per-chunk Transpose(0, 2, 1, 3) before the Concat (HF sdpa_attention_forward)
    SdpaInputs sdpa_inputs = SdpaInputs::MaskScale;
    Shape mask_shape{};  // per-chunk mask shape; empty = scalar 0
    Shape sink_shape{};
    OperandSource operand_source = OperandSource::Param;
};

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i64, Shape{values.size()}, values);
}

std::shared_ptr<Node> split_seq(const Output<Node>& pre_split, size_t chunks, bool variadic) {
    const auto rank = static_cast<int64_t>(pre_split.get_shape().size());
    const auto axis = v0::Constant::create(element::i64, Shape{}, {rank - 2});
    if (!variadic) {
        return std::make_shared<v1::Split>(pre_split, axis, chunks);
    }
    const auto chunk_len = static_cast<int64_t>(pre_split.get_shape()[rank - 2] / chunks);
    return std::make_shared<v1::VariadicSplit>(pre_split, axis, i64_const(std::vector<int64_t>(chunks, chunk_len)));
}

// Each SDPA gets its own mask/scale/sink Constants, as the PyTorch frontend emits them.
std::shared_ptr<v13::ScaledDotProductAttention> make_sdpa(const Output<Node>& query,
                                                          const Output<Node>& key,
                                                          const Output<Node>& value,
                                                          const SplitSDPACase& test_case) {
    const auto iota_const = [](const Shape& shape) {
        std::vector<float> values(shape_size(shape));
        std::iota(values.begin(), values.end(), -2.0f);
        return v0::Constant::create(element::f32, shape, values);
    };
    OutputVector inputs{query, key, value};
    if (test_case.sdpa_inputs != SdpaInputs::None) {
        if (test_case.mask_shape.empty()) {  // the spec allows a scalar mask only as 0
            inputs.push_back(v0::Constant::create(element::f32, Shape{}, {0.0f}));
        } else {
            inputs.push_back(iota_const(test_case.mask_shape));
        }
        inputs.push_back(v0::Constant::create(element::f32, Shape{}, {0.125f}));
    }
    if (test_case.sdpa_inputs == SdpaInputs::MaskScaleSink) {
        inputs.push_back(iota_const(test_case.sink_shape));
    }
    return std::make_shared<v13::ScaledDotProductAttention>(inputs, test_case.causal);
}

Output<Node> to_seq_major(const Output<Node>& operand) {
    return std::make_shared<v1::Transpose>(operand, i64_const({0, 2, 1, 3}));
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
    case OperandSource::HeadTransposeTwoBatchDims:
        return std::make_shared<v0::Parameter>(
            element::f32,
            Shape{operand_shape[2], operand_shape[0], operand_shape[1], operand_shape[3]});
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
        return std::make_shared<v1::Reshape>(param, i64_const(target), false);
    }
    case OperandSource::HeadTransposeTwoBatchDims:
        return std::make_shared<v1::Transpose>(param, i64_const({1, 2, 0, 3}));
    default: {
        std::vector<int64_t> head_order;
        if (test_case.operand_source == OperandSource::HeadTranspose) {
            head_order = {1, 0, 2};
        }
        const auto head_transpose = std::make_shared<v1::Transpose>(param, i64_const(head_order));
        return std::make_shared<v0::Unsqueeze>(head_transpose, v0::Constant::create(element::i64, Shape{}, {0}));
    }
    }
}

std::shared_ptr<Model> make_original(const SplitSDPACase& test_case) {
    const auto query = make_param(test_case.query_shape, test_case);
    const auto key = make_param(test_case.kv_shape, test_case);
    const auto value = make_param(test_case.kv_shape, test_case);
    const auto split = [&](const std::shared_ptr<v0::Parameter>& param, const Shape& operand_shape) {
        return split_seq(make_operand(param, operand_shape, test_case), test_case.chunks, test_case.variadic);
    };
    const auto query_split = split(query, test_case.query_shape);
    const auto key_split = split(key, test_case.kv_shape);
    const auto value_split = split(value, test_case.kv_shape);
    OutputVector parts;
    for (size_t chunk_idx = 0; chunk_idx < test_case.chunks; ++chunk_idx) {
        const auto sdpa = make_sdpa(query_split->output(chunk_idx),
                                    key_split->output(chunk_idx),
                                    value_split->output(chunk_idx),
                                    test_case);
        if (test_case.transpose_out) {
            parts.push_back(to_seq_major(sdpa));
        } else {
            parts.push_back(sdpa);
        }
    }
    auto concat_axis = static_cast<int64_t>(test_case.query_shape.size()) - 2;
    if (test_case.transpose_out) {
        concat_axis = 1;
    }
    const auto concat = std::make_shared<v0::Concat>(parts, concat_axis);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(concat)},
                                   ParameterVector{query, key, value});
}

std::shared_ptr<Model> make_reference(const SplitSDPACase& test_case, bool absorb_head = true) {
    const auto query = make_param(test_case.query_shape, test_case);
    const auto key = make_param(test_case.kv_shape, test_case);
    const auto value = make_param(test_case.kv_shape, test_case);
    // chunk-major [N, P, L, E]; with HeadTranspose and absorb_head the Reshape goes on [S, H, E] and the
    // transposes merge; otherwise the Reshape follows the existing q/k/v operand
    const auto chunk_major = [&](const std::shared_ptr<v0::Parameter>& param,
                                 const Shape& operand_shape) -> Output<Node> {
        const auto batch = static_cast<int64_t>(shape_size(operand_shape.begin(), operand_shape.end() - 2));
        const auto chunks = static_cast<int64_t>(test_case.chunks);
        const auto chunk_len = static_cast<int64_t>(operand_shape[operand_shape.size() - 2]) / chunks;
        const auto embed = static_cast<int64_t>(operand_shape.back());
        if (test_case.operand_source == OperandSource::HeadTranspose && absorb_head) {
            const auto reshape = std::make_shared<v1::Reshape>(
                param,
                i64_const({chunks, chunk_len, static_cast<int64_t>(operand_shape[1]), embed}),
                false);
            return std::make_shared<v1::Transpose>(reshape, i64_const({0, 2, 1, 3}));
        }
        const auto reshape = std::make_shared<v1::Reshape>(make_operand(param, operand_shape, test_case),
                                                           i64_const({batch, chunks, chunk_len, embed}),
                                                           false);
        return std::make_shared<v1::Transpose>(reshape, i64_const({1, 0, 2, 3}));
    };
    const auto sdpa = make_sdpa(chunk_major(query, test_case.query_shape),
                                chunk_major(key, test_case.kv_shape),
                                chunk_major(value, test_case.kv_shape),
                                test_case);
    Shape out_shape = test_case.query_shape;
    out_shape.back() = test_case.kv_shape.back();
    std::vector<int64_t> out_order{1, 0, 2, 3};
    if (test_case.transpose_out) {
        std::swap(out_shape[1], out_shape[2]);
        out_order = {0, 2, 1, 3};
    }
    const auto ordered = std::make_shared<v1::Transpose>(sdpa, i64_const(out_order));
    const auto out = std::make_shared<v1::Reshape>(ordered,
                                                   i64_const(std::vector<int64_t>(out_shape.begin(), out_shape.end())),
                                                   false);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(out)}, ParameterVector{query, key, value});
}

// The Concat built by make_original (Result <- Relu <- Concat).
std::shared_ptr<Node> original_concat(const std::shared_ptr<Model>& model) {
    return model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
}

// The SDPA of chunk `chunk_idx` built by make_original with transpose_out (Concat <- Transpose <- SDPA).
Node* chunk_sdpa(const std::shared_ptr<Model>& model, size_t chunk_idx) {
    const auto sdpa = original_concat(model)->input_value(chunk_idx).get_node()->input_value(0).get_node();
    OPENVINO_ASSERT(ov::is_type<v13::ScaledDotProductAttention>(sdpa),
                    "chunk ",
                    chunk_idx,
                    " is not Transpose <- SDPA");
    return sdpa;
}

// Self-attention on every output of `split` (a split of `query`), concatenated along `concat_axis`.
std::shared_ptr<Model> make_split_self_attention(const std::shared_ptr<v0::Parameter>& query,
                                                 const std::shared_ptr<Node>& split,
                                                 int64_t concat_axis,
                                                 const SplitSDPACase& test_case) {
    OutputVector parts;
    for (const auto& chunk : split->outputs()) {
        parts.push_back(make_sdpa(chunk, chunk, chunk, test_case));
    }
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Concat>(parts, concat_axis)},
                                   ParameterVector{query});
}

// Feeds one mask Parameter to every chunk's SDPA (chunks must be concatenated without Transpose).
void share_mask(const std::shared_ptr<Model>& model, const Shape& mask_shape) {
    const auto concat = original_concat(model);
    const auto mask = std::make_shared<v0::Parameter>(element::f32, mask_shape);
    for (const auto& chunk : concat->input_values()) {
        chunk.get_node()->input(kMaskPort).replace_source_output(mask);
    }
    model->add_parameters({mask});
    model->validate_nodes_and_infer_types();
}

}  // namespace

// Simulates a plugin-specific SDPA op that derives from v13::ScaledDotProductAttention.
class SplitSDPAConcatFusionDerivedSDPA : public v13::ScaledDotProductAttention {
public:
    OPENVINO_OP("SplitSDPAConcatFusionDerivedSDPA", "test", v13::ScaledDotProductAttention);
    using v13::ScaledDotProductAttention::ScaledDotProductAttention;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override {
        return std::make_shared<SplitSDPAConcatFusionDerivedSDPA>(new_args, get_causal());
    }
};

class SplitSDPAConcatFusionModelInspector : public pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("SplitSDPAConcatFusionModelInspector");
    explicit SplitSDPAConcatFusionModelInspector(std::function<void(const std::shared_ptr<Model>&)> check)
        : m_check(std::move(check)) {}
    bool run_on_model(const std::shared_ptr<Model>& model) override {
        m_check(model);
        return false;
    }

private:
    std::function<void(const std::shared_ptr<Model>&)> m_check;
};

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

// Preserves the FusedNames of each bypassed Split, Unsqueeze and absorbed head Transpose on the replacement nodes.
TEST_F(SplitSDPAConcatFusionTest, PreservesBypassedInputFusedNames) {
    SplitSDPACase test_case{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    test_case.operand_source = OperandSource::HeadTranspose;
    model = make_original(test_case);
    const auto query_split = chunk_sdpa(model, 0)->get_input_node_shared_ptr(0);
    const auto query_unsqueeze = query_split->get_input_node_shared_ptr(0);
    const auto query_head_transpose = query_unsqueeze->get_input_node_shared_ptr(0);
    query_split->set_friendly_name("query_split");
    query_unsqueeze->set_friendly_name("query_unsqueeze");
    query_head_transpose->set_friendly_name("query_head_transpose");
    model_ref = make_reference(test_case);
    manager.register_pass<SplitSDPAConcatFusionModelInspector>([](const std::shared_ptr<Model>& transformed) {
        const auto fused_sdpa = original_concat(transformed)->get_input_node_ptr(0)->get_input_node_ptr(0);
        const auto fused_names = getFusedNamesVector(fused_sdpa->get_input_node_shared_ptr(0));
        EXPECT_THAT(fused_names, testing::IsSupersetOf({"query_split", "query_unsqueeze", "query_head_transpose"}));
    });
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

// Two non-unit batch dims cannot map to the single P axis, so the head transpose is kept.
TEST_F(SplitSDPAConcatFusionTest, HeadTransposeTwoBatchDimsNotAbsorbed) {
    SplitSDPACase test_case{{2, 3, 12, 8}, {2, 3, 12, 8}, 3};
    test_case.transpose_out = false;
    test_case.operand_source = OperandSource::HeadTransposeTwoBatchDims;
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

// A shared [Lq, Lk] mask broadcasts over all batch dims, so it is reused by the fused SDPA.
TEST_F(SplitSDPAConcatFusionTest, BatchedSharedMask2D) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 15, 8}, 3};
    test_case.transpose_out = false;
    test_case.mask_shape = Shape{4, 5};
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

// Unit leading dims ([1, 1, Lq, Lk] mask, [1, 1, 1, 1] sink) broadcast over the fused batch axes too.
TEST_F(SplitSDPAConcatFusionTest, BatchedSharedUnitLeadingMaskAndSink) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 15, 8}, 3};
    test_case.transpose_out = false;
    test_case.sdpa_inputs = SdpaInputs::MaskScaleSink;
    test_case.mask_shape = Shape{1, 1, 4, 5};
    test_case.sink_shape = Shape{1, 1, 1, 1};
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, CausalCrossLength) {
    SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 15, 8}, 3};
    test_case.causal = true;
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

// A causal SDPA ignores its mask, so a per-head [H, L, L] mask does not block the fusion.
TEST_F(SplitSDPAConcatFusionTest, CausalIgnoresPerHeadMask) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    test_case.causal = true;
    test_case.mask_shape = Shape{2, 6, 6};
    model = make_original(test_case);
    model_ref = make_reference(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeUnequalChunks) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    const auto query = std::make_shared<v0::Parameter>(element::f32, test_case.query_shape);
    const auto axis = v0::Constant::create(element::i64, Shape{}, {2});
    const auto query_split = std::make_shared<v1::VariadicSplit>(query, axis, i64_const({5, 7}));
    model = make_split_self_attention(query, query_split, 2, test_case);
}

// Runtime K/V split lengths make the chunk lengths dynamic, so they cannot be proven equal.
TEST_F(SplitSDPAConcatFusionTest, NegativeKVSplitLengthsNotConstant) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto lengths = std::make_shared<v0::Parameter>(element::i64, Shape{2});
    const auto sdpa = chunk_sdpa(model, 0);
    for (const size_t port : {kKeyPort, kValuePort}) {
        sdpa->get_input_node_ptr(port)->input(kSplitLengthsPort).replace_source_output(lengths);
    }
    model->add_parameters({lengths});
    model->validate_nodes_and_infer_types();
}

TEST_F(SplitSDPAConcatFusionTest, NegativeDifferentScales) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto sdpa = chunk_sdpa(model, 1);
    sdpa->input(kScalePort).replace_source_output(v0::Constant::create(element::f32, Shape{}, {0.5f}));
}

TEST_F(SplitSDPAConcatFusionTest, NegativeConcatOrderSwapped) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto concat = original_concat(model);
    const auto first = concat->input_value(0);
    concat->input(0).replace_source_output(concat->input_value(1));
    concat->input(1).replace_source_output(first);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeChunkHasOtherConsumer) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    const auto concat = original_concat(model);
    model->add_results({std::make_shared<v0::Result>(concat->input_value(0))});
}

TEST_F(SplitSDPAConcatFusionTest, NegativePerChunkMask) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    for (size_t chunk_idx = 0; chunk_idx < test_case.chunks; ++chunk_idx) {
        const auto sdpa = chunk_sdpa(model, chunk_idx);
        const auto mask = std::make_shared<v0::Parameter>(element::f32, Shape{1, 1, 6, 6});
        sdpa->input(kMaskPort).replace_source_output(mask);
        model->add_parameters({mask});
    }
    model->validate_nodes_and_infer_types();
}

// A shared [B, 1, L, L] mask would broadcast over the new chunk axis instead of B.
TEST_F(SplitSDPAConcatFusionTest, NegativeSharedMaskWithBatchDims) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    model = make_original(test_case);
    share_mask(model, Shape{2, 1, 6, 6});
}

// A per-head [H, L, L] mask cannot broadcast over the flattened P = B * H axis.
TEST_F(SplitSDPAConcatFusionTest, NegativeSharedRank3Mask) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    model = make_original(test_case);
    share_mask(model, Shape{2, 6, 6});
}

// A per-head [1, H, 1, 1] sink cannot broadcast over the flattened P = B * H axis.
TEST_F(SplitSDPAConcatFusionTest, NegativePerHeadSink) {
    SplitSDPACase test_case{{2, 2, 12, 8}, {2, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    test_case.sdpa_inputs = SdpaInputs::MaskScaleSink;
    test_case.sink_shape = Shape{1, 2, 1, 1};
    model = make_original(test_case);
}

// A sink must keep the query rank, which grows from 3 to 4 in the fused SDPA.
TEST_F(SplitSDPAConcatFusionTest, NegativeRank3Sink) {
    SplitSDPACase test_case{{2, 24, 8}, {2, 24, 8}, 3};
    test_case.transpose_out = false;
    test_case.sdpa_inputs = SdpaInputs::MaskScaleSink;
    test_case.sink_shape = Shape{1, 1, 1};
    model = make_original(test_case);
}

// Only chunk 0 is transposed; H == chunk length keeps both layouts concatenable.
TEST_F(SplitSDPAConcatFusionTest, NegativeMixedTransposeOut) {
    const SplitSDPACase test_case{{1, 6, 12, 8}, {1, 6, 12, 8}, 2};
    model = make_original(test_case);
    original_concat(model)->input(1).replace_source_output(chunk_sdpa(model, 1)->output(0));
}

// [B, H, S, E] -> [B, S, H, E] per chunk: S separates the batch axes B and H, so they cannot form one P axis.
TEST_F(SplitSDPAConcatFusionTest, NegativeTransposeOutSplitsBatchAxes) {
    const SplitSDPACase test_case{{2, 4, 24, 8}, {2, 4, 24, 8}, 3};
    model = make_original(test_case);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeSplitOnHeadAxis) {
    const SplitSDPACase test_case{{1, 4, 12, 8}, {1, 4, 12, 8}, 2};
    const auto query = std::make_shared<v0::Parameter>(element::f32, test_case.query_shape);
    const auto query_split = std::make_shared<v1::Split>(query, v0::Constant::create(element::i64, Shape{}, {1}), 2);
    model = make_split_self_attention(query, query_split, 1, test_case);
}

// A [1, 1, 1, 1] mask lifts rank-3 chunks to rank 4, so Concat axis 2 is the embed axis 2 of the split inputs.
TEST_F(SplitSDPAConcatFusionTest, NegativeRank3SplitOnEmbedRank4Mask) {
    SplitSDPACase test_case{{2, 6, 12}, {2, 6, 12}, 3};
    test_case.mask_shape = Shape{1, 1, 1, 1};
    const auto query = std::make_shared<v0::Parameter>(element::f32, test_case.query_shape);
    const auto query_split = std::make_shared<v1::Split>(query, v0::Constant::create(element::i64, Shape{}, {2}), 3);
    model = make_split_self_attention(query, query_split, 2, test_case);
}

// Broadcasted batch dims across Q and K/V cannot be flattened into one P axis without changing the broadcast.
TEST_F(SplitSDPAConcatFusionTest, NegativeBroadcastBatchDims) {
    SplitSDPACase test_case{{1, 4, 12, 8}, {4, 1, 12, 8}, 2};
    test_case.transpose_out = false;
    comparator.disable(FunctionsComparator::CmpValues::ACCURACY);  // ov::reference SDPA sets qk_shape from query_shape
    model = make_original(test_case);
}

// Plugin-derived SDPA ops carry extra inputs or attributes and must not be cloned as v13::ScaledDotProductAttention.
TEST_F(SplitSDPAConcatFusionTest, NegativeDerivedSDPA) {
    SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    test_case.transpose_out = false;
    model = make_original(test_case);
    comparator.disable(FunctionsComparator::CmpValues::ACCURACY);  // DerivedSDPA is not in the Template opset
    const auto concat = original_concat(model);
    for (size_t chunk_idx = 0; chunk_idx < test_case.chunks; ++chunk_idx) {
        const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(concat->get_input_node_shared_ptr(chunk_idx));
        const auto derived =
            std::make_shared<SplitSDPAConcatFusionDerivedSDPA>(sdpa->input_values(), sdpa->get_causal());
        concat->input(chunk_idx).replace_source_output(derived);
    }
}

TEST_F(SplitSDPAConcatFusionTest, HonorsTransformationCallback) {
    model = make_original(SplitSDPACase{{1, 2, 12, 8}, {1, 2, 12, 8}, 2});
    manager.get_pass_config()->set_callback<pass::SplitSDPAConcatFusion>([](const std::shared_ptr<const Node>&) {
        return true;
    });
}

// Conversion runs MOC with use_shapes = false, where input-dependent shapes are dynamic: no shape is baked in.
TEST_F(TransformationTestsF, SplitSDPAConcatFusionMOCWithoutShapes) {
    model = make_original(SplitSDPACase{{1, 2, 12, 8}, {1, 2, 12, 8}, 2});
    manager.register_pass<pass::MOCTransformations>(false);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SplitSDPAConcatFusionMOCWithShapes) {
    const SplitSDPACase test_case{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(test_case);
    model_ref = make_reference(test_case);
    manager.register_pass<pass::MOCTransformations>(true);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

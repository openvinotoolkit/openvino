// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::HasSubstr;

/// Row-parallel projections among `claimed`; checks every role's collective on the way.
size_t row_parallel(const std::map<std::string, ProjectionRole>& claimed) {
    size_t count = 0;
    for (const auto& [name, role] : claimed) {
        if (role.collective == Collective::GATHER)
            continue;
        const bool row = role.strategy == ShardStrategy::ROW_PARALLEL;
        EXPECT_EQ(role.collective, row ? Collective::ALL_REDUCE : Collective::NONE) << name;
        count += row ? 1 : 0;
    }
    return count;
}

/// Routes `matmul`'s weight through two Transposes, which the analysis does not cut through.
void transpose_twice(const std::shared_ptr<ov::Node>& matmul) {
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0});
    auto once = std::make_shared<ov::op::v1::Transpose>(matmul->input_value(1), order);
    matmul->input(1).replace_source_output(std::make_shared<ov::op::v1::Transpose>(once, order));
}

/// The projection feeding `output`, back through the ops in between.
ov::Output<ov::Node> projection_of(ov::Output<ov::Node> output) {
    while (!ov::is_type<ov::op::v0::MatMul>(output.get_node()))
        output = output.get_node()->input_value(0);
    return output;
}

/// Two transformer blocks in a row, the first one's output feeding the second.
std::shared_ptr<ov::Model> make_two_blocks(const BlockConfig& first, const BlockConfig& second) {
    auto front = make_transformer_block(first);
    auto back = make_transformer_block(second);
    for (const auto& op : back->get_ops())
        op->set_friendly_name(op->get_friendly_name() + ".1");
    back->get_parameters().front()->output(0).replace(front->get_results().front()->input_value(0));
    return std::make_shared<ov::Model>(back->get_results(), front->get_parameters(), "TPTwoBlocks");
}

}  // namespace

TEST(TPAnalyzerTest, FindsTheProjectionsAndTheGeometry) {
    BlockConfig config;
    auto model = make_transformer_block(config);
    const auto report = analyze(model, 2);

    EXPECT_EQ(report->attention_blocks, 1u);
    EXPECT_EQ(report->mlp_blocks, 1u);
    EXPECT_EQ(report->num_heads, static_cast<int64_t>(config.num_heads));
    EXPECT_EQ(report->num_kv_heads, static_cast<int64_t>(config.num_kv_heads));
    EXPECT_EQ(report->head_dim, static_cast<int64_t>(config.head_dim));
    EXPECT_EQ(report->intermediate_size, static_cast<int64_t>(config.intermediate));
    EXPECT_FALSE(report->lm_head);
    EXPECT_TRUE(report->unclaimed.empty());
    EXPECT_TRUE(report->sharded_variables.empty());

    // q, k, v, gate, up column-parallel; o and down row-parallel.
    const auto claimed = roles(model);
    EXPECT_EQ(claimed.size(), 7u);
    EXPECT_EQ(row_parallel(claimed), 2u);
}

TEST(TPAnalyzerTest, ReadsTheHeadCountAReshapeInfers) {
    BlockConfig config;
    config.infer_heads = true;
    auto model = make_transformer_block(config);
    const auto report = analyze(model, 2);

    EXPECT_EQ(report->num_heads, static_cast<int64_t>(config.num_heads));
    EXPECT_EQ(report->num_kv_heads, static_cast<int64_t>(config.num_kv_heads));
    EXPECT_EQ(report->head_dim, static_cast<int64_t>(config.head_dim));
    for (uint32_t rank = 0; rank < 2; ++rank) {
        size_t attentions = 0;
        for (const auto& node : rank_model(model, rank, 2)->get_ordered_ops()) {
            if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(node))
                continue;
            ++attentions;
            EXPECT_EQ(node->get_input_partial_shape(0)[1], ov::Dimension(static_cast<int64_t>(config.num_heads / 2)));
        }
        EXPECT_EQ(attentions, 1u);
    }
}

TEST(TPAnalyzerTest, SplitsTheBiasOfColumnParallelProjections) {
    BlockConfig config;
    config.with_bias = true;
    auto model = make_transformer_block(config);
    analyze(model, 2);

    size_t split = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v1::Add>(node))
            continue;
        for (const auto& input : node->input_values())
            split += ov::is_type<ov::op::v0::Constant>(input.get_node()) && get_shard(*input.get_node()) ? 1 : 0;
    }
    EXPECT_EQ(split, 3u);  // q, k and v carry a bias in this configuration
}

TEST(TPAnalyzerTest, HandlesWeightsWithoutTransposeB) {
    BlockConfig config;
    config.transpose_b = false;  // weight laid out as [in, out]
    auto model = make_transformer_block(config);
    const auto report = analyze(model, 2);

    EXPECT_EQ(roles(model).size(), 7u);
    EXPECT_EQ(report->num_heads, static_cast<int64_t>(config.num_heads));
    EXPECT_EQ(report->intermediate_size, static_cast<int64_t>(config.intermediate));
}

TEST(TPAnalyzerTest, HandlesADenseMlp) {
    BlockConfig config;
    config.gated_mlp = false;  // down(act(up(x)))
    auto model = make_transformer_block(config);
    analyze(model, 2);

    const auto claimed = roles(model);
    EXPECT_EQ(claimed.size(), 6u);
    EXPECT_EQ(row_parallel(claimed), 2u);
}

TEST(TPAnalyzerTest, RecognizesPagedAttention) {
    BlockConfig config;
    auto model = make_paged_attention_block(config);
    const auto report = analyze(model, 2);

    EXPECT_EQ(report->attention_blocks, 1u);
    EXPECT_EQ(report->num_heads, static_cast<int64_t>(config.num_heads));
    EXPECT_EQ(report->num_kv_heads, static_cast<int64_t>(config.num_kv_heads));
    EXPECT_EQ(report->head_dim, static_cast<int64_t>(config.head_dim));
    EXPECT_EQ(roles(model).size(), 7u);
    // The cache took the role of the ReadValue / Assign pairs: no state to split.
    EXPECT_TRUE(report->sharded_variables.empty());
}

TEST(TPAnalyzerTest, ReportsTheKvCacheVariables) {
    BlockConfig config;
    config.stateful = true;
    auto model = make_transformer_block(config);
    auto variables = analyze(model, 2)->sharded_variables;
    std::sort(variables.begin(), variables.end());
    EXPECT_EQ(variables, (std::vector<std::string>{"past_key_values.0.key", "past_key_values.0.value"}));
}

namespace {

/// A model the analysis refuses on `world_size` ranks, and why.
struct AnalyzerRefusal {
    std::string name;
    std::function<std::shared_ptr<ov::Model>()> build;
    uint32_t world_size;
    ::testing::Matcher<std::string> failure;
    /// A world size the same model is split over.
    std::optional<uint32_t> accepted_on;
};

void PrintTo(const AnalyzerRefusal& refusal, std::ostream* os) {
    *os << refusal.name;
}

/// A block whose MLP has 14 quantization groups of 32: two ranks take whole groups, four do not.
std::function<std::shared_ptr<ov::Model>()> mlp_of_14_groups(Fused gate_up) {
    return [gate_up] {
        BlockConfig config;
        config.intermediate = 448;
        config.gate_up = gate_up;
        return make_transformer_block(config);
    };
}

std::vector<AnalyzerRefusal> analyzer_refusals() {
    return {
        {"ModelWithoutAttention",
         [] {
             auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 256});
             auto weights =
                 ov::op::v0::Constant::create(ov::element::f32, ov::Shape{256, 256}, std::vector<float>(65536, 0.1f));
             auto matmul = std::make_shared<ov::op::v0::MatMul>(data, weights, false, true);
             return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
         },
         2,
         HasSubstr("The model has no attention block tensor parallelism knows")},
        {"ModelWithoutAnMlp",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             // The residual stream past the attention, without the MLP added to it.
             const auto result = model->get_results().front();
             result->input(0).replace_source_output(result->get_input_node_ptr(0)->input_value(0));
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("The model has no MLP block tensor parallelism knows")},
        // A weight fed by a Parameter -- a live LoRA adapter, say -- cannot be split at compile time.
        {"ProjectionWithRuntimeWeights",
         [] {
             BlockConfig config;
             auto model = make_transformer_block(config);
             auto weights =
                 std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                         ov::Shape{config.num_heads * config.head_dim, config.hidden});
             for (const auto& op : model->get_ordered_ops()) {
                 auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op);
                 if (matmul && matmul->get_output_partial_shape(0)[2].get_length() ==
                                   static_cast<int64_t>(config.num_heads * config.head_dim)) {
                     matmul->input(1).replace_source_output(weights);
                     break;
                 }
             }
             model->add_parameters({weights});
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         ::testing::AllOf(HasSubstr("The query input of"),
                          HasSubstr("does not come from one projection with a constant weight"))},
        // The result reaches no projection, here through an op the analysis does not look through.
        {"AttentionWithoutAnOutProjection",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(op))
                     continue;
                 const auto consumers = op->output(0).get_target_inputs();
                 const auto barrier = std::make_shared<ov::op::v8::Softmax>(op->output(0), -1);
                 for (auto consumer : consumers)
                     consumer.replace_source_output(barrier);
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("No out projection follows")},
        {"ProjectionThatTransposesItsActivation",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             for (const auto& op : model->get_ordered_ops()) {
                 const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op);
                 if (!matmul)
                     continue;
                 const auto order =
                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
                 const auto transposed = std::make_shared<ov::op::v1::Transpose>(matmul->input_value(0), order);
                 const auto replacement = std::make_shared<ov::op::v0::MatMul>(transposed,
                                                                               matmul->input_value(1),
                                                                               true,
                                                                               matmul->get_transpose_b());
                 replacement->set_friendly_name("transposing_projection");
                 ov::replace_node(matmul, replacement);
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("Projection 'transposing_projection' transposes its activation input")},
        // A fused qkv_proj is split into exactly Q, K and V, here into four parts.
        {"FusedProjectionNotSplitIntoQKV",
         [] {
             BlockConfig config;
             config.qkv = Fused::VARIADIC_SPLIT;
             auto model = make_transformer_block(config);
             const auto q = static_cast<int64_t>(config.num_heads * config.head_dim);
             const auto kv = static_cast<int64_t>(config.num_kv_heads * config.head_dim);
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v1::VariadicSplit>(op))
                     continue;
                 const auto lengths = ov::op::v0::Constant::create(ov::element::i64,
                                                                   ov::Shape{4},
                                                                   std::vector<int64_t>{q, kv, kv / 2, kv / 2});
                 const auto split =
                     std::make_shared<ov::op::v1::VariadicSplit>(op->input_value(0), op->input_value(1), lengths);
                 op->output(0).replace(split->output(0));
                 op->output(1).replace(split->output(1));
                 op->output(2).replace(
                     std::make_shared<ov::op::v0::Concat>(ov::OutputVector{split->output(2), split->output(3)}, -1));
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("The fused projection 'qkv_proj' is not split into Q, K and V")},
        {"AttentionWithTwoInputsFromOneProjection",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             for (const auto& op : model->get_ordered_ops()) {
                 if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(op)) {
                     // V reads the key projection.
                     projection_of(op->input_value(2)).replace(projection_of(op->input_value(1)));
                     break;
                 }
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("takes two of its inputs from one projection")},
        // The heads are read from the Reshape after the query projection, which needs a constant shape.
        {"AttentionWhoseHeadLayoutItCannotRead",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(op))
                     continue;
                 // attention <- Transpose <- Reshape
                 const auto reshape = op->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
                 reshape->input(1).replace_source_output(
                     std::make_shared<ov::op::v0::Convert>(reshape->input_value(1), ov::element::i64));
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("Cannot read the head layout of")},
        {"PagedAttentionWhoseRecordedKvHeadsDiffer",
         [] {
             BlockConfig config;
             auto model = make_paged_attention_block(config);
             for (const auto& op : model->get_ordered_ops()) {
                 if (ov::is_type<ov::op::PagedAttentionExtension>(op))
                     op->get_rt_info()["num_k_heads"] = config.num_kv_heads + 1;
             }
             return model;
         },
         2,
         HasSubstr("records another KV head count in rt_info than its projections have")},
        // An attention that broadcasts its one KV head itself has no broadcast for the ranks to take their share of.
        {"GroupedQueryAttentionWithoutABroadcastOfItsKvHeads",
         [] {
             BlockConfig config;
             config.num_kv_heads = 1;
             auto model = make_transformer_block(config);
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(op))
                     continue;
                 for (const size_t i : {1, 2}) {
                     // Reshape(Multiply(Unsqueeze(kv), ones)) -> kv
                     const auto unsqueeze = op->get_input_node_ptr(i)->get_input_node_ptr(0)->get_input_node_ptr(0);
                     op->input(i).replace_source_output(unsqueeze->input_value(0));
                 }
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("No broadcast of the KV heads to the query heads found for")},
        // With fewer KV heads than ranks, every rank expands its KV head to its share of the query group: a group size
        // that is computed rather than constant cannot be given that share.
        {"GroupExpansionWithAComputedGroupSize",
         [] {
             BlockConfig config;
             config.num_kv_heads = 2;
             const auto group = config.num_heads / config.num_kv_heads;
             auto model = make_transformer_block(config);
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(op))
                     continue;
                 for (const size_t i : {1, 2}) {
                     // Reshape(Multiply(Unsqueeze(kv), ones)) -> Reshape(Broadcast(Unsqueeze(kv), ShapeOf(ones)))
                     const auto multiply = op->get_input_node_shared_ptr(i)->get_input_node_shared_ptr(0);
                     const auto ones = ov::op::v0::Constant::create(ov::element::f32,
                                                                    ov::Shape{1, 1, group, 1, 1},
                                                                    std::vector<float>(group, 1));
                     const auto expansion =
                         std::make_shared<ov::op::v3::Broadcast>(multiply->input_value(0),
                                                                 std::make_shared<ov::op::v3::ShapeOf>(ones),
                                                                 ov::op::BroadcastType::BIDIRECTIONAL);
                     expansion->set_friendly_name("computed_expansion");
                     ov::replace_node(multiply, expansion);
                 }
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         4,
         HasSubstr("Cannot adapt 'computed_expansion' to the share of a rank")},
        // Every rank gets its share of the split lengths of a fused projection, which need to be constant.
        {"FusedProjectionSplitByComputedLengths",
         [] {
             BlockConfig config;
             config.qkv = Fused::VARIADIC_SPLIT;
             auto model = make_transformer_block(config);
             for (const auto& op : model->get_ordered_ops()) {
                 if (!ov::is_type<ov::op::v1::VariadicSplit>(op))
                     continue;
                 op->input(2).replace_source_output(
                     std::make_shared<ov::op::v0::Convert>(op->input_value(2), ov::element::i64));
                 op->set_friendly_name("qkv_split");
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("The split lengths of 'qkv_split' are not constant")},
        // A gate_up_proj whose gate is one feature wide, broadcast over the up part: its parts are not the MLP's
        // intermediate size.
        {"FusedGateUpWhosePartsDoNotMatchItsDownProjection",
         [] {
             BlockConfig config;
             config.gate_up = Fused::VARIADIC_SPLIT;
             auto model = make_transformer_block(config);
             const auto size = static_cast<int64_t>(config.intermediate);
             for (const auto& op : model->get_ordered_ops()) {
                 if (op->get_friendly_name() != "gate_up_proj")
                     continue;
                 const auto split = op->get_output_target_inputs(0).begin()->get_node()->shared_from_this();
                 auto gate_up =
                     make_projection(op->input_value(0), config.hidden, config.intermediate + 1, config, false, 5);
                 gate_up->set_friendly_name("gate_up_proj");
                 const auto parts = split_features(gate_up, {1, size}, Fused::VARIADIC_SPLIT);
                 split->output(0).replace(parts[0]);
                 split->output(1).replace(parts[1]);
                 break;
             }
             model->validate_nodes_and_infer_types();
             return model;
         },
         2,
         HasSubstr("The parts of 'gate_up_proj' do not match its down projection")},
        // Every rank takes an equal share of the attention heads.
        {"KvHeadsTheRanksDoNotDivide",
         [] {
             return make_transformer_block(BlockConfig{});
         },
         5,
         HasSubstr("The 12 KV heads and 24 query heads do not divide evenly over 5 ranks")},
        {"FewerKvHeadsThanRanksThatDoNotDivideThem",
         [] {
             BlockConfig config;
             config.num_heads = 12;
             config.num_kv_heads = 2;
             return make_transformer_block(config);
         },
         3,
         HasSubstr("The 2 KV heads and 12 query heads do not divide evenly over 3 ranks")},
        // The KV states and the cache describe every attention block with one replication factor: blocks with 2 and 4
        // KV heads are refused on four ranks, where two ranks share each of the first block's KV heads and none of the
        // second's, and accepted on two, where no rank shares one.
        {"AttentionBlocksThatShareTheirKvHeadsDifferently",
         [] {
             BlockConfig two;
             two.num_heads = 12;
             two.num_kv_heads = 2;
             BlockConfig four = two;
             four.num_kv_heads = 4;
             return make_two_blocks(two, four);
         },
         4,
         HasSubstr("shares its KV heads over the ranks unlike an earlier attention block"),
         2},
        // Every rank takes an equal share of the MLP in whole quantization groups.
        {"GateAndUpTheRanksDoNotDivide",
         mlp_of_14_groups(Fused::NONE),
         4,
         HasSubstr("does not divide over 4 ranks in units of 32"),
         2},
        {"GateUpProjTheRanksDoNotDivide",
         mlp_of_14_groups(Fused::SPLIT),
         4,
         HasSubstr("does not divide over 4 ranks in units of 32"),
         2},
        // Six query heads of 32 per rank on four ranks: a rank boundary inside a group of 128 of the O projection.
        {"WeightGroupCutByARank",
         [] {
             BlockConfig config;
             config.group_size = 128;
             config.intermediate = 1536;
             return make_transformer_block(config);
         },
         4,
         HasSubstr("cannot be split over 4 ranks: a rank takes 192 of its 768 features, which is not a whole number "
                   "of the groups of 128"),
         3},
        {"WeightChainThroughAnOpItDoesNotCut",
         [] {
             auto model = make_transformer_block(BlockConfig{});
             for (const auto& node : model->get_ordered_ops()) {
                 if (ov::is_type<ov::op::v0::MatMul>(node) &&
                     ov::is_type<ov::op::v1::Reshape>(node->get_input_node_ptr(0))) {
                     transpose_twice(node);
                     break;
                 }
             }
             return model;
         },
         2,
         HasSubstr("its weight chain passes through Transpose")},
    };
}

class TPAnalyzerRefusalTest : public ::testing::TestWithParam<AnalyzerRefusal> {};

}  // namespace

TEST_P(TPAnalyzerRefusalTest, SaysWhyItRefusesTheModel) {
    const auto& refusal = GetParam();
    const auto model = refusal.build();
    OV_EXPECT_THROW(analyze(model, refusal.world_size), ov::Exception, refusal.failure);
    if (refusal.accepted_on) {
        EXPECT_NO_THROW(analyze(refusal.build(), *refusal.accepted_on));
    }
}

INSTANTIATE_TEST_SUITE_P(TPAnalyzer,
                         TPAnalyzerRefusalTest,
                         ::testing::ValuesIn(analyzer_refusals()),
                         [](const ::testing::TestParamInfo<AnalyzerRefusal>& info) {
                             return info.param.name;
                         });

// Weights of whole bytes and 4-bit ones are split; other packings are rejected, naming the weight.
class TPAnalyzerWeightTypeTest : public ::testing::TestWithParam<ov::element::Type> {
protected:
    static std::shared_ptr<ov::Model> with_weight_type(ov::element::Type type) {
        auto model = make_transformer_block(BlockConfig{});
        for (const auto& op : model->get_ordered_ops()) {
            const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op);
            if (constant && constant->get_element_type() == ov::element::u4 && constant->get_shape().size() == 3) {
                const auto replacement = ov::op::v0::Constant::create(type, constant->get_shape(), {0});
                replacement->set_friendly_name("packed_weight");
                constant->output(0).replace(replacement->output(0));
                break;
            }
        }
        model->validate_nodes_and_infer_types();
        return model;
    }

public:
    static std::string name(const ::testing::TestParamInfo<ov::element::Type>& info) {
        return info.param.get_type_name();
    }
};

using TPAnalyzerSplitWeightTypeTest = TPAnalyzerWeightTypeTest;
using TPAnalyzerRejectedWeightTypeTest = TPAnalyzerWeightTypeTest;

TEST_P(TPAnalyzerSplitWeightTypeTest, SplitsWeightsOfWholeBytesOrFourBits) {
    EXPECT_NO_THROW(analyze(with_weight_type(GetParam()), 2));
}

TEST_P(TPAnalyzerRejectedWeightTypeTest, RejectsOtherPackingsNamingTheWeight) {
    OV_EXPECT_THROW(
        analyze(with_weight_type(GetParam()), 2),
        ov::Exception,
        HasSubstr("weight constant 'packed_weight' of element type " + std::string(GetParam().get_type_name())));
}

INSTANTIATE_TEST_SUITE_P(
    TPAnalyzer,
    TPAnalyzerSplitWeightTypeTest,
    ::testing::Values(ov::element::u8, ov::element::i8, ov::element::f16, ov::element::i4, ov::element::nf4),
    TPAnalyzerWeightTypeTest::name);

INSTANTIATE_TEST_SUITE_P(TPAnalyzer,
                         TPAnalyzerRejectedWeightTypeTest,
                         ::testing::Values(ov::element::u1, ov::element::u2, ov::element::u3, ov::element::u6),
                         TPAnalyzerWeightTypeTest::name);

TEST(TPAnalyzerTest, SplitsTheVocabularyProjection) {
    auto model = make_block_with_lm_head(BlockConfig{}, 1024);
    const auto report = analyze(model, 4);

    EXPECT_TRUE(report->lm_head);
    EXPECT_TRUE(report->unclaimed.empty());
    const auto claimed = roles(model);
    ASSERT_EQ(claimed.count("lm_head"), 1u);
    EXPECT_EQ(claimed.at("lm_head").strategy, ShardStrategy::COLUMN_PARALLEL);
    EXPECT_EQ(claimed.at("lm_head").collective, Collective::GATHER);
}

TEST(TPAnalyzerTest, LeavesAVocabularyThatDoesNotDivideWhole) {
    // 1022 = 2 * 7 * 73: splits in two, never in four.
    auto two = make_block_with_lm_head(BlockConfig{}, 1022);
    EXPECT_TRUE(analyze(two, 2)->lm_head);

    auto four = make_block_with_lm_head(BlockConfig{}, 1022);
    const auto report = analyze(four, 4);
    EXPECT_FALSE(report->lm_head);
    EXPECT_EQ(report->unclaimed, std::vector<std::string>{"lm_head"});
    EXPECT_EQ(roles(four).count("lm_head"), 0u);
}

TEST(TPAnalyzerTest, LeavesTheVocabularyProjectionWholeOnRequest) {
    auto model = make_block_with_lm_head(BlockConfig{}, 1024);
    const auto report = analyze(model, 2, /*shard_lm_head=*/false);
    EXPECT_FALSE(report->lm_head);
    EXPECT_EQ(report->unclaimed, std::vector<std::string>{"lm_head"});
}

namespace {

constexpr size_t lm_head_vocab = 1024;

/// What the logits pass through on their way to the model output, and whether the projection is cut then.
struct LmHeadTail {
    std::string name;
    std::function<void(ov::Model&, ov::Input<ov::Node>)> attach;
    bool cut;
};

void PrintTo(const LmHeadTail& tail, std::ostream* os) {
    *os << tail.name;
}

std::shared_ptr<ov::Node> convert_to_f16(ov::Input<ov::Node> result) {
    auto converted = std::make_shared<ov::op::v0::Convert>(result.get_source_output(), ov::element::f16);
    result.replace_source_output(converted);
    return converted;
}

class TPAnalyzerLmHeadTest : public ::testing::TestWithParam<LmHeadTail> {};

}  // namespace

// Only MatMul [-> Convert] -> Result is cut: with a bias, a second reader of the logits or of their Convert, or a
// weight it cannot cut at compile time, the vocabulary projection stays whole and the analysis goes on.
TEST_P(TPAnalyzerLmHeadTest, CutsTheVocabularyProjectionInItsPlainFormOnly) {
    auto model = make_block_with_lm_head(BlockConfig{}, lm_head_vocab);
    GetParam().attach(*model, model->get_results().front()->input(0));
    model->validate_nodes_and_infer_types();
    const auto report = analyze(model, 2);
    EXPECT_EQ(report->lm_head, GetParam().cut);
    EXPECT_EQ(report->unclaimed, GetParam().cut ? std::vector<std::string>{} : std::vector<std::string>{"lm_head"});
}

INSTANTIATE_TEST_SUITE_P(
    TPAnalyzer,
    TPAnalyzerLmHeadTest,
    ::testing::Values(LmHeadTail{"Convert",
                                 [](ov::Model&, ov::Input<ov::Node> result) {
                                     convert_to_f16(result);
                                 },
                                 true},
                      LmHeadTail{"ConvertReadTwice",
                                 [](ov::Model& model, ov::Input<ov::Node> result) {
                                     model.add_results({std::make_shared<ov::op::v0::Result>(convert_to_f16(result))});
                                 },
                                 false},
                      LmHeadTail{"LogitsReadTwice",
                                 [](ov::Model& model, ov::Input<ov::Node> result) {
                                     model.add_results(
                                         {std::make_shared<ov::op::v0::Result>(result.get_source_output())});
                                 },
                                 false},
                      LmHeadTail{"Bias",
                                 [](ov::Model&, ov::Input<ov::Node> result) {
                                     auto bias = ov::op::v0::Constant::create(ov::element::f32,
                                                                              ov::Shape{lm_head_vocab},
                                                                              std::vector<float>(lm_head_vocab, 0.5f));
                                     result.replace_source_output(
                                         std::make_shared<ov::op::v1::Add>(result.get_source_output(), bias));
                                 },
                                 false},
                      LmHeadTail{"WeightThroughTwoTransposes",
                                 [](ov::Model&, ov::Input<ov::Node> result) {
                                     transpose_twice(result.get_source_output().get_node_shared_ptr());
                                 },
                                 false}),
    [](const ::testing::TestParamInfo<LmHeadTail>& info) {
        return info.param.name;
    });

namespace {

/// The IRs listed in OV_MP_TEST_MODELS (paths separated by ':'); none without it.
std::vector<std::string> listed_models() {
    std::vector<std::string> paths;
    if (const char* list = std::getenv("OV_MP_TEST_MODELS")) {
        std::stringstream stream(list);
        for (std::string path; std::getline(stream, path, ':');) {
            if (!path.empty())
                paths.push_back(path);
        }
    }
    return paths;
}

/// An IR and the world size to split it over.
using ModelOnRanks = std::tuple<std::string, uint32_t>;

class TPAnalyzerModelsTest : public ::testing::TestWithParam<ModelOnRanks> {};

}  // namespace

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(TPAnalyzerModelsTest);

// Real models, listed in OV_MP_TEST_MODELS (IR paths separated by ':').
TEST_P(TPAnalyzerModelsTest, BuildEveryRankModel) {
    const auto& [path, world_size] = GetParam();
    ov::Core core;
    const auto model = core.read_model(path);
    const auto tables = gather_tables(model);
    auto analyzed = model->clone();
    const auto report = analyze(analyzed, world_size);
    EXPECT_EQ(report->attention_blocks, report->mlp_blocks);
    EXPECT_TRUE(report->unclaimed.empty()) << report->unclaimed.front();
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        const auto model_of_rank = rank_model(analyzed, rank, world_size);
        EXPECT_EQ(count_ops_of_type(model_of_rank, ov::op::internal::CollectiveAllReduce::get_type_info_static()),
                  2 * report->attention_blocks);
        EXPECT_EQ(count_ops_of_type(model_of_rank, ov::op::internal::CollectiveGather::get_type_info_static()),
                  report->lm_head ? 1u : 0u);
        EXPECT_EQ(gather_tables(model_of_rank), tables) << "an embedding table was cut";
    }
}

INSTANTIATE_TEST_SUITE_P(TPAnalyzerModels,
                         TPAnalyzerModelsTest,
                         ::testing::Combine(::testing::ValuesIn(listed_models()), ::testing::Values(2u, 4u)),
                         [](const ::testing::TestParamInfo<ModelOnRanks>& info) {
                             auto stem = std::filesystem::path(std::get<0>(info.param)).stem().string();
                             for (auto& c : stem) {
                                 if (!std::isalnum(static_cast<unsigned char>(c)))
                                     c = '_';
                             }
                             // The index tells two models of one name apart.
                             return std::to_string(info.index / 2) + "_" + stem + "_world" +
                                    std::to_string(std::get<1>(info.param));
                         });

TEST(TPAnalyzerTest, GivesTheRanksDifferentSlices) {
    auto analyzed = make_transformer_block(BlockConfig{});
    analyze(analyzed, 2);
    const auto comparator = FunctionsComparator::with_default()
                                .enable(FunctionsComparator::CONST_VALUES)
                                .enable(FunctionsComparator::ATTRIBUTES);
    EXPECT_FALSE(comparator.compare(rank_model(analyzed, 0, 2), rank_model(analyzed, 1, 2)).valid);
}

// A shared weight (a tied embedding and LM head) is cut for the projection only.
TEST(TPAnalyzerTest, CutsASharedWeightForTheProjectionOnly) {
    auto model = make_block_with_lm_head(BlockConfig{}, 1024);
    std::shared_ptr<ov::Node> lm_head;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == "lm_head")
            lm_head = node;
    }
    ASSERT_NE(lm_head, nullptr);
    const auto weight = lm_head->input_value(1);
    auto other = std::make_shared<ov::op::v0::Result>(weight);
    model->add_results({other});

    TPLayerAnalyzer(TPAnalyzerConfig{2, true}).run_on_model(model);
    EXPECT_EQ(get_shard(*other->get_input_node_ptr(0)), nullptr) << "the other reader's weight was claimed";
    EXPECT_NE(lm_head->get_input_node_ptr(1), other->get_input_node_ptr(0));
}

// A tied embedding: the table the Gather reads stays whole on every rank, the LM head is cut.
TEST(TPAnalyzerTest, KeepsATiedEmbeddingTableWhole) {
    constexpr size_t vocab = 1024;
    auto model = make_block_with_lm_head(BlockConfig{}, vocab);
    std::shared_ptr<ov::Node> lm_head;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == "lm_head")
            lm_head = node;
    }
    ASSERT_NE(lm_head, nullptr);
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
    auto embedding = std::make_shared<ov::op::v8::Gather>(lm_head->input_value(1), ids, axis);
    embedding->set_friendly_name("embedding");
    model->add_parameters({ids});
    model->add_results({std::make_shared<ov::op::v0::Result>(embedding)});

    const auto tables = gather_tables(model);
    ASSERT_EQ(tables.at("embedding"), (ov::PartialShape{vocab, BlockConfig{}.hidden}));
    auto report = std::make_shared<TPAnalysisReport>();
    TPLayerAnalyzer(TPAnalyzerConfig{2, true}, report).run_on_model(model);
    ASSERT_TRUE(report->lm_head);
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const auto model_of_rank = rank_model(model, rank, 2);
        EXPECT_EQ(gather_tables(model_of_rank), tables) << "rank " << rank;
        for (const auto& node : model_of_rank->get_ordered_ops()) {
            if (node->get_friendly_name() == "lm_head") {
                EXPECT_EQ(node->get_input_partial_shape(1), (ov::PartialShape{vocab / 2, BlockConfig{}.hidden}));
            }
        }
    }
}

// The report prices the cut copy a tied LM head adds on every rank; an LM head with a weight of
// its own adds none.
TEST(TPAnalyzerTest, ReportsTheCopyATiedLmHeadAdds) {
    constexpr size_t vocab = 1024;
    const auto tied = [] {
        auto model = make_block_with_lm_head(BlockConfig{}, vocab);
        for (const auto& node : model->get_ordered_ops()) {
            if (node->get_friendly_name() != "lm_head")
                continue;
            auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
            auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
            auto embedding = std::make_shared<ov::op::v8::Gather>(node->input_value(1), ids, axis);
            model->add_parameters({ids});
            model->add_results({std::make_shared<ov::op::v0::Result>(embedding)});
            break;
        }
        return model;
    };
    EXPECT_EQ(analyze(make_block_with_lm_head(BlockConfig{}, vocab), 2)->lm_head_copy_bytes, 0u);
    const auto on_two = analyze(tied(), 2)->lm_head_copy_bytes;
    // At least half of the u4 table itself.
    EXPECT_GE(on_two, vocab * BlockConfig{}.hidden / 2 / 2);
    EXPECT_EQ(analyze(tied(), 4)->lm_head_copy_bytes, on_two / 2);
}

}  // namespace ov::mp::tp::tests

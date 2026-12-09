// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/tp_all_reduce.hpp"
#include "openvino/op/tp_gather.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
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

TEST(TPAnalyzerTest, RejectsAProjectionWithRuntimeWeights) {
    // A weight fed by a Parameter -- a live LoRA adapter, say -- cannot be split at compile time.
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

    EXPECT_THROW(analyze(model, 2), ov::Exception);
}

// Every rank takes an equal share of the attention heads: 12 KV heads on 5 ranks are refused, and
// so are 2 KV heads on 3 ranks (more ranks than KV heads).
TEST(TPAnalyzerTest, RejectsKvHeadsTheRanksDoNotDivide) {
    BlockConfig config;
    OV_EXPECT_THROW(analyze(make_transformer_block(config), 5),
                    ov::Exception,
                    HasSubstr("Model has 24 Q heads and 12 KV heads; world size 5 does not divide them evenly"));
    config.num_heads = 12;
    config.num_kv_heads = 2;
    OV_EXPECT_THROW(analyze(make_transformer_block(config), 3),
                    ov::Exception,
                    HasSubstr("Model has 12 Q heads and 2 KV heads; world size 3 does not divide them evenly"));
}

// Every rank takes an equal share of the MLP in whole quantization groups: 14 groups of 32 split
// over two ranks, not over four, with a gate and an up projection or one gate_up_proj.
TEST(TPAnalyzerTest, RejectsAnMlpTheRanksDoNotDivide) {
    for (const auto gate_up : {Fused::NONE, Fused::SPLIT}) {
        SCOPED_TRACE(gate_up == Fused::NONE ? "gate and up" : "gate_up_proj");
        BlockConfig config;
        config.intermediate = 448;
        config.gate_up = gate_up;
        EXPECT_NO_THROW(analyze(make_transformer_block(config), 2));
        OV_EXPECT_THROW(analyze(make_transformer_block(config), 4),
                        ov::Exception,
                        HasSubstr("world size 4 does not divide the MLP's intermediate size 448 evenly in quantization "
                                  "groups of 32 (14 unit(s))"));
    }
}

// Every weight is cut at compile time: a rank boundary inside a quantization group of the O
// projection (six query heads of 32 per rank on four ranks, groups of 128), or a weight chain
// through an op the analysis does not cut, fails the compilation, saying why.
TEST(TPAnalyzerTest, RejectsAWeightItCannotCutAtCompileTime) {
    BlockConfig config;
    config.group_size = 128;
    config.intermediate = 1536;
    EXPECT_NO_THROW(analyze(make_transformer_block(config), 3));
    OV_EXPECT_THROW(analyze(make_transformer_block(config), 4),
                    ov::Exception,
                    HasSubstr("cannot be split over 4 ranks: a rank takes 192 of its 768 features, which is not a "
                              "whole number of the groups of 128"));

    auto model = make_transformer_block(BlockConfig{});
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::MatMul>(node) && ov::is_type<ov::op::v1::Reshape>(node->get_input_node_ptr(0))) {
            transpose_twice(node);
            break;
        }
    }
    OV_EXPECT_THROW(analyze(model, 2), ov::Exception, HasSubstr("its weight chain passes through Transpose"));
}

// Weights of whole bytes and 4-bit ones are split; other packings are rejected, naming the weight.
TEST(TPAnalyzerTest, SplitsOnlyWeightsOfWholeBytesOrFourBits) {
    auto with_weight_type = [](ov::element::Type type) {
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
    };
    for (const auto type : {ov::element::u8, ov::element::i8, ov::element::f16, ov::element::i4, ov::element::nf4})
        EXPECT_NO_THROW(analyze(with_weight_type(type), 2)) << type;
    for (const auto type : {ov::element::u1, ov::element::u2, ov::element::u3, ov::element::u6}) {
        OV_EXPECT_THROW(analyze(with_weight_type(type), 2),
                        ov::Exception,
                        ::testing::HasSubstr("weight constant 'packed_weight' of element type " +
                                             std::string(type.get_type_name())));
    }
}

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

// A vocabulary projection whose weight cannot be cut at compile time stays whole.
TEST(TPAnalyzerTest, LeavesAVocabularyProjectionItCannotCutWhole) {
    auto model = make_block_with_lm_head(BlockConfig{}, 1024);
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == "lm_head")
            transpose_twice(node);
    }
    const auto report = analyze(model, 2);
    EXPECT_FALSE(report->lm_head);
    EXPECT_EQ(report->unclaimed, std::vector<std::string>{"lm_head"});
}

TEST(TPAnalyzerTest, LeavesTheVocabularyProjectionWholeOnRequest) {
    auto model = make_block_with_lm_head(BlockConfig{}, 1024);
    const auto report = analyze(model, 2, /*shard_lm_head=*/false);
    EXPECT_FALSE(report->lm_head);
    EXPECT_EQ(report->unclaimed, std::vector<std::string>{"lm_head"});
}

// Real models, listed in OV_MP_TEST_MODELS (IR paths separated by ':').
TEST(TPAnalyzerModels, BuildEveryRankModel) {
    const char* list = std::getenv("OV_MP_TEST_MODELS");
    if (list == nullptr || *list == 0)
        GTEST_SKIP() << "set OV_MP_TEST_MODELS to IR paths separated by ':'";
    ov::Core core;
    std::stringstream paths(list);
    std::string path;
    while (std::getline(paths, path, ':')) {
        const auto model = core.read_model(path);
        const auto tables = gather_tables(model);
        for (const uint32_t world_size : {2u, 4u}) {
            SCOPED_TRACE(path + " on " + std::to_string(world_size) + " ranks");
            auto analyzed = model->clone();
            const auto report = analyze(analyzed, world_size);
            EXPECT_EQ(report->attention_blocks, report->mlp_blocks);
            EXPECT_TRUE(report->unclaimed.empty()) << report->unclaimed.front();
            for (uint32_t rank = 0; rank < world_size; ++rank) {
                const auto model_of_rank = rank_model(analyzed, rank, world_size);
                EXPECT_EQ(count_ops_of_type(model_of_rank, ov::op::internal::TPAllReduce::get_type_info_static()),
                          2 * report->attention_blocks);
                EXPECT_EQ(count_ops_of_type(model_of_rank, ov::op::internal::TPGather::get_type_info_static()),
                          report->lm_head ? 1u : 0u);
                EXPECT_EQ(gather_tables(model_of_rank), tables) << "an embedding table was cut";
            }
        }
    }
}

TEST(TPAnalyzerTest, GivesTheRanksDifferentSlices) {
    auto analyzed = make_transformer_block(BlockConfig{});
    analyze(analyzed, 2);
    const auto comparator = FunctionsComparator::with_default()
                                .enable(FunctionsComparator::CONST_VALUES)
                                .enable(FunctionsComparator::ATTRIBUTES);
    EXPECT_FALSE(comparator.compare(rank_model(analyzed, 0, 2), rank_model(analyzed, 1, 2)).valid);
}

TEST(TPAnalyzerTest, RejectsAModelWithoutAttention) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 256});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{256, 256}, std::vector<float>(65536, 0.1f));
    auto matmul = std::make_shared<ov::op::v0::MatMul>(data, weights, false, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    OV_EXPECT_THROW(TPLayerAnalyzer(TPAnalyzerConfig{2, true}).run_on_model(model),
                    ov::Exception,
                    HasSubstr("Could not identify transformer layers"));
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

TEST(TPAnalyzerTest, RecognizesGatedOutputAttention) {
    for (const auto split : {GateSplit::VARIADIC_CONSTANT, GateSplit::VARIADIC_DYNAMIC, GateSplit::SPLIT}) {
        for (const bool paged : {false, true}) {
            SCOPED_TRACE((paged ? "paged_" : "sdpa_") + std::to_string(static_cast<int>(split)));
            BlockConfig config;
            config.attn_output_gate = true;
            config.gate_split = split;
            config.q_branch_reshape = true;
            config.qk_norm = true;
            config.with_bias = true;
            config.stateful = !paged;

            auto model = paged ? make_paged_attention_block(config) : make_transformer_block(config);
            const auto report = analyze(model, 2);

            EXPECT_EQ(report->attention_blocks, 1u);
            EXPECT_EQ(report->mlp_blocks, 1u);
            EXPECT_EQ(report->num_heads, static_cast<int64_t>(config.num_heads));
            EXPECT_EQ(report->num_kv_heads, static_cast<int64_t>(config.num_kv_heads));
            EXPECT_EQ(report->head_dim, static_cast<int64_t>(config.head_dim));
            EXPECT_TRUE(report->unclaimed.empty());
            const auto claimed = roles(model);
            EXPECT_EQ(claimed.size(), 7u);
            EXPECT_EQ(row_parallel(claimed), 2u);
        }
    }
}

TEST(TPAnalyzerTest, RecognizesGatedOutputAttentionWithFewKvHeads) {
    // Qwen3.5 geometry: Q=32, KV=2, head_dim=256, int4 group_size=128 at N=2, 4, 8.
    BlockConfig config;
    config.hidden = 256;
    config.num_heads = 32;
    config.num_kv_heads = 2;
    config.head_dim = 256;
    config.intermediate = 1024;
    config.group_size = 128;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;

    for (const bool paged : {false, true}) {
        config.stateful = !paged;
        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE((paged ? "paged_world" : "sdpa_world") + std::to_string(world_size));
            auto model = paged ? make_paged_attention_block(config) : make_transformer_block(config);
            const auto report = analyze(model, world_size);

            EXPECT_EQ(report->attention_blocks, 1u);
            EXPECT_EQ(report->num_heads, 32);
            EXPECT_EQ(report->num_kv_heads, 2);
            EXPECT_EQ(report->head_dim, 256);
            EXPECT_EQ(report->kv_replicas, world_size > 2 ? world_size / 2 : 1u);
            EXPECT_TRUE(report->unclaimed.empty());
            EXPECT_EQ(roles(model).size(), 7u);
            for (uint32_t rank = 0; rank < world_size; ++rank)
                EXPECT_NO_THROW(rank_model(model, rank, world_size)) << "rank " << rank;
        }
    }
}

TEST(TPAnalyzerTest, RecognizesGatedOutputAttentionAfterSDPAToPagedAttention) {
    // Run real SDPAToPagedAttention on a synthetic stateful Qwen3.5-like gated attention model.
    BlockConfig config;
    config.hidden = 256;
    config.num_heads = 32;
    config.num_kv_heads = 2;
    config.head_dim = 64;
    config.intermediate = 512;
    config.group_size = 32;
    config.stateful = true;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;

    auto make_stateful_for_pa = [&]() {
        const auto base = make_transformer_block(config);
        // Replace the generic "input" parameter with input_ids -> Gather(embedding) and insert
        // beam_idx Gather on the KV ReadValues, matching optimum-intel exports for SDPAToPagedAttention.
        auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
        input_ids->set_friendly_name("input_ids");
        input_ids->output(0).set_names({"input_ids"});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
        beam_idx->set_friendly_name("beam_idx");
        beam_idx->output(0).set_names({"beam_idx"});
        auto table = ov::op::v0::Constant::create(ov::element::f32,
                                                  ov::Shape{16, config.hidden},
                                                  std::vector<float>(16 * config.hidden, 0.05f));
        auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
        auto embeds = std::make_shared<ov::op::v8::Gather>(table, input_ids, axis0);
        auto old_input = base->get_parameters()[0];
        old_input->output(0).replace(embeds->output(0));

        for (const auto& op : base->get_ordered_ops()) {
            if (auto rv = ov::as_type_ptr<ov::op::v6::ReadValue>(op)) {
                auto info = rv->get_variable()->get_info();
                info.data_shape[0] = ov::Dimension::dynamic();
                rv->get_variable()->update(info);
                const auto targets = rv->output(0).get_target_inputs();
                auto gathered = std::make_shared<ov::op::v8::Gather>(rv->output(0), beam_idx, axis0);
                for (const auto& t : targets)
                    t.replace_source_output(gathered->output(0));
            } else if (auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(op)) {
                // StateManagementPattern matches Unsqueeze -> v3::Broadcast -> Reshape for GQA repeat_kv.
                if (ov::is_type<ov::op::v0::Unsqueeze>(mul->get_input_node_ptr(0)) &&
                    ov::is_type<ov::op::v0::Constant>(mul->get_input_node_ptr(1))) {
                    const auto group = static_cast<int64_t>(config.num_heads / config.num_kv_heads);
                    auto bshape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{1, 1, group, 1, 1});
                    auto bcst = std::make_shared<ov::op::v3::Broadcast>(mul->input_value(0),
                                                                        bshape,
                                                                        ov::op::BroadcastType::BIDIRECTIONAL);
                    mul->output(0).replace(bcst->output(0));
                }
            } else if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                // StateManagementPattern matches 4-, 5-, or 6-input SDPA (with attention mask).
                auto mask = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 1}, {0.0f});
                auto sdpa4 = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa->input_value(0),
                                                                                      sdpa->input_value(1),
                                                                                      sdpa->input_value(2),
                                                                                      mask,
                                                                                      /*causal=*/true);
                sdpa->output(0).replace(sdpa4->output(0));
            }
        }

        auto model = std::make_shared<ov::Model>(base->get_results(),
                                                 base->get_sinks(),
                                                 ov::ParameterVector{input_ids, beam_idx},
                                                 "TPTestGatedSDPAToPA");
        model->validate_nodes_and_infer_types();
        ov::pass::SDPAToPagedAttention().run_on_model(model);
        return model;
    };

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto model = make_stateful_for_pa();
        ASSERT_EQ(count_ops_of_type(model, ov::op::PagedAttentionExtension::get_type_info_static()), 1u);

        const auto report = analyze(model, world_size);
        EXPECT_EQ(report->attention_blocks, 1u);
        EXPECT_EQ(report->mlp_blocks, 1u);
        EXPECT_EQ(report->num_heads, 32);
        EXPECT_EQ(report->num_kv_heads, 2);
        EXPECT_EQ(report->head_dim, 64);
        EXPECT_EQ(report->kv_replicas, world_size > 2 ? world_size / 2 : 1u);
        EXPECT_TRUE(report->unclaimed.empty());
        EXPECT_EQ(roles(model).size(), 7u);

        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto shard = rank_model(model, rank, world_size);
            EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 2u);
            for (const auto& op : shard->get_ordered_ops()) {
                if (!ov::is_type<ov::op::PagedAttentionExtension>(op))
                    continue;
                EXPECT_EQ(op->get_input_partial_shape(0)[1].get_length(), static_cast<int64_t>(32 / world_size * 64));
                EXPECT_EQ(op->get_input_partial_shape(1)[1].get_length(), 64);
                EXPECT_EQ(op->get_rt_info().at("num_k_heads").as<int64_t>(), 1);
                EXPECT_EQ(op->get_rt_info().at("num_v_heads").as<int64_t>(), 1);
            }
        }
    }
}

TEST(TPAnalyzerTest, Recognizes3DGatedOutputPagedAttention) {
    BlockConfig config;
    config.hidden = 256;
    config.num_heads = 32;
    config.num_kv_heads = 2;
    config.head_dim = 64;
    config.intermediate = 512;
    config.group_size = 32;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto model = make_3d_gated_paged_attention_block(config);
        const auto report = analyze(model, world_size);

        EXPECT_EQ(report->attention_blocks, 1u);
        EXPECT_EQ(report->num_heads, 32);
        EXPECT_EQ(report->num_kv_heads, 2);
        EXPECT_EQ(report->head_dim, 64);
        EXPECT_EQ(report->kv_replicas, world_size > 2 ? world_size / 2 : 1u);
        EXPECT_TRUE(report->unclaimed.empty());
        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto shard = rank_model(model, rank, world_size);
            for (const auto& op : shard->get_ordered_ops()) {
                if (!ov::is_type<ov::op::PagedAttentionExtension>(op))
                    continue;
                EXPECT_EQ(op->get_input_partial_shape(0)[1].get_length(), static_cast<int64_t>(32 / world_size * 64));
                EXPECT_EQ(op->get_input_partial_shape(1)[1].get_length(), 64);
                EXPECT_EQ(op->get_rt_info().at("num_k_heads").as<int64_t>(), 1);
            }
        }
    }
}

}  // namespace ov::mp::tp::tests

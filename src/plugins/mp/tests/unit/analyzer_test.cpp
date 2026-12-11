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
#include "openvino/core/bound_evaluation_util.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/tp_all_reduce.hpp"
#include "openvino/op/tp_gather.hpp"
#include "openvino/op/util/symbolic_info.hpp"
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
// Optional env vars:
//   OV_MP_TEST_MODELS_PAGED=1         -- convert via SDPAToPagedAttention + Gather before lm_head (GenAI pipeline)
//   OV_MP_TEST_MODELS_WORLD_SIZES=... -- comma-separated world sizes (default: 2,4)
TEST(TPAnalyzerModels, BuildEveryRankModel) {
    const char* list = std::getenv("OV_MP_TEST_MODELS");
    if (list == nullptr || *list == 0)
        GTEST_SKIP() << "set OV_MP_TEST_MODELS to IR paths separated by ':'";
    const char* paged_env = std::getenv("OV_MP_TEST_MODELS_PAGED");
    const bool convert_paged = paged_env != nullptr && std::string(paged_env) == "1";

    std::vector<uint32_t> world_sizes{2u, 4u};
    if (const char* ws_env = std::getenv("OV_MP_TEST_MODELS_WORLD_SIZES"); ws_env != nullptr && *ws_env != 0) {
        world_sizes.clear();
        std::stringstream ss(ws_env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty())
                world_sizes.push_back(static_cast<uint32_t>(std::stoul(item)));
        }
    }

    ov::Core core;
    std::stringstream paths(list);
    std::string path;
    while (std::getline(paths, path, ':')) {
        auto model = core.read_model(path);
        if (convert_paged) {
            ov::pass::SDPAToPagedAttention(false, false, true, false, false, false).run_on_model(model);
            model->validate_nodes_and_infer_types();
            // Match GenAI's apply_gather_before_matmul_transformation on 3D lm_head MatMul.
            auto last = model->output(0).get_node()->input_value(0).get_node_shared_ptr();
            if (auto lm = ov::as_type_ptr<ov::op::v0::MatMul>(last)) {
                const auto rank = lm->input(0).get_partial_shape().rank();
                if (rank.is_static() && rank.get_length() == 3) {
                    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
                    indices->set_friendly_name("sampled_tokens_indices");
                    indices->output(0).get_tensor().set_names({"sampled_tokens_indices"});
                    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
                    auto gather = std::make_shared<ov::op::v8::Gather>(lm->input_value(0), indices, axis);
                    lm->input(0).replace_source_output(gather);
                    model->add_parameters({indices});
                    model->validate_nodes_and_infer_types();
                }
            }
        }
        const auto tables = gather_tables(model);
        for (const uint32_t world_size : world_sizes) {
            SCOPED_TRACE(path + (convert_paged ? " [paged]" : " [raw]") + " on " + std::to_string(world_size) +
                         " ranks");
            auto analyzed = model->clone();
            const auto report = analyze(analyzed, world_size);
            EXPECT_GT(report->attention_blocks, 0u);
            EXPECT_GE(report->mlp_blocks, report->attention_blocks);
            EXPECT_TRUE(report->unclaimed.empty()) << report->unclaimed.front();
            for (uint32_t rank = 0; rank < world_size; ++rank) {
                const auto model_of_rank = rank_model(analyzed, rank, world_size);
                EXPECT_EQ(count_ops_of_type(model_of_rank, ov::op::internal::TPAllReduce::get_type_info_static()),
                          report->attention_blocks + report->mlp_blocks);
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

TEST(TPAnalyzerTest, RecognizesTiled3GemmMoEWithoutSharedExpert) {
    for (const bool keep_dims_squeeze : {false, true}) {
        for (const auto& [precision, gs] : std::vector<std::pair<ov::element::Type, int>>{
                 {ov::element::u4, 128},
                 {ov::element::f16, -1},
                 {ov::element::f32, -1},
             }) {
            MoEConfig config;
            config.hidden = 256;
            config.num_experts = 8;
            config.top_k = 2;
            config.moe_intermediate = 1024;
            config.group_size = gs;
            config.weights_precision = precision;
            config.shared_expert = false;
            config.keep_dims_squeeze = keep_dims_squeeze;

            for (const uint32_t world_size : {2u, 4u, 8u}) {
                SCOPED_TRACE("squeeze=" + std::to_string(keep_dims_squeeze) + " prc=" + precision.to_string() +
                             " world=" + std::to_string(world_size));
                auto model = make_tiled_3gemm_moe_block(config);
                const auto report = analyze(model, world_size);

                EXPECT_EQ(report->attention_blocks, 1u);
                EXPECT_EQ(report->mlp_blocks, 1u);
                EXPECT_EQ(report->intermediate_size, 1024);
                EXPECT_TRUE(report->unclaimed.empty());

                const auto claimed = roles(model);
                ASSERT_TRUE(claimed.count("moe_gate"));
                ASSERT_TRUE(claimed.count("moe_up"));
                ASSERT_TRUE(claimed.count("moe_down"));
                ASSERT_TRUE(claimed.count("moe_router"));
                const std::string anchor = keep_dims_squeeze ? "moe_reduce_squeeze" : "moe_reduce_sum";
                ASSERT_TRUE(claimed.count(anchor));

                EXPECT_EQ(claimed.at("moe_gate").strategy, ShardStrategy::COLUMN_PARALLEL);
                EXPECT_EQ(claimed.at("moe_gate").collective, Collective::NONE);
                EXPECT_EQ(claimed.at("moe_up").strategy, ShardStrategy::COLUMN_PARALLEL);
                EXPECT_EQ(claimed.at("moe_up").collective, Collective::NONE);
                EXPECT_EQ(claimed.at("moe_down").strategy, ShardStrategy::ROW_PARALLEL);
                EXPECT_EQ(claimed.at("moe_down").collective, Collective::NONE);
                EXPECT_EQ(claimed.at("moe_router").strategy, ShardStrategy::REPLICATED);
                EXPECT_EQ(claimed.at("moe_router").collective, Collective::NONE);
                EXPECT_EQ(claimed.at(anchor).strategy, ShardStrategy::ROW_PARALLEL);
                EXPECT_EQ(claimed.at(anchor).collective, Collective::ALL_REDUCE);

                for (uint32_t rank = 0; rank < world_size; ++rank) {
                    const auto shard = rank_model(model, rank, world_size);
                    // 1 AllReduce for attention + 1 AllReduce for routed MoE.
                    EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 2u);
                }
            }
        }
    }
}

TEST(TPAnalyzerTest, RecognizesTiled3GemmMoEWithGatedAndUngatedSharedExpert) {
    struct Variant {
        bool gated;
        bool commute_add;
        bool keep_dims_squeeze;
        ov::element::Type precision;
        int group_size;
    };
    const std::vector<Variant> variants{
        {true, false, false, ov::element::u4, 128},
        {true, true, false, ov::element::u4, 128},
        {false, false, false, ov::element::u4, 128},
        {true, false, true, ov::element::f16, -1},
        {false, true, false, ov::element::f32, -1},
    };

    for (const auto& v : variants) {
        MoEConfig config;
        config.hidden = 256;
        config.num_experts = 8;
        config.top_k = 2;
        config.moe_intermediate = 1024;
        config.group_size = v.group_size;
        config.weights_precision = v.precision;
        config.shared_expert = true;
        config.shared_expert_gated = v.gated;
        config.commute_add = v.commute_add;
        config.keep_dims_squeeze = v.keep_dims_squeeze;

        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE("gated=" + std::to_string(v.gated) + " commute=" + std::to_string(v.commute_add) +
                         " squeeze=" + std::to_string(v.keep_dims_squeeze) + " prc=" + v.precision.to_string() +
                         " world=" + std::to_string(world_size));
            auto model = make_tiled_3gemm_moe_block(config);
            const auto report = analyze(model, world_size);

            // TPGatedMLPBlock must NOT double-claim shared_expert: mlp_blocks == 1.
            EXPECT_EQ(report->attention_blocks, 1u);
            EXPECT_EQ(report->mlp_blocks, 1u);
            EXPECT_EQ(report->intermediate_size, 1024);
            EXPECT_TRUE(report->unclaimed.empty());

            const auto claimed = roles(model);
            for (const char* name : {"moe_gate", "moe_up", "shared_gate", "shared_up"}) {
                ASSERT_TRUE(claimed.count(name)) << name;
                EXPECT_EQ(claimed.at(name).strategy, ShardStrategy::COLUMN_PARALLEL) << name;
                EXPECT_EQ(claimed.at(name).collective, Collective::NONE) << name;
                EXPECT_EQ(claimed.at(name).block, "TPTiled3GemmMoEBlock") << name;
            }
            for (const char* name : {"moe_down", "shared_down"}) {
                ASSERT_TRUE(claimed.count(name)) << name;
                EXPECT_EQ(claimed.at(name).strategy, ShardStrategy::ROW_PARALLEL) << name;
                EXPECT_EQ(claimed.at(name).collective, Collective::NONE) << name;
                EXPECT_EQ(claimed.at(name).block, "TPTiled3GemmMoEBlock") << name;
            }
            ASSERT_TRUE(claimed.count("moe_router"));
            EXPECT_EQ(claimed.at("moe_router").strategy, ShardStrategy::REPLICATED);
            EXPECT_EQ(claimed.at("moe_router").collective, Collective::NONE);

            if (v.gated) {
                ASSERT_TRUE(claimed.count("shared_expert_gate"));
                EXPECT_EQ(claimed.at("shared_expert_gate").strategy, ShardStrategy::REPLICATED);
                EXPECT_EQ(claimed.at("shared_expert_gate").collective, Collective::NONE);
            }

            // Combined MoE AllReduce lives on moe_combine_add, NOT on ReduceSum or down projections.
            ASSERT_TRUE(claimed.count("moe_combine_add"));
            EXPECT_EQ(claimed.at("moe_combine_add").strategy, ShardStrategy::ROW_PARALLEL);
            EXPECT_EQ(claimed.at("moe_combine_add").collective, Collective::ALL_REDUCE);
            EXPECT_EQ(claimed.count("moe_reduce_sum"), 0u);
            EXPECT_EQ(claimed.count("moe_reduce_squeeze"), 0u);

            // Exactly 1 Combined MoE AllReduce per MoE+shared_expert layer (+ 1 for attention = 2 total, NOT 3).
            for (uint32_t rank = 0; rank < world_size; ++rank) {
                const auto shard = rank_model(model, rank, world_size);
                EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 2u);
            }
        }
    }
}

TEST(TPAnalyzerTest, RefusesTiled3GemmMoEWhenWorldSizeDoesNotDivideGroups) {
    // inter_size = 1024, group_size = 128 => 8 quantization groups; world_size = 3 must be refused.
    MoEConfig config;
    config.hidden = 256;
    config.num_experts = 8;
    config.top_k = 2;
    config.moe_intermediate = 1024;
    config.group_size = 128;
    config.weights_precision = ov::element::u4;
    config.shared_expert = true;

    auto model = make_tiled_3gemm_moe_block(config);
    OV_EXPECT_THROW(analyze(model, 3), ov::Exception, HasSubstr("does not divide"));

    // Joint granularity refusal: routed group_size=64 (16 groups), shared group_size=128 (8 groups) => joint unit=128 => N=16 refused.
    MoEConfig joint = config;
    joint.group_size = 64;
    joint.shared_group_size = 128;
    auto joint_model = make_tiled_3gemm_moe_block(joint);
    OV_EXPECT_THROW(analyze(joint_model, 16), ov::Exception, HasSubstr("does not divide"));
}

TEST(TPAnalyzerTest, TagsReplicatedLinearAttentionProjectionsAndKeepsUnclaimedAccurate) {
    MoEConfig config;
    config.hidden = 128;
    config.num_heads = 8;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.num_experts = 4;
    config.top_k = 2;
    config.moe_intermediate = 256;
    config.group_size = 32;
    config.shared_expert = true;

    // Hybrid model with PagedCausalConv1D + PagedGatedDeltaNet + PagedSelectiveSSM: unclaimed must be empty.
    for (const uint32_t world_size : {2u, 4u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto model = make_hybrid_linear_attention_model(config, /*include_ssm=*/true, /*include_unclaimed=*/false);
        const auto report = analyze(model, world_size);

        EXPECT_EQ(report->attention_blocks, 1u);
        EXPECT_EQ(report->mlp_blocks, 1u);
        EXPECT_TRUE(report->unclaimed.empty());

        const auto claimed = roles(model);
        for (const char* name : {"la_in_proj_qkv",
                                        "la_in_proj_a",
                                        "la_in_proj_b",
                                        "la_in_proj_z",
                                        "la_out_proj",
                                        "ssm_in_proj",
                                        "ssm_dt_proj",
                                        "ssm_b_proj",
                                        "ssm_c_proj",
                                        "ssm_out_proj"}) {
            ASSERT_TRUE(claimed.count(name)) << name;
            EXPECT_EQ(claimed.at(name).strategy, ShardStrategy::REPLICATED) << name;
            EXPECT_EQ(claimed.at(name).collective, Collective::NONE) << name;
            EXPECT_EQ(claimed.at(name).block, "TPReplicatedLinearAttentionBlock") << name;
        }

        // Rank slicing succeeds and keeps linear-attention projections whole with zero extra collectives.
        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto shard = rank_model(model, rank, world_size);
            EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 2u);
        }
    }

    // Adding an unrelated linear layer must still surface ONLY that layer in report->unclaimed.
    auto with_extra = make_hybrid_linear_attention_model(config, /*include_ssm=*/true, /*include_unclaimed=*/true);
    const auto extra_report = analyze(with_extra, 2);
    ASSERT_EQ(extra_report->unclaimed.size(), 1u);
    EXPECT_EQ(extra_report->unclaimed.front(), "unrecognized_proj");
}

TEST(TPAnalyzerTest, TagsStatefulLinearAttentionGroupConvAndGatedDeltaNetProjections) {
    MoEConfig config;
    config.hidden = 128;
    config.num_heads = 8;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.num_experts = 4;
    config.top_k = 2;
    config.moe_intermediate = 256;
    config.group_size = 32;
    config.shared_expert = true;

    auto base = make_tiled_3gemm_moe_block(config);
    ov::ParameterVector params = base->get_parameters();
    ov::Output<ov::Node> x = base->get_results()[0]->input_value(0);

    auto make_lin = [&](const ov::Output<ov::Node>& in, size_t in_f, size_t out_f, size_t seed, const std::string& name) {
        auto w = make_moe_weight({out_f, in_f}, -1, ov::element::f32, ov::element::f32, true, seed);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    const size_t la_heads = 4;
    const size_t la_k_dim = 8;
    const size_t la_v_dim = 16;
    const size_t qkv_dim = la_heads * (2 * la_k_dim + la_v_dim);
    const size_t z_dim = la_heads * la_v_dim;

    auto in_qkv = make_lin(x, config.hidden, qkv_dim, 501, "stateful_in_proj_qkv");
    auto in_a = make_lin(x, config.hidden, la_heads, 502, "stateful_in_proj_a");
    auto in_b = make_lin(x, config.hidden, la_heads, 503, "stateful_in_proj_b");
    auto in_z = make_lin(x, config.hidden, z_dim, 504, "stateful_in_proj_z");

    // Stateful causal Conv1D: ReadValue(conv_state) -> Concat -> GroupConvolution -> Swish
    auto conv_var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1, static_cast<int64_t>(qkv_dim), 3},
                                   ov::element::f32,
                                   "stateful_conv_state"});
    auto conv_init = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, qkv_dim, 3}, {0.0f});
    auto conv_rv = std::make_shared<ov::op::v6::ReadValue>(conv_init, conv_var);
    auto qkv_t = std::make_shared<ov::op::v1::Transpose>(
        in_qkv, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1}));
    auto conv_in = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{conv_rv, qkv_t}, 2);
    auto conv_w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{qkv_dim, 1, 1, 4}, {0.05f});
    auto gconv = std::make_shared<ov::op::v1::GroupConvolution>(
        conv_in, conv_w, ov::Strides{1}, ov::CoordinateDiff{0}, ov::CoordinateDiff{0}, ov::Strides{1});
    auto conv_act = std::make_shared<ov::op::v1::Transpose>(
        std::make_shared<ov::op::v4::Swish>(gconv),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1}));

    auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
        conv_act,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
        ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{static_cast<int64_t>(la_heads * la_k_dim),
                                 static_cast<int64_t>(la_heads * la_k_dim),
                                 static_cast<int64_t>(la_heads * la_v_dim)}));
    auto to_4d = [&](const ov::Output<ov::Node>& t, size_t d) {
        return std::make_shared<ov::op::v1::Reshape>(
            t,
            ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{4},
                std::vector<int64_t>{1, -1, static_cast<int64_t>(la_heads), static_cast<int64_t>(d)}),
            false);
    };
    auto gdn_var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1, static_cast<int64_t>(la_heads), static_cast<int64_t>(la_k_dim), static_cast<int64_t>(la_v_dim)},
                                   ov::element::f32,
                                   "stateful_gdn_state"});
    auto gdn_init = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, la_heads, la_k_dim, la_v_dim}, {0.0f});
    auto gdn_rv = std::make_shared<ov::op::v6::ReadValue>(gdn_init, gdn_var);
    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(
        ov::OutputVector{to_4d(qkv_split->output(0), la_k_dim),
                         to_4d(qkv_split->output(1), la_k_dim),
                         to_4d(qkv_split->output(2), la_v_dim),
                         gdn_rv,
                         std::make_shared<ov::op::v4::SoftPlus>(in_a),
                         std::make_shared<ov::op::v0::Sigmoid>(in_b)});
    auto gdn_assign = std::make_shared<ov::op::v6::Assign>(gdn->output(1), gdn_var);
    auto gdn_flat = std::make_shared<ov::op::v1::Reshape>(
        gdn->output(0),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, static_cast<int64_t>(z_dim)}),
        false);
    auto gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_z));
    auto out_proj = make_lin(gated, z_dim, config.hidden, 505, "stateful_out_proj");
    auto res = std::make_shared<ov::op::v1::Add>(x, out_proj);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{res}, ov::SinkVector{gdn_assign}, params, "TPTestStatefulLA");
    const auto report = analyze(model, 2);

    EXPECT_TRUE(report->unclaimed.empty());
    const auto claimed = roles(model);
    for (const char* name : {"stateful_in_proj_qkv",
                             "stateful_in_proj_a",
                             "stateful_in_proj_b",
                             "stateful_in_proj_z",
                             "stateful_out_proj"}) {
        ASSERT_TRUE(claimed.count(name)) << name;
        EXPECT_EQ(claimed.at(name).strategy, ShardStrategy::REPLICATED) << name;
        EXPECT_EQ(claimed.at(name).collective, Collective::NONE) << name;
        EXPECT_EQ(claimed.at(name).block, "TPReplicatedLinearAttentionBlock") << name;
    }
}

// Checked-in 4-layer Qwen3.5 hybrid MoE model (3 replicated linear-attention layers +
// 1 Gated Output Attention layer Q=32, KV=2 + 4 tiled 3-GEMM MoE + gated shared expert layers + lm_head).
TEST(TPAnalyzerTest, RecognizesQwen35Hybrid4LayerModel) {
    struct Mode {
        bool paged;
        bool gather_before_lm_head;
        const char* label;
    };
    const std::vector<Mode> modes{
        {false, false, "stateful"},
        {true, false, "paged"},
        {true, true, "paged_with_gather"},
    };

    for (const auto& mode : modes) {
        Qwen35HybridConfig cfg;
        cfg.paged = mode.paged;
        cfg.gather_before_lm_head = mode.gather_before_lm_head;
        auto base = make_qwen35_hybrid_block(cfg);

        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE(std::string(mode.label) + " world=" + std::to_string(world_size));
            auto model = base->clone();
            const auto report = analyze(model, world_size);
            EXPECT_EQ(report->attention_blocks, 1u);
            EXPECT_EQ(report->mlp_blocks, 4u);
            EXPECT_TRUE(report->lm_head);
            EXPECT_EQ(report->num_heads, static_cast<int64_t>(cfg.num_heads));
            EXPECT_EQ(report->num_kv_heads, static_cast<int64_t>(cfg.num_kv_heads));
            EXPECT_EQ(report->head_dim, static_cast<int64_t>(cfg.head_dim));
            EXPECT_EQ(report->kv_replicas, world_size > cfg.num_kv_heads ? world_size / cfg.num_kv_heads : 1u);
            EXPECT_TRUE(report->unclaimed.empty()) << (report->unclaimed.empty() ? "" : report->unclaimed.front());
        }
    }
}

// Reproduces the real Qwen3.5-122B paged-attention shape-loss pattern where an upstream MoE layer
// reshapes [tokens, 1, H] -> [-1, H] -> Tile({E, 1}) -> Reshape({E, -1, H}) -> Reshape([B, -1, H])
// and computes router broadcast via Multiply(B, 1), before feeding a downstream PagedAttention layer.
TEST(TPAnalyzerTest, PropagatesSymbolicShapesThroughTiledMoEBeforePagedAttention) {
    const int64_t H = 256;
    const int64_t E = 8;
    const int64_t inter = 256;
    const int64_t top_k = 2;

    auto input_2d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, H});
    input_2d->set_friendly_name("inputs_embeds");
    auto x = std::make_shared<ov::op::v0::Unsqueeze>(
        input_2d,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1}));  // [?, 1, H]

    auto shape_of_x = std::make_shared<ov::op::v3::ShapeOf>(x, ov::element::i64);
    auto b_dim = std::make_shared<ov::op::v8::Gather>(
        shape_of_x,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    auto s_dim = std::make_shared<ov::op::v8::Gather>(
        shape_of_x,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));

    auto flat = std::make_shared<ov::op::v1::Reshape>(
        x,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, H}),
        false);
    auto num_tokens = std::make_shared<ov::op::v1::Multiply>(b_dim, s_dim);  // B * 1

    // Router + scatter using Multiply(B, 1) -> Broadcast -> ScatterElementsUpdate -> Reshape([E, B, -1])
    auto router_w = make_moe_weight({static_cast<size_t>(E), static_cast<size_t>(H)}, -1, ov::element::f32, ov::element::f32, true, 11);
    auto router_mm = std::make_shared<ov::op::v0::MatMul>(flat, router_w, false, true);
    auto probs = std::make_shared<ov::op::v8::Softmax>(router_mm, -1);
    auto topk = std::make_shared<ov::op::v11::TopK>(
        probs,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{top_k}),
        -1,
        ov::op::v11::TopK::Mode::MAX,
        ov::op::v11::TopK::SortType::SORT_VALUES);
    auto zeros_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{num_tokens, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{E})},
        0);
    auto zeros = std::make_shared<ov::op::v3::Broadcast>(
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{0.0f}),
        zeros_shape);
    auto scattered = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zeros,
        topk->output(1),
        topk->output(0),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1}));
    auto r_t = std::make_shared<ov::op::v1::Transpose>(
        scattered,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 0}));
    auto r_3d_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{E}),
                         b_dim,
                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})},
        0);
    auto r_w = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v1::Reshape>(r_t, r_3d_shape, false),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}));

    // Routed experts: Tile({E, 1}) -> Reshape({E, -1, H}) -> 3D MatMuls -> Reshape([E, B, -1, H])
    auto tile = std::make_shared<ov::op::v0::Tile>(
        flat,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{E, 1}));
    auto tiled = std::make_shared<ov::op::v1::Reshape>(
        tile,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{E, -1, H}),
        false);
    auto gw = make_moe_weight({static_cast<size_t>(E), static_cast<size_t>(inter), static_cast<size_t>(H)}, 32, ov::element::u4, ov::element::f32, true, 21);
    auto uw = make_moe_weight({static_cast<size_t>(E), static_cast<size_t>(inter), static_cast<size_t>(H)}, 32, ov::element::u4, ov::element::f32, true, 22);
    auto dw = make_moe_weight({static_cast<size_t>(E), static_cast<size_t>(H), static_cast<size_t>(inter)}, 32, ov::element::u4, ov::element::f32, true, 23);
    auto down = std::make_shared<ov::op::v0::MatMul>(
        std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v4::Swish>(std::make_shared<ov::op::v0::MatMul>(tiled, gw, false, true)),
            std::make_shared<ov::op::v0::MatMul>(tiled, uw, false, true)),
        dw,
        false,
        true);
    auto end_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{E}),
                         b_dim,
                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{H})},
        0);
    auto routed = std::make_shared<ov::op::v1::ReduceSum>(
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Reshape>(down, end_shape, false), r_w),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
        false);
    auto after_moe = std::make_shared<ov::op::v1::Add>(x, routed);

    // Confirm raw shape inference loses static dim[1]=1 (matching real Qwen3.5-122B after SDPAToPagedAttention).
    ASSERT_TRUE(after_moe->get_output_partial_shape(0)[1].is_dynamic());

    // Feed after_moe into a downstream Gated Output PagedAttention block.
    BlockConfig pa_cfg;
    pa_cfg.hidden = static_cast<size_t>(H);
    pa_cfg.num_heads = 16;
    pa_cfg.num_kv_heads = 2;
    pa_cfg.head_dim = 16;
    pa_cfg.intermediate = 256;
    pa_cfg.group_size = 32;
    pa_cfg.attn_output_gate = true;
    pa_cfg.gate_split = GateSplit::VARIADIC_DYNAMIC;
    auto pa_model = make_paged_attention_block(pa_cfg);
    auto pa_params = pa_model->get_parameters();
    for (const auto& t : pa_params[0]->output(0).get_target_inputs())
        t.replace_source_output(after_moe);
    pa_params[0] = input_2d;
    auto model = std::make_shared<ov::Model>(pa_model->get_results(), pa_params, "TPTestSymbolicMoEBeforePA");

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world=" + std::to_string(world_size));
        auto m = model->clone();
        const auto report = analyze(m, world_size);
        EXPECT_EQ(report->attention_blocks, 1u);
        EXPECT_EQ(report->mlp_blocks, 2u);
        EXPECT_TRUE(report->unclaimed.empty());
    }
}

// Reproduces the real Qwen3.5-122B stateful Loop pattern where Loop packs (output, next_state)
// through a shared Concat before slicing one branch to Assign and the other to out_proj.
TEST(TPAnalyzerTest, TagsStatefulLoopPackedConcatLinearAttention) {
    MoEConfig config;
    config.hidden = 128;
    config.num_heads = 8;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.num_experts = 4;
    config.top_k = 2;
    config.moe_intermediate = 128;
    config.group_size = 16;
    config.weights_precision = ov::element::u4;
    config.shared_expert = true;

    auto base = make_tiled_3gemm_moe_block(config);
    ov::ParameterVector params = base->get_parameters();
    ov::Output<ov::Node> x = base->get_results()[0]->input_value(0);

    auto make_lin = [&](const ov::Output<ov::Node>& in, size_t in_f, size_t out_f, size_t seed, const std::string& name) {
        auto w = make_moe_weight({out_f, in_f}, -1, ov::element::f32, ov::element::f32, true, seed);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    const size_t dim = 64;
    auto in_q = make_lin(x, config.hidden, dim, 601, "loop_in_proj_qkv");
    auto in_z = make_lin(x, config.hidden, dim, 602, "loop_in_proj_z");

    auto state_var = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1, 1, static_cast<int64_t>(dim)}, ov::element::f32, "loop_state"});
    auto state_init = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, dim}, {0.0f});
    auto state_rv = std::make_shared<ov::op::v6::ReadValue>(state_init, state_var);

    // Minimal 1-step Loop taking (in_q, state_rv) and returning (out, next_state).
    auto b_in = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, static_cast<int64_t>(dim)});
    auto b_st = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, static_cast<int64_t>(dim)});
    auto b_cond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
    auto b_sum = std::make_shared<ov::op::v1::Add>(b_in, b_st);
    auto r_cond = std::make_shared<ov::op::v0::Result>(b_cond);
    auto r_out = std::make_shared<ov::op::v0::Result>(b_sum);
    auto r_st = std::make_shared<ov::op::v0::Result>(b_sum);
    auto body = std::make_shared<ov::Model>(ov::ResultVector{r_cond, r_out, r_st}, ov::ParameterVector{b_in, b_st});

    auto trip = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto exec_cond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    auto loop = std::make_shared<ov::op::v5::Loop>(trip, exec_cond);
    loop->set_function(body);
    loop->set_special_body_ports({-1, 0});
    loop->set_sliced_input(b_in, in_q, 0, 1, 1, -1, 1);
    loop->set_merged_input(b_st, state_rv, r_st);
    auto loop_out = loop->get_concatenated_slices(r_out, 0, 1, 1, -1, 1);
    auto loop_next_state = loop->get_iter_value(r_st, -1);

    // Pack both outputs via shared Concat, then Slice one branch to Assign and one to out_proj.
    auto flat_out = std::make_shared<ov::op::v1::Reshape>(
        loop_out, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}), false);
    auto flat_st = std::make_shared<ov::op::v1::Reshape>(
        loop_next_state, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}), false);
    auto packed = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{flat_out, flat_st}, 0);

    auto slice_st = std::make_shared<ov::op::v8::Slice>(
        packed,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-static_cast<int64_t>(dim)}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{std::numeric_limits<int64_t>::max()}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}));
    auto st_reshaped = std::make_shared<ov::op::v1::Reshape>(
        slice_st, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 1, static_cast<int64_t>(dim)}), false);
    auto assign = std::make_shared<ov::op::v6::Assign>(st_reshaped, state_var);

    auto slice_out = std::make_shared<ov::op::v8::Slice>(
        packed,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-static_cast<int64_t>(dim)}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}));
    auto out_3d = std::make_shared<ov::op::v1::Reshape>(
        slice_out, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, static_cast<int64_t>(dim)}), false);
    auto gated = std::make_shared<ov::op::v1::Multiply>(out_3d, std::make_shared<ov::op::v4::Swish>(in_z));
    auto out_proj = make_lin(gated, dim, config.hidden, 603, "loop_out_proj");
    auto res = std::make_shared<ov::op::v1::Add>(x, out_proj);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{res}, ov::SinkVector{assign}, params, "TPTestStatefulLoopPacked");
    const auto report = analyze(model, 2);
    EXPECT_TRUE(report->unclaimed.empty());
    const auto claimed = roles(model);
    for (const char* name : {"loop_in_proj_qkv", "loop_in_proj_z", "loop_out_proj"}) {
        ASSERT_TRUE(claimed.count(name)) << name;
        EXPECT_EQ(claimed.at(name).strategy, ShardStrategy::REPLICATED) << name;
        EXPECT_EQ(claimed.at(name).block, "TPReplicatedLinearAttentionBlock") << name;
    }
}

TEST(TPLayerAnalyzerTest, SymbolicPropagationDoesNotPropagateSymbolWhenTileReshapeChangesTrailingDim) {
    // Build a valid minimal TP model and attach a side branch:
    //   input_2d[S, 64] -> Tile({4, 1}) -> Reshape({4, -1, 32})
    // Because 32 != 64, Reshape dim[1] is 2*S, not S; TPLayerAnalyzer must NOT assign S's symbol to dim[1].
    MoEConfig config;
    config.hidden = 64;
    config.num_heads = 4;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.num_experts = 4;
    config.top_k = 2;
    config.moe_intermediate = 128;
    config.group_size = 16;
    config.weights_precision = ov::element::u4;
    config.shared_expert = true;

    auto base = make_tiled_3gemm_moe_block(config);
    auto params = base->get_parameters();
    auto results = base->get_results();

    auto side_in = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 64});
    auto tiled = std::make_shared<ov::op::v0::Tile>(
        side_in, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{4, 1}));
    auto changed_h = std::make_shared<ov::op::v1::Reshape>(
        tiled, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{4, -1, 32}), false);
    params.push_back(side_in);
    results.push_back(std::make_shared<ov::op::v0::Result>(changed_h));

    auto model = std::make_shared<ov::Model>(results, params, "TPTestTileReshapeTrailingMismatch");
    (void)analyze(model, 2);

    const auto& in_dim = side_in->get_output_partial_shape(0)[0];
    const auto& out_dim = changed_h->get_output_partial_shape(0)[1];
    ASSERT_TRUE(in_dim.has_symbol());
    ASSERT_TRUE(out_dim.is_dynamic());
    EXPECT_FALSE(ov::symbol::are_equal(in_dim.get_symbol(), out_dim.get_symbol()));
}

TEST(TPLayerAnalyzerTest, ClearsSkipInvalidationAndRecomputesShapeOfSplitDimInRankModels) {
    BlockConfig config;
    const auto q_features = static_cast<int64_t>(config.num_heads * config.head_dim);
    auto model = make_transformer_block(config);

    // Replace the constant shape [0, 0, q_features] of the Reshape before o_proj with
    // Concat([0, 0], Gather(ShapeOf(q_proj), [2])) so the split dimension comes from ShapeOf.
    std::shared_ptr<ov::Node> q_proj;
    std::shared_ptr<ov::Node> o_reshape;
    for (const auto& op : model->get_ordered_ops()) {
        if (!q_proj && ov::is_type<ov::op::v0::MatMul>(op)) {
            const auto& ps = op->get_output_partial_shape(0);
            if (ps.rank().is_static() && ps.size() == 3 && ps[2].is_static() && ps[2].get_length() == q_features) {
                q_proj = op;
            }
        }
        if (ov::is_type<ov::op::v1::Reshape>(op)) {
            if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(1))) {
                const auto vals = c->cast_vector<int64_t>();
                if (vals == std::vector<int64_t>{0, 0, q_features}) {
                    o_reshape = op;
                }
            }
        }
    }
    ASSERT_NE(q_proj, nullptr);
    ASSERT_NE(o_reshape, nullptr);

    auto q_shape = std::make_shared<ov::op::v3::ShapeOf>(q_proj, ov::element::i64);
    auto idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
    auto split_dim = std::make_shared<ov::op::v8::Gather>(q_shape, idx, axis);
    auto prefix = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, 0});
    auto dynamic_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, split_dim}, 0);
    dynamic_shape->set_friendly_name("o_reshape_shapeof_concat");
    o_reshape->set_friendly_name("o_reshape_from_shapeof");
    o_reshape->input(1).replace_source_output(dynamic_shape->output(0));
    model->validate_nodes_and_infer_types();

    (void)analyze(model, 2);

    // TPLayerAnalyzer must not leave SkipInvalidation markers behind for cloned rank models.
    for (const auto& op : model->get_ordered_ops()) {
        for (const auto& output : op->outputs()) {
            EXPECT_FALSE(ov::skip_invalidation(output.get_tensor()))
                << "stale SkipInvalidation on " << op->get_friendly_name();
        }
    }

    const int64_t expected_local_dim = q_features / 2;
    for (uint32_t rank = 0; rank < 2; ++rank) {
        auto shard = rank_model(model, rank, 2);
        std::shared_ptr<ov::Node> shard_concat;
        std::shared_ptr<ov::Node> shard_reshape;
        for (const auto& op : shard->get_ordered_ops()) {
            if (op->get_friendly_name() == "o_reshape_shapeof_concat")
                shard_concat = op;
            if (op->get_friendly_name() == "o_reshape_from_shapeof")
                shard_reshape = op;
        }
        ASSERT_NE(shard_concat, nullptr);
        ASSERT_NE(shard_reshape, nullptr);

        const auto [lo, hi] = ov::util::evaluate_both_bounds(shard_concat->output(0));
        ASSERT_TRUE(lo && hi);
        EXPECT_EQ(ov::op::v0::Constant(lo).cast_vector<int64_t>(),
                  (std::vector<int64_t>{0, 0, expected_local_dim}))
            << "rank " << rank;
        EXPECT_EQ(ov::op::v0::Constant(hi).cast_vector<int64_t>(),
                  (std::vector<int64_t>{0, 0, expected_local_dim}))
            << "rank " << rank;

        const auto& out_ps = shard_reshape->get_output_partial_shape(0);
        ASSERT_EQ(out_ps.size(), 3u);
        EXPECT_EQ(out_ps[2], ov::Dimension(expected_local_dim)) << "rank " << rank;
    }
}

TEST(TPAnalyzerTest, RejectsAttentionLayersWithDifferingKvReplicationFactors) {
    BlockConfig layer0_cfg;
    layer0_cfg.hidden = 128;
    layer0_cfg.num_heads = 8;
    layer0_cfg.num_kv_heads = 4;
    layer0_cfg.head_dim = 16;
    layer0_cfg.intermediate = 256;
    layer0_cfg.group_size = 32;

    BlockConfig layer1_cfg = layer0_cfg;
    layer1_cfg.num_kv_heads = 2;

    auto layer0 = make_transformer_block(layer0_cfg);
    auto layer1 = make_transformer_block(layer1_cfg);
    auto layer1_in = layer1->get_parameters()[0];
    for (const auto& target : layer1_in->output(0).get_target_inputs()) {
        target.replace_source_output(layer0->get_results()[0]->input_value(0));
    }
    auto stacked =
        std::make_shared<ov::Model>(layer1->get_results(), layer0->get_parameters(), "TPTestDifferingKvReplicas");

    // At world_size = 2, both layers have kv_replicas = 1 (4 >= 2 and 2 >= 2), so analysis succeeds.
    const auto report_w2 = analyze(stacked->clone(), 2);
    EXPECT_EQ(report_w2->attention_blocks, 2u);
    EXPECT_EQ(report_w2->kv_replicas, 1u);

    // At world_size = 4, layer 0 has kv_replicas = 1 while layer 1 requires kv_replicas = 2.
    OV_EXPECT_THROW(analyze(stacked->clone(), 4), ov::Exception, HasSubstr("KV replication factor"));
}

}  // namespace ov::mp::tp::tests

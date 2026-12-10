// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/tp_all_reduce.hpp"
#include "openvino/op/tp_gather.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"
#include "mp_transformations/rank_weights.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "transformations/src/block_utils.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/op_conversions/convert_convertlike.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/common_optimizations/moe_op_fusion.hpp"
#include "transformations/low_precision/mark_dequantization_subgraph.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"

namespace ov::mp::tp::tests {
namespace {

/// The number of output features the projection's weight still carries.
int64_t lm_head_rows(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(op);
        if (!matmul || matmul->get_friendly_name() != "lm_head")
            continue;
        const auto& weight = matmul->input_value(1).get_partial_shape();
        return weight[matmul->get_transpose_b() ? weight.size() - 2 : weight.size() - 1].get_length();
    }
    return -1;
}

/// KV heads every rank owns.
int64_t local_kv_heads(const BlockConfig& config, uint32_t world_size) {
    return static_cast<int64_t>(config.num_kv_heads / world_size);
}

std::shared_ptr<ov::Node> paged_attention(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::Node> found;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
            EXPECT_EQ(found, nullptr) << "more than one PagedAttention";
            found = op;
        }
    }
    return found;
}

const auto& all_reduce = ov::op::internal::TPAllReduce::get_type_info_static();
const auto& gather = ov::op::internal::TPGather::get_type_info_static();

/// The collectives' names and ids, in graph order.
std::vector<std::pair<std::string, uint64_t>> collective_ids(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::pair<std::string, uint64_t>> ids;
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto collective = ov::as_type_ptr<ov::op::util::MPCollectiveBase>(op))
            ids.emplace_back(collective->get_friendly_name(), collective->get_collective_id());
    }
    return ids;
}

}  // namespace

class TPRankPassesTest : public ::testing::TestWithParam<uint32_t> {};

TEST_P(TPRankPassesTest, GivesEveryRankOneBandOfTheVocabulary) {
    const uint32_t world_size = GetParam();
    const size_t vocab = 1536;  // divides by two, three and four
    for (const auto& model : rank_models(make_block_with_lm_head(BlockConfig{}, vocab), world_size)) {
        EXPECT_EQ(lm_head_rows(model), static_cast<int64_t>(vocab / world_size));
        EXPECT_EQ(count_ops_of_type(model, gather), 1u);
    }
}

TEST_P(TPRankPassesTest, OnlyRankZeroSeesTheWholeVocabulary) {
    const uint32_t world_size = GetParam();
    const size_t vocab = 1536;
    const auto models = rank_models(make_block_with_lm_head(BlockConfig{}, vocab), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        const auto& shape = models[rank]->get_results()[0]->get_output_partial_shape(0);
        const auto expected = static_cast<int64_t>(rank == 0 ? vocab : vocab / world_size);
        EXPECT_EQ(shape[shape.size() - 1].get_length(), expected) << "rank " << rank;
    }
}

TEST_P(TPRankPassesTest, KeepsTheVocabularyProjectionWholeOnRequest) {
    const uint32_t world_size = GetParam();
    const size_t vocab = 1536;
    for (const auto& model : rank_models(make_block_with_lm_head(BlockConfig{}, vocab), world_size, false)) {
        EXPECT_EQ(lm_head_rows(model), static_cast<int64_t>(vocab));
        EXPECT_EQ(count_ops_of_type(model, gather), 0u);
    }
}

TEST_P(TPRankPassesTest, InsertsNoGatherWithoutAVocabularyProjection) {
    for (const auto& model : rank_models(make_transformer_block(BlockConfig{}), GetParam()))
        EXPECT_EQ(count_ops_of_type(model, gather), 0u);
}

TEST_P(TPRankPassesTest, CountsHowItCutTheWeights) {
    auto analyzed = make_transformer_block(BlockConfig{});
    analyze(analyzed, GetParam());
    auto model = analyzed->clone();
    auto stats = std::make_shared<TPShardingStats>();
    TPWeightShardingPass(0, GetParam(), stats).run_on_model(model);
    // Column-parallel weights are cut along their outermost axis, row-parallel ones are not.
    EXPECT_GT(stats->views, 0u);
    EXPECT_GT(stats->copies, 0u);
    EXPECT_GT(stats->copied_bytes, 0u);
}

TEST_P(TPRankPassesTest, InsertsOneAllReducePerRowParallelProjection) {
    BlockConfig dense;
    dense.gated_mlp = false;
    for (const auto& config : {BlockConfig{}, dense}) {
        for (const auto& model : rank_models(make_transformer_block(config), GetParam()))
            EXPECT_EQ(count_ops_of_type(model, all_reduce), 2u);
    }
    for (const auto& model : rank_models(make_paged_attention_block(BlockConfig{}), GetParam()))
        EXPECT_EQ(count_ops_of_type(model, all_reduce), 2u);
}

// The device plugins check that the ranks reach the same collective by its id.
TEST_P(TPRankPassesTest, GivesEveryRankTheSameUniqueCollectiveIds) {
    const size_t vocab = 1536;
    const auto models = rank_models(make_block_with_lm_head(BlockConfig{}, vocab), GetParam());
    const auto expected = collective_ids(models[0]);
    ASSERT_EQ(expected.size(), 3u);  // o_proj, down_proj, lm_head
    std::set<uint64_t> unique;
    for (const auto& collective : expected)
        unique.insert(collective.second);
    EXPECT_EQ(unique.size(), expected.size());
    for (size_t rank = 1; rank < models.size(); ++rank)
        EXPECT_EQ(collective_ids(models[rank]), expected) << "rank " << rank;

    // The same model built again is numbered the same way.
    const auto rebuilt = rank_models(make_block_with_lm_head(BlockConfig{}, vocab), GetParam());
    std::vector<uint64_t> first, again;
    for (const auto& collective : expected)
        first.push_back(collective.second);
    for (const auto& collective : collective_ids(rebuilt[0]))
        again.push_back(collective.second);
    EXPECT_EQ(again, first);
}

TEST_P(TPRankPassesTest, LocalizesTheKvCacheVariables) {
    const uint32_t world_size = GetParam();
    BlockConfig config;
    config.stateful = true;
    const auto models = rank_models(make_transformer_block(config), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        const auto variables = models[rank]->get_variables();
        ASSERT_EQ(variables.size(), 2u);
        for (const auto& variable : variables) {
            EXPECT_EQ(variable->get_info().data_shape[1].get_length(), local_kv_heads(config, world_size))
                << variable->get_info().variable_id << " rank " << rank;
        }
    }
}

TEST_P(TPRankPassesTest, LocalizesEveryKvCacheInitializer) {
    const uint32_t world_size = GetParam();
    BlockConfig config;
    config.stateful = true;
    const auto models = rank_models(make_transformer_block(config), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        // Every ReadValue carries its own initializer chain.
        size_t checked = 0;
        for (const auto& op : models[rank]->get_ordered_ops()) {
            auto read_value = ov::as_type_ptr<ov::op::v6::ReadValue>(op);
            if (!read_value || read_value->get_input_size() == 0)
                continue;
            EXPECT_EQ(read_value->get_output_partial_shape(0)[1].get_length(), local_kv_heads(config, world_size));
            ++checked;
        }
        EXPECT_EQ(checked, 2u) << "expected one initializer per KV cache";
    }
}

TEST_P(TPRankPassesTest, LocalizesThePagedAttentionHeadCounts) {
    const uint32_t world_size = GetParam();
    BlockConfig config;
    const auto models = rank_models(make_paged_attention_block(config), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        const auto attention = paged_attention(models[rank]);
        ASSERT_NE(attention, nullptr);
        // The GPU plugin reads the KV head count from here; the cache sizing pass reads the value entry.
        const auto& rt_info = attention->get_rt_info();
        for (const char* key : {"num_k_heads", "num_v_heads"}) {
            const auto entry = rt_info.find(key);
            ASSERT_NE(entry, rt_info.end()) << key;
            EXPECT_EQ(entry->second.as<int64_t>(), local_kv_heads(config, world_size)) << key << " rank " << rank;
        }
        // Head size is per head and does not split.
        EXPECT_EQ(rt_info.at("k_head_size").as<int64_t>(), static_cast<int64_t>(config.head_dim));
        EXPECT_EQ(rt_info.at("v_head_size").as<int64_t>(), static_cast<int64_t>(config.head_dim));
    }
}

TEST_P(TPRankPassesTest, LocalizesThePagedAttentionOperands) {
    const uint32_t world_size = GetParam();
    BlockConfig config;
    const auto models = rank_models(make_paged_attention_block(config), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        const auto attention = paged_attention(models[rank]);
        ASSERT_NE(attention, nullptr);
        const int64_t kv = local_kv_heads(config, world_size);
        const int64_t q = kv * static_cast<int64_t>(config.num_heads / config.num_kv_heads);
        const auto head_dim = static_cast<int64_t>(config.head_dim);
        // Nothing in the graph names a head count, so the shapes prove the split landed.
        EXPECT_EQ(attention->get_input_partial_shape(0)[1].get_length(), q * head_dim) << "rank " << rank;
        EXPECT_EQ(attention->get_input_partial_shape(1)[1].get_length(), kv * head_dim) << "rank " << rank;
        EXPECT_EQ(attention->get_input_partial_shape(2)[1].get_length(), kv * head_dim) << "rank " << rank;
        EXPECT_EQ(attention->get_output_partial_shape(0)[1].get_length(), q * head_dim) << "rank " << rank;
    }
}

TEST_P(TPRankPassesTest, LeavesThePagedAttentionCachePortsToTheRuntime) {
    // The plugin that allocates the cache decides its shape and precision.
    for (const auto& model : rank_models(make_paged_attention_block(BlockConfig{}), GetParam())) {
        size_t cache_ports = 0;
        for (const auto& parameter : model->get_parameters()) {
            const auto& name = parameter->get_friendly_name();
            if (name.rfind("key_cache.", 0) != 0 && name.rfind("value_cache.", 0) != 0)
                continue;
            ++cache_ports;
            EXPECT_TRUE(parameter->get_element_type().is_dynamic()) << name;
            EXPECT_TRUE(parameter->get_output_partial_shape(0).is_dynamic()) << name;
        }
        EXPECT_EQ(cache_ports, 2u);
    }
}

TEST_P(TPRankPassesTest, LeavesNoAnnotations) {
    for (const auto& model : rank_models(make_block_with_lm_head(BlockConfig{}, 1536), GetParam())) {
        for (const auto& node : model->get_ordered_ops()) {
            EXPECT_EQ(get_shard(*node), nullptr) << node->get_friendly_name();
            EXPECT_EQ(get_role(*node), nullptr) << node->get_friendly_name();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPRankPassesTest,
                         ::testing::Values(2u, 3u, 4u),
                         [](const ::testing::TestParamInfo<uint32_t>& info) {
                             return "world" + std::to_string(info.param);
                         });

// Packed 4-bit elements keep their values when a rank's range starts or ends inside a byte, along
// the outer axis (rows of five) as well as the inner one (three of six elements per row).
TEST(TPRankPassesNibbleTest, CutsPacked4BitElementsInsideAByte) {
    for (const int64_t axis : {0, 1}) {
        SCOPED_TRACE("axis " + std::to_string(axis));
        const auto shape = axis == 0 ? ov::Shape{2, 5} : ov::Shape{2, 6};
        std::vector<int> values(ov::shape_size(shape));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<int>(i);
        const auto constant = ov::op::v0::Constant::create(ov::element::u4, shape, values);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{constant}, ov::ParameterVector{});
        const std::vector<Segment> segments{{shape[axis], 1}};
        set_shard(constant, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, axis, segments, "test"));
        for (uint32_t rank = 0; rank < 2; ++rank) {
            const auto rank_model = model->clone();
            TPWeightShardingPass(rank, 2).run_on_model(rank_model);
            const auto sliced =
                ov::as_type_ptr<ov::op::v0::Constant>(rank_model->get_results()[0]->get_input_node_shared_ptr(0));
            ASSERT_NE(sliced, nullptr);
            const auto range = rank_ranges(segments, rank, 2).front();
            std::vector<int> expected;
            for (size_t i = 0; i < values.size(); ++i) {
                const size_t index = axis == 0 ? i / shape[1] : i % shape[1];
                if (index >= range.offset && index < range.offset + range.length)
                    expected.push_back(values[i]);
            }
            EXPECT_EQ(sliced->cast_vector<int>(), expected) << "rank " << rank;
        }
    }
}

// Fewer KV heads than ranks: every rank keeps the one KV head its query heads use.
struct FewKvHeads {
    uint32_t kv_heads;
    uint32_t world_size;
};

class TPRankPassesFewKvHeadsTest : public ::testing::TestWithParam<FewKvHeads> {
protected:
    static BlockConfig config() {
        BlockConfig c;
        c.num_heads = 12;  // divides by 2, 3 and 4
        c.num_kv_heads = GetParam().kv_heads;
        return c;
    }
};

TEST_P(TPRankPassesFewKvHeadsTest, ReportsTheRanksSharingAKvHead) {
    auto model = make_transformer_block(config());
    const auto report = analyze(model, GetParam().world_size);
    EXPECT_EQ(report->kv_replicas, GetParam().world_size / GetParam().kv_heads);
}

TEST_P(TPRankPassesFewKvHeadsTest, KeepsOneKvHeadAndAShareOfItsGroup) {
    const auto [kv_heads, world_size] = GetParam();
    auto c = config();
    c.stateful = true;
    const auto models = rank_models(make_transformer_block(c), world_size);
    const auto head_dim = static_cast<int64_t>(c.head_dim);
    for (size_t rank = 0; rank < world_size; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        for (const auto& variable : models[rank]->get_variables())
            EXPECT_EQ(variable->get_info().data_shape[1].get_length(), 1);
        for (const auto& op : models[rank]->get_ordered_ops()) {
            if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                // The query heads of the rank, and its KV head expanded to as many.
                const auto local_q = static_cast<int64_t>(c.num_heads / world_size);
                for (size_t i = 0; i < 3; ++i)
                    EXPECT_EQ(sdpa->get_input_partial_shape(i)[1].get_length(), local_q) << "input " << i;
                EXPECT_EQ(sdpa->get_input_partial_shape(1)[3].get_length(), head_dim);
            }
        }
    }
}

TEST_P(TPRankPassesFewKvHeadsTest, LocalizesThePagedAttentionHeads) {
    const auto [kv_heads, world_size] = GetParam();
    auto c = config();
    const auto models = rank_models(make_paged_attention_block(c), world_size);
    for (size_t rank = 0; rank < world_size; ++rank) {
        const auto attention = paged_attention(models[rank]);
        ASSERT_NE(attention, nullptr);
        EXPECT_EQ(attention->get_rt_info().at("num_k_heads").as<int64_t>(), 1);
        EXPECT_EQ(attention->get_rt_info().at("num_v_heads").as<int64_t>(), 1);
        const auto head_dim = static_cast<int64_t>(c.head_dim);
        EXPECT_EQ(attention->get_input_partial_shape(0)[1].get_length(),
                  static_cast<int64_t>(c.num_heads / world_size) * head_dim);
        EXPECT_EQ(attention->get_input_partial_shape(1)[1].get_length(), head_dim);
    }
}

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPRankPassesFewKvHeadsTest,
                         ::testing::Values(FewKvHeads{1, 2}, FewKvHeads{1, 3}, FewKvHeads{1, 4}, FewKvHeads{2, 4}),
                         [](const ::testing::TestParamInfo<FewKvHeads>& info) {
                             return "kv" + std::to_string(info.param.kv_heads) + "_world" +
                                    std::to_string(info.param.world_size);
                         });

// Fused qkv_proj / gate_up_proj: one MatMul whose output is split; every rank's weight holds its
// share of every part, and the split takes the rank's parts.
struct FusedCase {
    std::string name;
    BlockConfig config;
};

static std::vector<FusedCase> fused_cases() {
    std::vector<FusedCase> cases;
    for (const auto qkv : {Fused::VARIADIC_SPLIT, Fused::SLICES}) {
        for (const auto gate_up : {Fused::SPLIT, Fused::VARIADIC_SPLIT}) {
            BlockConfig c;
            c.qkv = qkv;
            c.gate_up = gate_up;
            cases.push_back({std::string(qkv == Fused::SLICES ? "slices" : "variadic") +
                                 (gate_up == Fused::SPLIT ? "_chunk" : "_variadic"),
                             c});
        }
    }
    BlockConfig c;
    c.qkv = Fused::SLICES;
    c.gate_up = Fused::SPLIT;
    c.with_bias = true;
    c.stateful = true;
    cases.push_back({"bias_stateful", c});
    c = BlockConfig{};
    c.qkv = Fused::SLICES;
    c.num_heads = 24;  // an even number of quantization groups per rank on 2, 3 and 4 ranks
    c.num_kv_heads = 1;
    cases.push_back({"one_kv_head", c});
    return cases;
}

class TPRankPassesFusedTest : public ::testing::TestWithParam<std::tuple<FusedCase, uint32_t>> {};

TEST_P(TPRankPassesFusedTest, GivesEveryRankItsShareOfEveryPart) {
    const auto& [fused, world_size] = GetParam();
    const auto& c = fused.config;
    auto analyzed = make_transformer_block(c);
    const auto report = analyze(analyzed, world_size);
    EXPECT_EQ(report->attention_blocks, 1u);
    EXPECT_EQ(report->mlp_blocks, 1u);
    EXPECT_EQ(roles(analyzed).size(), c.gate_up != Fused::NONE ? 4u : 5u);  // qkv, o, gate_up or gate + up, down

    const auto replicas = world_size > c.num_kv_heads ? world_size / c.num_kv_heads : 1;
    const auto group = c.num_heads / c.num_kv_heads;
    const auto hd = static_cast<int64_t>(c.head_dim);
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        const auto model = rank_model(analyzed, rank, world_size);
        const auto q_heads = static_cast<int64_t>(rank_length({{c.num_heads, group / replicas}}, rank, world_size));
        const auto kv_heads =
            replicas > 1 ? 1 : static_cast<int64_t>(rank_length({{c.num_kv_heads, 1}}, rank, world_size));
        int64_t fused_qkv = -1, fused_gate_up = -1, down_in = -1;
        for (const auto& op : model->get_ordered_ops()) {
            const auto out = op->get_output_partial_shape(0);
            if (op->get_friendly_name() == "qkv_proj")
                fused_qkv = out[2].get_length();
            if (op->get_friendly_name() == "gate_up_proj")
                fused_gate_up = out[2].get_length();
            if (ov::is_type<ov::op::v0::MatMul>(op) && ov::is_type<ov::op::v1::Multiply>(op->get_input_node_ptr(0)))
                down_in = op->get_input_partial_shape(0)[2].get_length();
            if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
                for (size_t i = 0; i < 3; ++i)
                    EXPECT_EQ(sdpa->get_input_partial_shape(i)[1].get_length(), q_heads) << "input " << i;
            }
        }
        EXPECT_EQ(fused_qkv, (q_heads + 2 * kv_heads) * hd);
        if (c.gate_up != Fused::NONE) {
            EXPECT_EQ(fused_gate_up, 2 * down_in);
        }
        EXPECT_EQ(count_ops_of_type(model, all_reduce), 2u);
    }
}

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPRankPassesFusedTest,
                         ::testing::Combine(::testing::ValuesIn(fused_cases()), ::testing::Values(2u, 3u, 4u)),
                         [](const ::testing::TestParamInfo<std::tuple<FusedCase, uint32_t>>& info) {
                             return std::get<0>(info.param).name + "_world" + std::to_string(std::get<1>(info.param));
                         });

// Reference models: one rank's model after a pass, on small annotated graphs. TransformationTestsF also
// checks that every node carries fused names (rt_info is carried over) and that Results keep their
// tensor names.

namespace {

/// 0, 1, 2, ...
std::vector<float> sequence(size_t size) {
    std::vector<float> values(size);
    std::iota(values.begin(), values.end(), 0.f);
    return values;
}

/// x -> o_proj -> [TPAllReduce] -> Add(bias) -> Result
std::shared_ptr<ov::Model> row_parallel_projection(bool annotated, bool reduced) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, sequence(16));
    auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
    matmul->set_friendly_name("o_proj");
    if (annotated) {
        ProjectionRole role(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test");
        role.collective_id = 5;
        set_role(matmul, role);
    }
    std::shared_ptr<ov::Node> output = matmul;
    if (reduced)
        output = std::make_shared<ov::op::internal::TPAllReduce>(matmul, 1, 2, 0, 5, ov::op::internal::ReduceOp::SUM);
    auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, sequence(4));
    auto add = std::make_shared<ov::op::v1::Add>(output, bias);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
}

}  // namespace

// Axis 0 of the [8, 4] weight is one run, cut as a view; axis 1 a run per row, cut as a copy.
class TPWeightShardingReferenceTest : public TransformationTestsF,
                                      public ::testing::WithParamInterface<std::tuple<int64_t, uint32_t>> {};

TEST_P(TPWeightShardingReferenceTest, CutsAnAnnotatedWeight) {
    const auto [axis, rank] = GetParam();
    const ov::Shape shape{8, 4};
    const auto values = sequence(ov::shape_size(shape));
    auto cut = shape;
    cut[axis] /= 2;
    std::vector<float> slice;
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t index = axis == 0 ? i / shape[1] : i % shape[1];
        if (index / cut[axis] == rank)
            slice.push_back(values[i]);
    }
    // x[1, ?] -> MatMul(x, weight^T) -> Result
    auto project = [](const std::shared_ptr<ov::Node>& weight) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
        return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{x});
    };

    const auto weight = ov::op::v0::Constant::create(ov::element::f32, shape, values);
    const std::vector<Segment> segments{{shape[axis], 1}};
    set_shard(weight, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, axis, segments, "test"));
    model = project(weight);
    manager.register_pass<TPWeightShardingPass>(rank, 2);

    model_ref = project(ov::op::v0::Constant::create(ov::element::f32, cut, slice));
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPWeightShardingReferenceTest,
                         ::testing::Combine(::testing::Values(int64_t{0}, int64_t{1}), ::testing::Values(0u, 1u)),
                         [](const ::testing::TestParamInfo<std::tuple<int64_t, uint32_t>>& info) {
                             return "axis" + std::to_string(std::get<0>(info.param)) + "_rank" +
                                    std::to_string(std::get<1>(info.param));
                         });

using TPRankPassesReferenceTest = TransformationTestsF;

// A column-parallel projection of 4 heads of 4 and its head Reshape, on rank 1 of 2: the weight keeps
// heads 2 and 3, the shape constant gets their count.
TEST_F(TPRankPassesReferenceTest, GivesAHeadReshapeTheRanksHeadCount) {
    auto heads = [](const std::shared_ptr<ov::Node>& weight, const std::shared_ptr<ov::Node>& shape) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(matmul, shape, true);
        return std::make_shared<ov::Model>(ov::OutputVector{reshape}, ov::ParameterVector{x});
    };
    const auto values = sequence(16 * 4);
    {
        const auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 4}, values);
        set_shard(weight, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{16, 4}}, "test"));
        const auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 4, 4});
        ShardAnnotation count(ShardStrategy::COLUMN_PARALLEL, -1, {{4, 1}}, "test");
        count.elements = {2};
        set_shard(shape, count);
        model = heads(weight, shape);
        manager.register_pass<TPWeightShardingPass>(1, 2);
    }
    {
        const std::vector<float> rows(values.begin() + 8 * 4, values.end());
        model_ref = heads(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{8, 4}, rows),
                          ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 2, 4}));
    }
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TPRankPassesReferenceTest, PutsAnAllReduceOnARowParallelProjection) {
    model = row_parallel_projection(true, false);
    manager.register_pass<TPInsertCollectives>(1, 2);
    model_ref = row_parallel_projection(false, true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TPRankPassesReferenceTest, InsertsNothingTheSecondTime) {
    model = row_parallel_projection(true, false);
    manager.register_pass<TPInsertCollectives>(1, 2);
    manager.register_pass<TPInsertCollectives>(1, 2);
    model_ref = row_parallel_projection(false, true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// x -> lm_head -> [TPGather] -> Result: the gather now produces the model output, under the
// projection's tensor names and a name that contains the projection's.
TEST_F(TPRankPassesReferenceTest, PutsAGatherOnTheVocabularyProjection) {
    auto lm_head = [](bool annotated, bool gathered) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{8, 4}, sequence(32));
        auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
        matmul->set_friendly_name("lm_head");
        if (annotated) {
            ProjectionRole role(ShardStrategy::COLUMN_PARALLEL, Collective::GATHER, 0, "test");
            role.collective_id = 7;
            set_role(matmul, role);
        }
        std::shared_ptr<ov::Node> output = matmul;
        if (gathered)
            output = std::make_shared<ov::op::internal::TPGather>(matmul, 0, 2, 0, 7, -1);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x});
    };
    model = lm_head(true, false);
    manager.register_pass<TPInsertCollectives>(0, 2);
    model_ref = lm_head(false, true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    enable_soft_names_comparison();
}


// ---- From qwen35-mp-t01 ----
namespace {

/// Builds a 4D int4 compressed MoE weight chain:
/// `Const[E, out, G, gs] -> Convert(f16) -> Subtract(Convert(zp[E, out, G, 1])) -> Multiply(scale[E, out, G, 1]) -> Reshape[E, out, G*gs]`
/// with deterministic raw nibble values and WeightlessCacheAttribute attached to every weight constant.
struct MoE4DGraph {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> matmul;
    std::shared_ptr<ov::op::v0::Constant> weight;
    std::shared_ptr<ov::op::v0::Constant> zp;
    std::shared_ptr<ov::op::v0::Constant> scale;
};

MoE4DGraph make_moe_4d_projection(ov::element::Type et,
                                  size_t experts,
                                  size_t out_dim,
                                  size_t num_groups,
                                  size_t group_size) {
    const size_t in_dim = num_groups * group_size;
    const ov::Shape w_shape{experts, out_dim, num_groups, group_size};
    const size_t w_elems = ov::shape_size(w_shape);
    auto w_buf = std::make_shared<ov::AlignedBuffer>((w_elems + 1) / 2);
    auto* w_bytes = reinterpret_cast<uint8_t*>(w_buf->data());
    for (size_t i = 0; i < w_buf->size(); ++i)
        w_bytes[i] = static_cast<uint8_t>(((i * 37 + 11) & 0xF) | ((((i * 53 + 7) & 0xF)) << 4));
    auto weight = std::make_shared<ov::op::v0::Constant>(et, w_shape, w_buf);
    weight->set_friendly_name("moe_w");
    weight->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(weight->get_byte_size(), 128, et);

    const ov::Shape q_shape{experts, out_dim, num_groups, 1};
    const size_t q_elems = ov::shape_size(q_shape);
    auto zp_buf = std::make_shared<ov::AlignedBuffer>((q_elems + 1) / 2);
    auto* zp_bytes = reinterpret_cast<uint8_t*>(zp_buf->data());
    for (size_t i = 0; i < zp_buf->size(); ++i)
        zp_bytes[i] = static_cast<uint8_t>(((i * 13 + 3) & 0xF) | ((((i * 29 + 5) & 0xF)) << 4));
    auto zp = std::make_shared<ov::op::v0::Constant>(et, q_shape, zp_buf);
    zp->set_friendly_name("moe_zp");
    zp->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(zp->get_byte_size(), 4096, et);

    std::vector<ov::float16> scale_vals(q_elems);
    for (size_t i = 0; i < q_elems; ++i)
        scale_vals[i] = ov::float16(static_cast<float>((i % 17) + 1) * 0.25f);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, q_shape, scale_vals);
    scale->set_friendly_name("moe_scale");
    scale->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(scale->get_byte_size(), 8192, ov::element::f16);

    auto cvt_w = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16);
    auto cvt_zp = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
    auto sub = std::make_shared<ov::op::v1::Subtract>(cvt_w, cvt_zp);
    auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
    auto shape_c = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{3},
        std::vector<int64_t>{static_cast<int64_t>(experts),
                             static_cast<int64_t>(out_dim),
                             static_cast<int64_t>(in_dim)});
    shape_c->set_friendly_name("moe_shape");
    auto reshape = std::make_shared<ov::op::v1::Reshape>(mul, shape_c, false);

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{experts, 2, in_dim});
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, reshape, false, true);
    mm->set_friendly_name("moe_proj");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{mm}, ov::ParameterVector{x});
    return {model, mm, weight, zp, scale};
}

std::shared_ptr<ov::op::v0::Constant> find_constant_prefix(const std::shared_ptr<ov::Model>& model,
                                                           const std::string& prefix) {
    for (const auto& op : model->get_ordered_ops()) {
        if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
            c && c->get_friendly_name().rfind(prefix, 0) == 0)
            return c;
    }
    return nullptr;
}

}  // namespace

TEST(TPRankPasses3DTest, Shards3DBatchedWeightsAcrossWorldSizes) {
    constexpr size_t E = 4;
    constexpr size_t OUT = 32;
    constexpr size_t IN = 16;
    constexpr size_t T = 2;

    for (const auto et : {ov::element::f32, ov::element::f16}) {
        for (const bool transpose_b : {true, false}) {
            for (const auto strategy : {ShardStrategy::COLUMN_PARALLEL, ShardStrategy::ROW_PARALLEL}) {
                for (const uint32_t world_size : {2u, 4u, 8u}) {
                    SCOPED_TRACE(std::string(et.get_type_name()) + "_tb" + std::to_string(transpose_b) + "_" +
                                 (strategy == ShardStrategy::COLUMN_PARALLEL ? "col" : "row") + "_w" +
                                 std::to_string(world_size));
                    const ov::Shape w_shape = transpose_b ? ov::Shape{E, OUT, IN} : ov::Shape{E, IN, OUT};
                    std::vector<float> w_vals(ov::shape_size(w_shape));
                    for (size_t i = 0; i < w_vals.size(); ++i)
                        w_vals[i] = static_cast<float>(i % 251) - 100.f;
                    auto weight = ov::op::v0::Constant::create(et, w_shape, w_vals);
                    weight->set_friendly_name("w3d");
                    weight->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                        ov::WeightlessCacheAttribute(weight->get_byte_size(), 64, et);

                    const size_t split_dim = strategy == ShardStrategy::COLUMN_PARALLEL ? OUT : IN;
                    const int64_t split_axis =
                        (strategy == ShardStrategy::COLUMN_PARALLEL) ? (transpose_b ? 1 : 2) : (transpose_b ? 2 : 1);

                    // Keep activation feature dim dynamic so row-parallel slicing passes validate_nodes_and_infer_types.
                    auto x = std::make_shared<ov::op::v0::Parameter>(et, ov::PartialShape{E, T, -1});
                    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight, false, transpose_b);
                    mm->set_friendly_name("mm3d");

                    std::shared_ptr<ov::Node> out_node = mm;
                    std::vector<float> b_vals(E * OUT);
                    for (size_t i = 0; i < b_vals.size(); ++i)
                        b_vals[i] = static_cast<float>(i);
                    if (strategy == ShardStrategy::COLUMN_PARALLEL) {
                        auto bias = ov::op::v0::Constant::create(et, ov::Shape{E, 1, OUT}, b_vals);
                        bias->set_friendly_name("b3d");
                        out_node = std::make_shared<ov::op::v1::Add>(mm, bias);
                    }
                    auto analyzed = std::make_shared<ov::Model>(ov::OutputVector{out_node}, ov::ParameterVector{x});

                    const std::vector<Segment> segments{{split_dim, 1}};
                    blocks::annotate_projection(mm,
                                                strategy,
                                                segments,
                                                strategy == ShardStrategy::ROW_PARALLEL ? Collective::ALL_REDUCE
                                                                                        : Collective::NONE,
                                                world_size,
                                                "test_3d");

                    for (uint32_t rank = 0; rank < world_size; ++rank) {
                        auto cloned = analyzed->clone();
                        auto stats = std::make_shared<TPShardingStats>();
                        TPWeightShardingPass(rank, world_size, stats).run_on_model(cloned);

                        auto sliced_w = find_constant_prefix(cloned, "w3d");
                        ASSERT_NE(sliced_w, nullptr);
                        ov::Shape expected_shape = w_shape;
                        expected_shape[split_axis] /= world_size;
                        EXPECT_EQ(sliced_w->get_shape(), expected_shape);

                        // outer >= E = 4 > 1: copy path, WeightlessCacheAttribute must be dropped.
                        EXPECT_EQ(stats->views, 0u);
                        EXPECT_GE(stats->copies, 1u);
                        EXPECT_EQ(sliced_w->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()),
                                  0u);

                        const auto range = rank_ranges(segments, rank, world_size).front();
                        std::vector<float> expected_w;
                        for (size_t e = 0; e < w_shape[0]; ++e) {
                            for (size_t d1 = 0; d1 < w_shape[1]; ++d1) {
                                for (size_t d2 = 0; d2 < w_shape[2]; ++d2) {
                                    const size_t coord = split_axis == 1 ? d1 : d2;
                                    if (coord >= range.offset && coord < range.offset + range.length)
                                        expected_w.push_back(w_vals[(e * w_shape[1] + d1) * w_shape[2] + d2]);
                                }
                            }
                        }
                        EXPECT_EQ(sliced_w->cast_vector<float>(), expected_w) << "rank " << rank;

                        if (strategy == ShardStrategy::COLUMN_PARALLEL) {
                            auto sliced_b = find_constant_prefix(cloned, "b3d");
                            ASSERT_NE(sliced_b, nullptr);
                            EXPECT_EQ(sliced_b->get_shape(), (ov::Shape{E, 1, OUT / world_size}));
                            std::vector<float> expected_b;
                            for (size_t e = 0; e < E; ++e) {
                                for (size_t o = range.offset; o < range.offset + range.length; ++o)
                                    expected_b.push_back(b_vals[e * OUT + o]);
                            }
                            EXPECT_EQ(sliced_b->cast_vector<float>(), expected_b) << "rank " << rank;
                        }
                    }
                }
            }
        }
    }

    // E = 1, axis = 1: outer == 1 produces a zero-copy view and updates WeightlessCacheAttribute.
    {
        const ov::Shape w_shape{1, OUT, IN};
        auto weight = ov::op::v0::Constant::create(ov::element::f16, w_shape, sequence(ov::shape_size(w_shape)));
        weight->set_friendly_name("w1e");
        constexpr size_t base_offset = 1024;
        weight->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(weight->get_byte_size(), base_offset, ov::element::f16);
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, T, IN});
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
        auto analyzed = std::make_shared<ov::Model>(ov::OutputVector{mm}, ov::ParameterVector{x});
        blocks::annotate_projection(mm, ShardStrategy::COLUMN_PARALLEL, {{OUT, 1}}, Collective::NONE, 4, "test_1e");

        auto cloned = analyzed->clone();
        auto stats = std::make_shared<TPShardingStats>();
        TPWeightShardingPass(2, 4, stats).run_on_model(cloned);
        EXPECT_EQ(stats->views, 1u);
        EXPECT_EQ(stats->copies, 0u);
        auto sliced_w = find_constant_prefix(cloned, "w1e");
        ASSERT_NE(sliced_w, nullptr);
        const auto it = sliced_w->get_rt_info().find(ov::WeightlessCacheAttribute::get_type_info_static());
        ASSERT_NE(it, sliced_w->get_rt_info().end());
        const auto attr = it->second.as<ov::WeightlessCacheAttribute>();
        EXPECT_EQ(attr.original_size, weight->get_byte_size() / 4);
        EXPECT_EQ(attr.bin_offset, base_offset + 2 * (weight->get_byte_size() / 4));
    }
}

TEST(TPRankPasses3DTest, Shards4DCompressedInt4MoEWeightChains) {
    constexpr size_t E = 4;
    constexpr size_t GS = 128;

    for (const auto et : {ov::element::u4, ov::element::i4}) {
        // Gate/Up: [E, 1024, 24, 128] -> [E, 1024, 3072], sharded on axis 1 (out_features).
        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE("gate_up_" + std::string(et.get_type_name()) + "_w" + std::to_string(world_size));
            auto g = make_moe_4d_projection(et, E, 1024, 24, GS);
            blocks::annotate_projection(g.matmul,
                                        ShardStrategy::COLUMN_PARALLEL,
                                        {{1024, 1}},
                                        Collective::NONE,
                                        world_size,
                                        "moe_gate");
            const auto* src_w = static_cast<const uint8_t*>(g.weight->get_data_ptr());
            const auto* src_zp = static_cast<const uint8_t*>(g.zp->get_data_ptr());
            const auto src_scale = g.scale->cast_vector<ov::float16>();
            const size_t local_out = 1024 / world_size;
            const size_t w_row_bytes = 24 * GS / 2;
            const size_t zp_row_bytes = 24 / 2;

            for (uint32_t rank = 0; rank < world_size; ++rank) {
                auto cloned = g.model->clone();
                TPWeightShardingPass(rank, world_size).run_on_model(cloned);

                auto sw = find_constant_prefix(cloned, "moe_w");
                auto szp = find_constant_prefix(cloned, "moe_zp");
                auto sscale = find_constant_prefix(cloned, "moe_scale");
                auto sshape = find_constant_prefix(cloned, "moe_shape");
                ASSERT_NE(sw, nullptr);
                ASSERT_NE(szp, nullptr);
                ASSERT_NE(sscale, nullptr);
                ASSERT_NE(sshape, nullptr);

                EXPECT_EQ(sw->get_shape(), (ov::Shape{E, local_out, 24, GS}));
                EXPECT_EQ(szp->get_shape(), (ov::Shape{E, local_out, 24, 1}));
                EXPECT_EQ(sscale->get_shape(), (ov::Shape{E, local_out, 24, 1}));
                EXPECT_EQ(sshape->cast_vector<int64_t>(),
                          (std::vector<int64_t>{static_cast<int64_t>(E), static_cast<int64_t>(local_out), 3072}));
                EXPECT_EQ(cloned->get_results()[0]->get_output_partial_shape(0),
                          (ov::PartialShape{E, 2, static_cast<int64_t>(local_out)}));

                // Non-view copies (outer >= E = 4) must drop WeightlessCacheAttribute.
                EXPECT_EQ(sw->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);
                EXPECT_EQ(szp->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);
                EXPECT_EQ(sscale->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);

                // Byte-exact comparison of packed 4-bit weights, zero points, and f16 scales.
                const auto* dst_w = static_cast<const uint8_t*>(sw->get_data_ptr());
                const auto* dst_zp = static_cast<const uint8_t*>(szp->get_data_ptr());
                const auto dst_scale = sscale->cast_vector<ov::float16>();
                for (size_t e = 0; e < E; ++e) {
                    const size_t src_e_off = (e * 1024 + rank * local_out) * w_row_bytes;
                    const size_t dst_e_off = e * local_out * w_row_bytes;
                    EXPECT_EQ(std::memcmp(dst_w + dst_e_off, src_w + src_e_off, local_out * w_row_bytes), 0)
                        << "weight mismatch rank=" << rank << " e=" << e;

                    const size_t src_zp_off = (e * 1024 + rank * local_out) * zp_row_bytes;
                    const size_t dst_zp_off = e * local_out * zp_row_bytes;
                    EXPECT_EQ(std::memcmp(dst_zp + dst_zp_off, src_zp + src_zp_off, local_out * zp_row_bytes), 0)
                        << "zp mismatch rank=" << rank << " e=" << e;

                    for (size_t o = 0; o < local_out; ++o) {
                        for (size_t grp = 0; grp < 24; ++grp) {
                            EXPECT_EQ(dst_scale[(e * local_out + o) * 24 + grp],
                                      src_scale[(e * 1024 + rank * local_out + o) * 24 + grp]);
                        }
                    }
                }
            }
        }

        // Down: [E, 3072, 8, 128] -> [E, 3072, 1024], sharded on axis 2 (in_features, group_size=128).
        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE("down_" + std::string(et.get_type_name()) + "_w" + std::to_string(world_size));
            auto g = make_moe_4d_projection(et, E, 3072, 8, GS);
            // Dynamic activation input feature dim so row-parallel model validates after weight slicing.
            g.model->get_parameters()[0]->set_partial_shape(ov::PartialShape{E, 2, -1});
            g.model->validate_nodes_and_infer_types();
            blocks::annotate_projection(g.matmul,
                                        ShardStrategy::ROW_PARALLEL,
                                        {{1024, GS}},
                                        Collective::ALL_REDUCE,
                                        world_size,
                                        "moe_down");
            const auto* src_w = static_cast<const uint8_t*>(g.weight->get_data_ptr());
            const auto src_zp = g.zp->cast_vector<int>();
            const auto src_scale = g.scale->cast_vector<ov::float16>();
            const size_t local_g = 8 / world_size;
            const size_t w_group_bytes = GS / 2;

            for (uint32_t rank = 0; rank < world_size; ++rank) {
                auto cloned = g.model->clone();
                TPWeightShardingPass(rank, world_size).run_on_model(cloned);

                auto sw = find_constant_prefix(cloned, "moe_w");
                auto szp = find_constant_prefix(cloned, "moe_zp");
                auto sscale = find_constant_prefix(cloned, "moe_scale");
                auto sshape = find_constant_prefix(cloned, "moe_shape");
                ASSERT_NE(sw, nullptr);
                ASSERT_NE(szp, nullptr);
                ASSERT_NE(sscale, nullptr);
                ASSERT_NE(sshape, nullptr);

                EXPECT_EQ(sw->get_shape(), (ov::Shape{E, 3072, local_g, GS}));
                EXPECT_EQ(szp->get_shape(), (ov::Shape{E, 3072, local_g, 1}));
                EXPECT_EQ(sscale->get_shape(), (ov::Shape{E, 3072, local_g, 1}));
                EXPECT_EQ(sshape->cast_vector<int64_t>(),
                          (std::vector<int64_t>{static_cast<int64_t>(E), 3072, static_cast<int64_t>(local_g * GS)}));
                EXPECT_EQ(cloned->get_results()[0]->get_output_partial_shape(0), (ov::PartialShape{E, 2, 3072}));

                EXPECT_EQ(sw->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);
                EXPECT_EQ(szp->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);
                EXPECT_EQ(sscale->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);

                // Byte-exact weight check and exact element check on zp (note: world_size=8 => local_g=1,
                // which hits the nibble-unaligned copy path on zp!).
                const auto* dst_w = static_cast<const uint8_t*>(sw->get_data_ptr());
                const auto dst_zp = szp->cast_vector<int>();
                const auto dst_scale = sscale->cast_vector<ov::float16>();
                for (size_t eo = 0; eo < E * 3072; ++eo) {
                    const size_t src_off = (eo * 8 + rank * local_g) * w_group_bytes;
                    const size_t dst_off = eo * local_g * w_group_bytes;
                    EXPECT_EQ(std::memcmp(dst_w + dst_off, src_w + src_off, local_g * w_group_bytes), 0)
                        << "weight mismatch rank=" << rank << " eo=" << eo;
                    for (size_t grp = 0; grp < local_g; ++grp) {
                        EXPECT_EQ(dst_zp[eo * local_g + grp], src_zp[eo * 8 + rank * local_g + grp]);
                        EXPECT_EQ(dst_scale[eo * local_g + grp], src_scale[eo * 8 + rank * local_g + grp]);
                    }
                }
            }
        }
    }
}

TEST(TPRankPasses3DTest, CutsNibbleUnaligned4DConstants) {
    struct Case {
        ov::Shape shape;
        int64_t axis;
        uint32_t world_size;
    };
    const std::vector<Case> cases{
        // Axis 2, inner=1, odd range length=3 & offset=3 (nibble-unaligned per-row copy).
        {ov::Shape{3, 5, 6, 1}, 2, 2},
        // Axis 1, odd inner=3*5=15, odd range length*inner=15 & offset*inner=15,30,45.
        {ov::Shape{3, 4, 3, 5}, 1, 4},
    };
    for (const auto et : {ov::element::u4, ov::element::i4}) {
        for (const auto& c : cases) {
            SCOPED_TRACE(std::string(et.get_type_name()) + "_axis" + std::to_string(c.axis));
            std::vector<int> values(ov::shape_size(c.shape));
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = et == ov::element::u4 ? static_cast<int>(i % 16) : static_cast<int>(i % 16) - 8;

            auto constant = ov::op::v0::Constant::create(et, c.shape, values);
            constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                ov::WeightlessCacheAttribute(constant->get_byte_size(), 256, et);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{constant}, ov::ParameterVector{});
            const std::vector<Segment> segments{{c.shape[c.axis], 1}};
            set_shard(constant, ShardAnnotation(ShardStrategy::ROW_PARALLEL, c.axis, segments, "nibble4d"));

            size_t outer = 1;
            for (int64_t d = 0; d < c.axis; ++d)
                outer *= c.shape[d];
            size_t inner = 1;
            for (size_t d = static_cast<size_t>(c.axis) + 1; d < c.shape.size(); ++d)
                inner *= c.shape[d];

            for (uint32_t rank = 0; rank < c.world_size; ++rank) {
                auto cloned = model->clone();
                auto stats = std::make_shared<TPShardingStats>();
                TPWeightShardingPass(rank, c.world_size, stats).run_on_model(cloned);
                auto sliced =
                    ov::as_type_ptr<ov::op::v0::Constant>(cloned->get_results()[0]->get_input_node_shared_ptr(0));
                ASSERT_NE(sliced, nullptr);
                EXPECT_EQ(stats->copies, 1u);
                EXPECT_EQ(stats->views, 0u);
                EXPECT_EQ(sliced->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 0u);

                const auto range = rank_ranges(segments, rank, c.world_size).front();
                std::vector<int> expected;
                for (size_t o = 0; o < outer; ++o) {
                    const size_t base = (o * c.shape[c.axis] + range.offset) * inner;
                    for (size_t k = 0; k < range.length * inner; ++k)
                        expected.push_back(values[base + k]);
                }
                EXPECT_EQ(sliced->cast_vector<int>(), expected) << "rank " << rank;
            }
        }
    }
}


// ---- From qwen35-mp-t02 ----

TEST(TPRankPassesTest, InsertsAllReduceOnAddNodePreservingNamesAndRtInfo) {
    auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto add = std::make_shared<ov::op::v1::Add>(a, b);
    add->set_friendly_name("moe_add");
    add->output(0).set_names({"moe_output_tensor"});
    add->get_rt_info()["custom_marker"] = std::string("keep_me");
    ProjectionRole role(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "TPTiled3GemmMoEBlock");
    role.collective_id = 3;
    set_role(add, role);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{a, b});

    EXPECT_TRUE(TPInsertCollectives(1, 2).run_on_model(model));
    // Idempotent on a second run.
    EXPECT_FALSE(TPInsertCollectives(1, 2).run_on_model(model));

    EXPECT_EQ(count_ops_of_type(model, all_reduce), 1u);
    auto ar = ov::as_type_ptr<ov::op::internal::TPAllReduce>(model->get_result()->get_input_node_shared_ptr(0));
    ASSERT_NE(ar, nullptr);
    EXPECT_EQ(ar->get_friendly_name(), "tp_allreduce/moe_add");
    EXPECT_EQ(ar->get_collective_id(), 3u);
    EXPECT_EQ(ar->get_group_rank(), 1u);
    EXPECT_EQ(ar->get_group_size(), 2u);
    EXPECT_EQ(ar->output(0).get_names(), std::unordered_set<std::string>({"moe_output_tensor"}));
    EXPECT_TRUE(add->output(0).get_names().empty());
    EXPECT_EQ(get_role(*ar), nullptr);
    ASSERT_NE(ar->get_rt_info().find("custom_marker"), ar->get_rt_info().end());
    EXPECT_EQ(ar->get_rt_info().at("custom_marker").as<std::string>(), "keep_me");

    strip_annotations(*model);
    EXPECT_EQ(get_role(*add), nullptr);
}

TEST(TPRankPassesTest, InsertsAllReduceOnReduceSumNodePreservingNamesAndRtInfo) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 1, 4});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto rsum = std::make_shared<ov::op::v1::ReduceSum>(x, axes, false);
    rsum->set_friendly_name("moe_reduce_sum");
    rsum->output(0).set_names({"routed_output_tensor"});
    rsum->get_rt_info()["custom_marker"] = std::string("keep_reduce");
    ProjectionRole role(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "TPTiled3GemmMoEBlock");
    role.collective_id = 4;
    set_role(rsum, role);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rsum}, ov::ParameterVector{x});

    EXPECT_TRUE(TPInsertCollectives(0, 4).run_on_model(model));
    EXPECT_FALSE(TPInsertCollectives(0, 4).run_on_model(model));

    EXPECT_EQ(count_ops_of_type(model, all_reduce), 1u);
    auto ar = ov::as_type_ptr<ov::op::internal::TPAllReduce>(model->get_result()->get_input_node_shared_ptr(0));
    ASSERT_NE(ar, nullptr);
    EXPECT_EQ(ar->get_friendly_name(), "tp_allreduce/moe_reduce_sum");
    EXPECT_EQ(ar->get_collective_id(), 4u);
    EXPECT_EQ(ar->get_group_rank(), 0u);
    EXPECT_EQ(ar->get_group_size(), 4u);
    EXPECT_EQ(ar->output(0).get_names(), std::unordered_set<std::string>({"routed_output_tensor"}));
    EXPECT_TRUE(rsum->output(0).get_names().empty());
    EXPECT_EQ(get_role(*ar), nullptr);
    ASSERT_NE(ar->get_rt_info().find("custom_marker"), ar->get_rt_info().end());
    EXPECT_EQ(ar->get_rt_info().at("custom_marker").as<std::string>(), "keep_reduce");

    strip_annotations(*model);
    EXPECT_EQ(get_role(*rsum), nullptr);
}

TEST(TPRankPassesTest, NumbersAndInsertsCollectivesDeterministicallyOnMixedAnchorNodes) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, sequence(16));

    // Anchor 0: MatMul with ALL_REDUCE
    auto o_proj = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
    o_proj->set_friendly_name("o_proj");
    o_proj->output(0).set_names({"attn_out"});
    set_role(o_proj, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));

    // Non-collective roles: must not consume collective_id or get a collective op
    auto router = std::make_shared<ov::op::v0::MatMul>(o_proj, w, false, true);
    router->set_friendly_name("router");
    set_role(router, ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, "test"));

    auto routed_down = std::make_shared<ov::op::v0::MatMul>(router, w, false, true);
    routed_down->set_friendly_name("routed_down");
    set_role(routed_down, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::NONE, 0, "test"));

    // Anchor 1: ReduceSum with ALL_REDUCE
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto routed_sum = std::make_shared<ov::op::v1::ReduceSum>(routed_down, axes, true);
    routed_sum->set_friendly_name("routed_sum");
    routed_sum->output(0).set_names({"routed_sum_out"});
    set_role(routed_sum, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));

    // Anchor 2: Add with ALL_REDUCE
    auto moe_add = std::make_shared<ov::op::v1::Add>(routed_sum, o_proj);
    moe_add->set_friendly_name("moe_add");
    moe_add->output(0).set_names({"moe_add_out"});
    set_role(moe_add, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));

    auto model = std::make_shared<ov::Model>(ov::OutputVector{moe_add}, ov::ParameterVector{x});

    // Numbering twice must produce identical deterministic IDs in topological graph order.
    number_collectives(*model);
    ASSERT_NE(get_role(*o_proj), nullptr);
    ASSERT_NE(get_role(*routed_sum), nullptr);
    ASSERT_NE(get_role(*moe_add), nullptr);
    EXPECT_EQ(get_role(*o_proj)->collective_id, 0u);
    EXPECT_EQ(get_role(*routed_sum)->collective_id, 1u);
    EXPECT_EQ(get_role(*moe_add)->collective_id, 2u);
    EXPECT_EQ(get_role(*router)->collective_id, 0u);
    EXPECT_EQ(get_role(*routed_down)->collective_id, 0u);

    number_collectives(*model);
    EXPECT_EQ(get_role(*o_proj)->collective_id, 0u);
    EXPECT_EQ(get_role(*routed_sum)->collective_id, 1u);
    EXPECT_EQ(get_role(*moe_add)->collective_id, 2u);

    EXPECT_TRUE(TPInsertCollectives(0, 2).run_on_model(model));
    strip_annotations(*model);

    std::vector<std::pair<std::string, uint64_t>> inserted;
    for (const auto& op : model->get_ordered_ops()) {
        EXPECT_EQ(get_role(*op), nullptr) << op->get_friendly_name();
        if (const auto ar = ov::as_type_ptr<ov::op::internal::TPAllReduce>(op))
            inserted.emplace_back(ar->get_friendly_name(), ar->get_collective_id());
    }
    const std::vector<std::pair<std::string, uint64_t>> expected{
        {"tp_allreduce/o_proj", 0u},
        {"tp_allreduce/routed_sum", 1u},
        {"tp_allreduce/moe_add", 2u},
    };
    EXPECT_EQ(inserted, expected);
    EXPECT_EQ(model->get_result()->input_value(0).get_names(), std::unordered_set<std::string>({"moe_add_out"}));
}


// ---- From qwen35-mp-t03 ----
// Gated Output Attention: verify per-rank shapes across Q/K/V/O, VariadicSplit, gate_reshape, and
// attention ops for Q=32, KV=2 (kv_replicas = 1, 2, 4 at N = 2, 4, 8).
TEST(TPRankPassesGatedAttentionTest, LocalizesShapesAndWeightsAcrossWorldSizes) {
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

    for (const bool paged : {false, true}) {
        config.stateful = !paged;
        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE((paged ? "paged_world" : "sdpa_world") + std::to_string(world_size));
            auto base = paged ? make_paged_attention_block(config) : make_transformer_block(config);
            const auto models = rank_models(base, world_size);
            const auto local_q = static_cast<int64_t>(config.num_heads / world_size);
            const auto local_kv = static_cast<int64_t>(world_size > config.num_kv_heads ? 1 : config.num_kv_heads / world_size);
            const auto hd = static_cast<int64_t>(config.head_dim);

            for (uint32_t rank = 0; rank < world_size; ++rank) {
                SCOPED_TRACE("rank " + std::to_string(rank));
                const auto& shard = models[rank];
                EXPECT_EQ(count_ops_of_type(shard, all_reduce), 2u);

                bool checked_split = false;
                bool checked_gate_reshape = false;
                bool checked_attn = false;
                for (const auto& op : shard->get_ordered_ops()) {
                    if (ov::is_type<ov::op::v1::VariadicSplit>(op)) {
                        EXPECT_EQ(op->get_input_partial_shape(0)[2].get_length(), local_q);
                        EXPECT_EQ(op->get_input_partial_shape(0)[3].get_length(), 2 * hd);
                        EXPECT_EQ(op->get_output_partial_shape(0)[2].get_length(), local_q);
                        EXPECT_EQ(op->get_output_partial_shape(0)[3].get_length(), hd);
                        EXPECT_EQ(op->get_output_partial_shape(1)[2].get_length(), local_q);
                        EXPECT_EQ(op->get_output_partial_shape(1)[3].get_length(), hd);
                        checked_split = true;
                    } else if (op->get_friendly_name() == "gate_reshape") {
                        EXPECT_EQ(op->get_output_partial_shape(0)[2].get_length(), local_q * hd);
                        checked_gate_reshape = true;
                    } else if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(op)) {
                        for (size_t i = 0; i < 3; ++i)
                            EXPECT_EQ(op->get_input_partial_shape(i)[1].get_length(), local_q);
                        checked_attn = true;
                    } else if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
                        EXPECT_EQ(op->get_input_partial_shape(0)[1].get_length(), local_q * hd);
                        EXPECT_EQ(op->get_input_partial_shape(1)[1].get_length(), local_kv * hd);
                        EXPECT_EQ(op->get_input_partial_shape(2)[1].get_length(), local_kv * hd);
                        EXPECT_EQ(op->get_rt_info().at("num_k_heads").as<int64_t>(), local_kv);
                        EXPECT_EQ(op->get_rt_info().at("num_v_heads").as<int64_t>(), local_kv);
                        checked_attn = true;
                    }
                }
                EXPECT_TRUE(checked_split);
                EXPECT_TRUE(checked_gate_reshape);
                EXPECT_TRUE(checked_attn);
            }
        }
    }
}

namespace {

/// Converts ReadValue/Assign variables into explicit past/present KV parameters & results and
/// decomposes SDPA so ov::Model::evaluate() can run multi-step stateful attention on CPU.
struct StatelessEvalModel {
    std::shared_ptr<ov::Model> model;
    std::vector<ov::Tensor> kv_state;  ///< [past_key, past_value] carried between steps
};

StatelessEvalModel prepare_for_cpu_eval(const std::shared_ptr<ov::Model>& original) {
    auto cloned = original->clone();
    ov::pass::Manager pm;
    pm.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    pm.register_pass<ov::pass::ConvertConvertLike>();
    pm.run_passes(cloned);

    std::map<std::string, std::shared_ptr<ov::op::v0::Parameter>> past_params;
    std::map<std::string, ov::Output<ov::Node>> present_outputs;
    for (const auto& op : cloned->get_ordered_ops()) {
        if (auto rv = ov::as_type_ptr<ov::op::v6::ReadValue>(op)) {
            const auto& info = rv->get_variable()->get_info();
            auto param = std::make_shared<ov::op::v0::Parameter>(info.data_type, info.data_shape);
            param->set_friendly_name("past_" + info.variable_id);
            rv->output(0).replace(param->output(0));
            past_params[info.variable_id] = param;
        }
    }
    for (const auto& sink : cloned->get_sinks()) {
        if (auto assign = ov::as_type_ptr<ov::op::v6::Assign>(sink))
            present_outputs[assign->get_variable_id()] = assign->input_value(0);
    }

    ov::ParameterVector params = cloned->get_parameters();
    ov::OutputVector results{cloned->get_results()[0]->input_value(0)};
    std::vector<ov::Tensor> initial_kv;
    for (const auto& [id, param] : past_params) {
        params.push_back(param);
        results.push_back(present_outputs.at(id));
        const auto& ps = param->get_partial_shape();
        ov::Shape init_shape{static_cast<size_t>(ps[0].get_length()),
                             static_cast<size_t>(ps[1].get_length()),
                             0u,
                             static_cast<size_t>(ps[3].get_length())};
        initial_kv.emplace_back(param->get_element_type(), init_shape);
    }
    return {std::make_shared<ov::Model>(results, params), std::move(initial_kv)};
}

/// Splits a prepared rank model at its TPAllReduce boundaries so partial sums can be summed across
/// ranks while carrying each rank's local KV state across prefill + decode steps.
struct CutRankModel {
    std::vector<std::shared_ptr<ov::Model>> stages;
    std::vector<ov::Tensor> kv_state;
};

CutRankModel cut_at_all_reduces(const std::shared_ptr<ov::Model>& rank_model) {
    auto prepared = prepare_for_cpu_eval(rank_model);
    auto& m = prepared.model;
    std::vector<std::shared_ptr<ov::Node>> reduces;
    for (const auto& op : m->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::TPAllReduce>(op))
            reduces.push_back(op);
    }
    EXPECT_EQ(reduces.size(), 2u);

    ov::ParameterVector all_params = m->get_parameters();  // [input, past_k, past_v]
    const auto orig_results = m->get_results();            // [output, present_k, present_v]

    CutRankModel cut;
    cut.kv_state = std::move(prepared.kv_state);

    // Stage 0 (attention): takes [input, past_k, past_v], outputs [o_proj_partial, present_k, present_v].
    {
        ov::OutputVector outs{reduces[0]->input_value(0)};
        for (size_t i = 1; i < orig_results.size(); ++i)
            outs.push_back(orig_results[i]->input_value(0));
        cut.stages.push_back(std::make_shared<ov::Model>(outs, all_params));
    }

    auto attn_reduced = std::make_shared<ov::op::v0::Parameter>(reduces[0]->get_output_element_type(0),
                                                                reduces[0]->get_output_partial_shape(0));
    reduces[0]->output(0).replace(attn_reduced->output(0));

    // Stage 1 (MLP): takes [input, attn_reduced], outputs [down_proj_partial].
    cut.stages.push_back(
        std::make_shared<ov::Model>(ov::OutputVector{reduces[1]->input_value(0)},
                                    ov::ParameterVector{all_params[0], attn_reduced}));

    auto mlp_reduced = std::make_shared<ov::op::v0::Parameter>(reduces[1]->get_output_element_type(0),
                                                               reduces[1]->get_output_partial_shape(0));
    reduces[1]->output(0).replace(mlp_reduced->output(0));

    // Stage 2 (final residual add): takes [input, attn_reduced, mlp_reduced], outputs [result].
    cut.stages.push_back(
        std::make_shared<ov::Model>(ov::OutputVector{orig_results[0]->input_value(0)},
                                    ov::ParameterVector{all_params[0], attn_reduced, mlp_reduced}));
    return cut;
}

ov::Tensor sum_tensors(const std::vector<ov::Tensor>& partials) {
    ov::Tensor total(partials[0].get_element_type(), partials[0].get_shape());
    auto* dst = total.data<float>();
    std::fill(dst, dst + total.get_size(), 0.0f);
    for (const auto& t : partials) {
        const auto* src = t.data<const float>();
        for (size_t i = 0; i < total.get_size(); ++i)
            dst[i] += src[i];
    }
    return total;
}

ov::Tensor evaluate_sharded_step(std::vector<CutRankModel>& ranks, const ov::Tensor& input) {
    // Stage 0: attention partial + per-rank KV cache update.
    std::vector<ov::Tensor> attn_partials(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) {
        ov::TensorVector ins{input};
        ins.insert(ins.end(), ranks[r].kv_state.begin(), ranks[r].kv_state.end());
        ov::TensorVector outs(1 + ranks[r].kv_state.size());
        EXPECT_TRUE(ranks[r].stages[0]->evaluate(outs, ins));
        attn_partials[r] = outs[0];
        for (size_t k = 0; k < ranks[r].kv_state.size(); ++k)
            ranks[r].kv_state[k] = outs[1 + k];
    }
    const auto attn_sum = sum_tensors(attn_partials);

    // Stage 1: MLP partial.
    std::vector<ov::Tensor> mlp_partials(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) {
        ov::TensorVector outs(1);
        EXPECT_TRUE(ranks[r].stages[1]->evaluate(outs, {input, attn_sum}));
        mlp_partials[r] = outs[0];
    }
    const auto mlp_sum = sum_tensors(mlp_partials);

    // Stage 2: residual output.
    ov::TensorVector final_out(1);
    EXPECT_TRUE(ranks[0].stages[2]->evaluate(final_out, {input, attn_sum, mlp_sum}));
    return final_out[0];
}

}  // namespace

// CPU-evaluated numerical equivalence (via ov::Model::evaluate, no plugins needed):
// reference stateful Gated Output Attention block vs summing all N rank shards across
// prefill + decode steps at N = 2 (kv_replicas = 1) and N = 4 (kv_replicas = 2).
TEST(TPRankPassesGatedAttentionTest, MatchesReferenceNumericallyOnCpu) {
    BlockConfig config;
    config.hidden = 64;
    config.num_heads = 16;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.intermediate = 128;
    config.group_size = 16;
    config.stateful = true;
    config.with_bias = true;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;

    for (const uint32_t world_size : {2u, 4u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto ref = make_transformer_block(config);
        const auto sharded_models = rank_models(ref, world_size);

        auto ref_eval = prepare_for_cpu_eval(ref);
        std::vector<CutRankModel> ranks;
        ranks.reserve(world_size);
        for (uint32_t r = 0; r < world_size; ++r)
            ranks.push_back(cut_at_all_reduces(sharded_models[r]));

        // Step 0: prefill (4 tokens), Step 1: decode (1 token) reusing stateful KV cache.
        for (const auto& [step, tokens] : std::vector<std::pair<int, size_t>>{{0, 4}, {1, 1}}) {
            SCOPED_TRACE("step " + std::to_string(step));
            const auto input = make_block_input(config, tokens, /*seed=*/11 + step);
            ov::TensorVector ref_in{input};
            ref_in.insert(ref_in.end(), ref_eval.kv_state.begin(), ref_eval.kv_state.end());
            ov::TensorVector ref_out(1 + ref_eval.kv_state.size());
            ASSERT_TRUE(ref_eval.model->evaluate(ref_out, ref_in));
            for (size_t k = 0; k < ref_eval.kv_state.size(); ++k)
                ref_eval.kv_state[k] = ref_out[1 + k];

            const auto actual = evaluate_sharded_step(ranks, input);
            ASSERT_EQ(actual.get_shape(), ref_out[0].get_shape());

            const auto* exp_data = ref_out[0].data<const float>();
            const auto* act_data = actual.data<const float>();
            for (size_t i = 0; i < ref_out[0].get_size(); ++i)
                EXPECT_NEAR(act_data[i], exp_data[i], 1e-3f) << "index " << i;
        }
    }
}


// Verifies per-rank 3D/4D constant shapes and single Combined MoE AllReduce placement across N = 2, 4, 8.
TEST(TPRankPassesMoETest, Shards3DAnd4DConstantsAndPlacesCombinedAllReduce) {
    MoEConfig config;
    config.hidden = 256;
    config.num_heads = 16;
    config.num_kv_heads = 2;
    config.head_dim = 16;
    config.num_experts = 8;
    config.top_k = 2;
    config.moe_intermediate = 1024;
    config.group_size = 128;
    config.weights_precision = ov::element::u4;
    config.shared_expert = true;
    config.shared_expert_gated = true;

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto model = make_tiled_3gemm_moe_block(config);
        const auto shards = rank_models(model, world_size);
        const size_t local_inter = config.moe_intermediate / world_size;
        const size_t local_groups = local_inter / static_cast<size_t>(config.group_size);
        const size_t h_groups = config.hidden / static_cast<size_t>(config.group_size);

        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto& shard = shards[rank];
            EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 2u);

            std::map<std::string, std::shared_ptr<ov::Node>> by_name;
            for (const auto& op : shard->get_ordered_ops())
                by_name[op->get_friendly_name()] = op;

            ASSERT_TRUE(by_name.count("moe_gate"));
            ASSERT_TRUE(by_name.count("moe_up"));
            ASSERT_TRUE(by_name.count("moe_down"));
            ASSERT_TRUE(by_name.count("moe_router"));
            ASSERT_TRUE(by_name.count("shared_gate"));
            ASSERT_TRUE(by_name.count("shared_up"));
            ASSERT_TRUE(by_name.count("shared_down"));
            ASSERT_TRUE(by_name.count("shared_expert_gate"));
            ASSERT_TRUE(by_name.count("moe_combine_add"));

            // Routed 3D MatMul weight input shapes: [E, inter/N, H] and [E, H, inter/N].
            EXPECT_EQ(by_name.at("moe_gate")->get_input_shape(1), (ov::Shape{8, local_inter, 256}));
            EXPECT_EQ(by_name.at("moe_up")->get_input_shape(1), (ov::Shape{8, local_inter, 256}));
            EXPECT_EQ(by_name.at("moe_down")->get_input_shape(1), (ov::Shape{8, 256, local_inter}));

            // Shared 2D MatMul weight input shapes: [inter/N, H] and [H, inter/N].
            EXPECT_EQ(by_name.at("shared_gate")->get_input_shape(1), (ov::Shape{local_inter, 256}));
            EXPECT_EQ(by_name.at("shared_up")->get_input_shape(1), (ov::Shape{local_inter, 256}));
            EXPECT_EQ(by_name.at("shared_down")->get_input_shape(1), (ov::Shape{256, local_inter}));

            // Replicated router & shared_expert_gate remain untouched.
            EXPECT_EQ(by_name.at("moe_router")->get_input_shape(1), (ov::Shape{8, 256}));
            EXPECT_EQ(by_name.at("shared_expert_gate")->get_input_shape(1), (ov::Shape{1, 256}));

            // Underlying 4D u4 constants inside routed down_mm are sliced along group axis: [E, H, local_groups, gs].
            bool found_routed_down_u4 = false;
            bool found_routed_gate_u4 = false;
            for (const auto& op : shard->get_ordered_ops()) {
                auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
                if (!c || c->get_element_type() != ov::element::u4)
                    continue;
                if (c->get_shape() == (ov::Shape{8, 256, local_groups, 128}))
                    found_routed_down_u4 = true;
                if (c->get_shape() == (ov::Shape{8, local_inter, h_groups, 128}))
                    found_routed_gate_u4 = true;
            }
            EXPECT_TRUE(found_routed_down_u4);
            EXPECT_TRUE(found_routed_gate_u4);

            // Combined MoE AllReduce sits directly on the output of moe_combine_add.
            const auto add_targets = by_name.at("moe_combine_add")->output(0).get_target_inputs();
            ASSERT_EQ(add_targets.size(), 1u);
            EXPECT_TRUE(ov::is_type<ov::op::internal::TPAllReduce>(add_targets.begin()->get_node()));
        }
    }
}

// CPU-evaluated numerical equivalence (via ov::Model::evaluate(), no plugins needed):
// unsharded tiled 3-GEMM MoE (+ gated shared expert, and routed-only variants) vs sum of N rank shards for N = 2, 4, 8.
TEST(TPRankPassesMoETest, MatchesReferenceNumericallyOnCpu) {
    struct Case {
        bool shared_expert;
        bool shared_expert_gated;
        bool keep_dims_squeeze;
        ov::element::Type weights_precision;
        int group_size;
    };
    const std::vector<Case> cases{
        {true, true, false, ov::element::u4, 16},
        {true, false, false, ov::element::f32, -1},
        {false, false, false, ov::element::u4, 16},
        {false, false, true, ov::element::f32, -1},
    };

    for (const auto& tc : cases) {
        MoEConfig config;
        config.hidden = 64;
        config.num_heads = 8;
        config.num_kv_heads = 2;
        config.head_dim = 8;
        config.num_experts = 6;
        config.top_k = 2;
        config.moe_intermediate = 128;
        config.group_size = tc.group_size;
        config.weights_precision = tc.weights_precision;
        config.shared_expert = tc.shared_expert;
        config.shared_expert_gated = tc.shared_expert_gated;
        config.keep_dims_squeeze = tc.keep_dims_squeeze;
        config.with_attention = true;

        auto ref = make_tiled_3gemm_moe_block(config);
        const auto input = make_block_input(ov::Shape{1, 4, config.hidden}, /*seed=*/23);

        auto ref_eval = prepare_for_cpu_eval(ref);
        ov::TensorVector ref_out(1);
        ASSERT_TRUE(ref_eval.model->evaluate(ref_out, {input}));

        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE("shared=" + std::to_string(tc.shared_expert) +
                         " gated=" + std::to_string(tc.shared_expert_gated) +
                         " squeeze=" + std::to_string(tc.keep_dims_squeeze) +
                         " prc=" + tc.weights_precision.to_string() + " world=" + std::to_string(world_size));
            const auto shards = rank_models(ref, world_size);

            std::vector<CutRankModel> ranks;
            ranks.reserve(world_size);
            for (uint32_t r = 0; r < world_size; ++r)
                ranks.push_back(cut_at_all_reduces(shards[r]));

            const auto actual = evaluate_sharded_step(ranks, input);
            ASSERT_EQ(actual.get_shape(), ref_out[0].get_shape());

            const auto* exp_data = ref_out[0].data<const float>();
            const auto* act_data = actual.data<const float>();
            for (size_t i = 0; i < ref_out[0].get_size(); ++i)
                EXPECT_NEAR(act_data[i], exp_data[i], 1e-3f) << "index " << i;
        }
    }
}

// Verifies that rank-0 sharded tiled 3-GEMM MoE + gated shared expert (with Combined MoE AllReduce
// placed after moe_combine_add) cleanly fuses through OpenVINO's MarkDequantization ->
// ConvertTiledMoeBlockToGatherMatmuls -> ConvertGatherMatmulToGatherMatmulCompressed -> MoeOpFusion
// into a single GEMM3_SWIGLU MOECompressed node feeding moe_combine_add -> TPAllReduce.
TEST(TPRankPassesMoETest, ShardedMoEFusesThroughConvertTiledAndMoeOpFusion) {
    MoEConfig config;
    config.hidden = 512;
    config.num_heads = 16;
    config.num_kv_heads = 2;
    config.head_dim = 32;
    config.num_experts = 16;
    config.top_k = 4;
    config.moe_intermediate = 1024;
    config.group_size = 128;
    config.weights_precision = ov::element::u4;
    config.activation_precision = ov::element::f16;
    config.shared_expert = true;
    config.shared_expert_gated = true;

    auto model = make_tiled_3gemm_moe_block(config);
    const auto shards = rank_models(model, /*world_size=*/4);
    auto rank0 = shards[0]->clone();

    const std::vector<ov::element::Type> wei_types{ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8};
    const std::vector<ov::element::Type> act_types{ov::element::f16, ov::element::f32};

    ov::pass::Manager pm;
    pm.register_pass<ov::pass::MarkDequantization>(wei_types, /*fold_subtract_const=*/false);
    pm.register_pass<ov::pass::ConvertTiledMoeBlockToGatherMatmuls>(wei_types, act_types);
    pm.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(act_types, wei_types);
    pm.register_pass<ov::pass::MoeOpFusion>();
    pm.run_passes(rank0);

    std::shared_ptr<ov::op::internal::MOECompressed> moe_op;
    size_t moe_count = 0;
    for (const auto& op : rank0->get_ordered_ops()) {
        if (auto m = ov::as_type_ptr<ov::op::internal::MOECompressed>(op)) {
            moe_op = m;
            ++moe_count;
        }
    }
    ASSERT_EQ(moe_count, 1u);
    EXPECT_EQ(moe_op->get_config().expert_type, ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU);
    EXPECT_EQ(moe_op->get_config().num_expert, 16u);
    EXPECT_EQ(moe_op->get_config().top_k, 4u);
    EXPECT_EQ(moe_op->get_config().hidden_size, 512u);
    EXPECT_EQ(moe_op->get_config().inter_size, 256u);  // 1024 / world_size(4)
    EXPECT_EQ(moe_op->get_config().group_size, 128u);

    // MOECompressed feeds directly into moe_combine_add, which feeds directly into TPAllReduce
    // (preserving FuseMOESharedExpert matching in intel_gpu).
    const auto moe_targets = moe_op->output(0).get_target_inputs();
    ASSERT_EQ(moe_targets.size(), 1u);
    auto* combine_add = moe_targets.begin()->get_node();
    ASSERT_TRUE(ov::is_type<ov::op::v1::Add>(combine_add));
    const auto add_targets = combine_add->output(0).get_target_inputs();
    ASSERT_EQ(add_targets.size(), 1u);
    EXPECT_TRUE(ov::is_type<ov::op::internal::TPAllReduce>(add_targets.begin()->get_node()));
}

// Shards the 4-layer Qwen3.5 hybrid MoE model across N = 2, 4, 8 in both stateful and paged+gather modes,
// verifying 5 TPAllReduce (1 gated attn + 4 Combined MoE AllReduce) + 1 TPGather = 6 collectives per rank
// and accurate per-rank weight accounting.
TEST(TPRankPassesQwen35HybridTest, ShardsAndInsertsCollectivesAcrossWorldSizes) {
    for (const bool paged : {false, true}) {
        Qwen35HybridConfig cfg;
        cfg.paged = paged;
        cfg.gather_before_lm_head = paged;
        auto base = make_qwen35_hybrid_block(cfg);

        size_t prev_rank_bytes = std::numeric_limits<size_t>::max();
        for (const uint32_t world_size : {2u, 4u, 8u}) {
            SCOPED_TRACE(std::string(paged ? "paged" : "stateful") + " world=" + std::to_string(world_size));
            auto analyzed = base->clone();
            const auto report = analyze(analyzed, world_size);
            ASSERT_EQ(report->attention_blocks, 1u);
            ASSERT_EQ(report->mlp_blocks, 4u);
            ASSERT_TRUE(report->lm_head);
            ASSERT_TRUE(report->unclaimed.empty());

            const auto weights = rank_weights(*analyzed, world_size);
            EXPECT_GT(weights.split, 0u);
            EXPECT_GT(weights.replicated, 0u);
            ASSERT_EQ(weights.per_rank.size(), world_size);
            EXPECT_LT(weights.per_rank[0], prev_rank_bytes);
            prev_rank_bytes = weights.per_rank[0];

            for (uint32_t rank = 0; rank < world_size; ++rank) {
                const auto shard = rank_model(analyzed, rank, world_size);
                EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPAllReduce::get_type_info_static()), 5u);
                EXPECT_EQ(count_ops_of_type(shard, ov::op::internal::TPGather::get_type_info_static()), 1u);
            }
        }
    }
}

// Verifies all 4 tiled 3-GEMM MoE layers of the rank-0 sharded 4-layer Qwen3.5 hybrid model
// (N=4, inter=1024 -> 256, u4 group_size=128) fuse cleanly into 4 MOECompressed nodes feeding
// moe_combine_add -> TPAllReduce.
TEST(TPRankPassesQwen35HybridTest, AllFourMoELayersFuseIntoMOECompressed) {
    Qwen35HybridConfig cfg;
    cfg.paged = true;
    cfg.gather_before_lm_head = true;
    cfg.hidden = 256;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.num_experts = 8;
    cfg.top_k = 2;
    cfg.moe_intermediate = 1024;
    cfg.group_size = 128;
    cfg.weights_precision = ov::element::u4;
    cfg.activation_precision = ov::element::f16;

    auto model = make_qwen35_hybrid_block(cfg);
    const auto shards = rank_models(model, /*world_size=*/4);
    auto rank0 = shards[0]->clone();

    const std::vector<ov::element::Type> wei_types{ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8};
    const std::vector<ov::element::Type> act_types{ov::element::f16, ov::element::f32};

    ov::pass::Manager pm;
    pm.register_pass<ov::pass::MarkDequantization>(wei_types, /*fold_subtract_const=*/false);
    pm.register_pass<ov::pass::ConvertTiledMoeBlockToGatherMatmuls>(wei_types, act_types);
    pm.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(act_types, wei_types);
    pm.register_pass<ov::pass::MoeOpFusion>();
    pm.run_passes(rank0);

    size_t moe_count = 0;
    for (const auto& op : rank0->get_ordered_ops()) {
        if (auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(op)) {
            ++moe_count;
            EXPECT_EQ(moe->get_config().expert_type, ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU);
            EXPECT_EQ(moe->get_config().num_expert, cfg.num_experts);
            EXPECT_EQ(moe->get_config().top_k, cfg.top_k);
            EXPECT_EQ(moe->get_config().hidden_size, cfg.hidden);
            EXPECT_EQ(moe->get_config().inter_size, cfg.moe_intermediate / 4);
            EXPECT_EQ(moe->get_config().group_size, static_cast<size_t>(cfg.group_size));

            const auto moe_targets = moe->output(0).get_target_inputs();
            ASSERT_EQ(moe_targets.size(), 1u);
            auto* combine_add = moe_targets.begin()->get_node();
            ASSERT_TRUE(ov::is_type<ov::op::v1::Add>(combine_add));
            const auto add_targets = combine_add->output(0).get_target_inputs();
            ASSERT_EQ(add_targets.size(), 1u);
            EXPECT_TRUE(ov::is_type<ov::op::internal::TPAllReduce>(add_targets.begin()->get_node()));
        }
    }
    EXPECT_EQ(moe_count, 4u);
}

}  // namespace ov::mp::tp::tests

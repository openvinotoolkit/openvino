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

}  // namespace ov::mp::tp::tests

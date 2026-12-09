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
#include "openvino/pass/manager.hpp"
#include "transformations/op_conversions/convert_convertlike.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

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

}  // namespace ov::mp::tp::tests

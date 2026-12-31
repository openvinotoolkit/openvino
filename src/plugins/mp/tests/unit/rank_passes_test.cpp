// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <numeric>
#include <ostream>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

using ov::op::internal::CollectiveAllReduce;
using ov::op::internal::CollectiveGather;
using ov::op::internal::ReduceOp;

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
        // The device plugin reads the KV head count from here; the cache sizing pass reads the value entry.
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
class TPRankPassesNibbleTest : public ::testing::TestWithParam<int64_t> {};

TEST_P(TPRankPassesNibbleTest, CutsPacked4BitElementsInsideAByte) {
    const int64_t axis = GetParam();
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

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPRankPassesNibbleTest,
                         ::testing::Values(0, 1),
                         [](const ::testing::TestParamInfo<int64_t>& info) {
                             return "axis" + std::to_string(info.param);
                         });

namespace {

/// A weight with the weightless-cache attribute, cut along `axis`, as read from the .bin in `read_as`.
struct WeightlessCut {
    std::string name;
    int64_t axis;
    ov::element::Type read_as;
    bool kept;
};

void PrintTo(const WeightlessCut& cut, std::ostream* os) {
    *os << cut.name;
}

class TPRankPassesWeightlessTest : public ::testing::TestWithParam<WeightlessCut> {};

}  // namespace

// The weightless cache reads a weight back from the model's .bin. A rank's view of a weight as the .bin holds it keeps
// the attribute, moved to the rank's bytes; a copy, or a weight converted since it was read, drops it.
TEST_P(TPRankPassesWeightlessTest, MovesTheCacheAttributeToTheBytesOfARanksView) {
    const ov::Shape shape{4, 6};
    constexpr size_t bin_offset = 1000;
    const auto& cut = GetParam();
    for (uint32_t rank = 0; rank < 2; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        const auto constant =
            ov::op::v0::Constant::create(ov::element::f32, shape, std::vector<float>(ov::shape_size(shape), 1.0f));
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(constant->get_byte_size(), bin_offset, cut.read_as);
        const std::vector<Segment> segments{{shape[cut.axis], 1}};
        set_shard(constant, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, cut.axis, segments, "test"));
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{constant}, ov::ParameterVector{});
        TPWeightShardingPass(rank, 2).run_on_model(model);

        const auto sliced =
            ov::as_type_ptr<ov::op::v0::Constant>(model->get_results()[0]->get_input_node_shared_ptr(0));
        ASSERT_NE(sliced, nullptr);
        const auto& rt_info = sliced->get_rt_info();
        const auto attribute = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
        ASSERT_EQ(attribute != rt_info.end(), cut.kept);
        if (!cut.kept)
            continue;
        const auto range = rank_ranges(segments, rank, 2).front();
        const size_t row_bytes = shape[1] * sizeof(float);
        EXPECT_EQ(
            sliced->get_data_ptr(),
            static_cast<const void*>(static_cast<const char*>(constant->get_data_ptr()) + range.offset * row_bytes));
        const auto& moved = attribute->second.as<ov::WeightlessCacheAttribute>();
        EXPECT_EQ(moved.bin_offset, bin_offset + range.offset * row_bytes);
        EXPECT_EQ(moved.original_size, range.length * row_bytes);
        EXPECT_EQ(moved.original_dtype, ov::element::f32);
    }
}

INSTANTIATE_TEST_SUITE_P(TPRankPasses,
                         TPRankPassesWeightlessTest,
                         ::testing::Values(WeightlessCut{"View", 0, ov::element::f32, true},
                                           WeightlessCut{"Copy", 1, ov::element::f32, false},
                                           WeightlessCut{"ConvertedView", 0, ov::element::f16, false}),
                         [](const ::testing::TestParamInfo<WeightlessCut>& info) {
                             return info.param.name;
                         });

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

/// x -> o_proj -> [CollectiveAllReduce] -> Add(bias) -> Result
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
        output = std::make_shared<CollectiveAllReduce>(matmul, 1, 2, 0, 5, ReduceOp::SUM);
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

// A dense MLP x -> up -> Swish -> down, found by its block pass and cut for rank 1 of 2: up keeps output
// features [4, 8), down the same input features, and its partial sum goes through a CollectiveAllReduce.
TEST_F(TPRankPassesReferenceTest, CutsADenseMlpForItsRank) {
    auto mlp =
        [](const std::shared_ptr<ov::Node>& up_weight, const std::shared_ptr<ov::Node>& down_weight, bool reduced) {
            auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 4});
            auto up = std::make_shared<ov::op::v0::MatMul>(x, up_weight, false, true);
            auto down =
                std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v4::Swish>(up), down_weight, false, true);
            std::shared_ptr<ov::Node> output = down;
            if (reduced)
                output = std::make_shared<CollectiveAllReduce>(down, 1, 2, 0, 0, ReduceOp::SUM);
            return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x});
        };
    const auto up_values = sequence(8 * 4);
    const auto down_values = sequence(4 * 8);
    model = mlp(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{8, 4}, up_values),
                ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 8}, down_values),
                false);
    manager.register_pass<TPDenseMLPBlock>(TPAnalyzerConfig{2, false}, std::make_shared<TPAnalysisReport>());
    manager.register_pass<TPWeightShardingPass>(1, 2);
    manager.register_pass<TPInsertCollectives>(1, 2);

    const std::vector<float> up_rows(up_values.begin() + 4 * 4, up_values.end());
    std::vector<float> down_columns(4 * 4);
    for (size_t row = 0; row < 4; ++row) {
        for (size_t column = 0; column < 4; ++column)
            down_columns[row * 4 + column] = down_values[row * 8 + 4 + column];
    }
    model_ref = mlp(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, up_rows),
                    ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 4}, down_columns),
                    true);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// x -> lm_head -> [CollectiveGather] -> Result: the Gather now produces the model output, under the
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
            output = std::make_shared<CollectiveGather>(matmul, 0, 2, 0, 7, -1);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x});
    };
    model = lm_head(true, false);
    manager.register_pass<TPInsertCollectives>(0, 2);
    model_ref = lm_head(false, true);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    enable_soft_names_comparison();
}

// A whole block through the analysis and the rank passes, against what its builder gives the rank: its
// share of every weight, shape constant and head count, and the collectives that join the shares.
namespace {

struct BlockCase {
    enum class Kind { SDPA, LM_HEAD, PAGED };

    std::string name;
    BlockConfig config;
    Kind kind = Kind::SDPA;
    bool shard_lm_head = true;

    std::shared_ptr<ov::Model> build(const RankView& view) const {
        switch (kind) {
        case Kind::LM_HEAD:
            return make_block_with_lm_head(config, 1536, view);
        case Kind::PAGED:
            return make_paged_attention_block(config, view);
        case Kind::SDPA:
            break;
        }
        return make_transformer_block(config, view);
    }
};

using Kind = BlockCase::Kind;

const std::vector<BlockCase> blocks{
    {"block", {}},
    {"lm_head", {}, Kind::LM_HEAD},
    {"lm_head_whole", {}, Kind::LM_HEAD, false},
    {"paged", {}, Kind::PAGED},
    {"dense_mlp", {.gated_mlp = false}},
    {"stateful", {.stateful = true}},
    {"bias", {.with_bias = true}},
    {"infer_heads", {.infer_heads = true}},
    {"untransposed", {.transpose_b = false}},
    {"fused_variadic_chunk", {.qkv = Fused::VARIADIC_SPLIT, .gate_up = Fused::SPLIT}},
    {"fused_variadic_variadic", {.qkv = Fused::VARIADIC_SPLIT, .gate_up = Fused::VARIADIC_SPLIT}},
    {"fused_slices_chunk", {.qkv = Fused::SLICES, .gate_up = Fused::SPLIT}},
    {"fused_slices_variadic", {.qkv = Fused::SLICES, .gate_up = Fused::VARIADIC_SPLIT}},
    {"fused_bias_stateful", {.with_bias = true, .stateful = true, .qkv = Fused::SLICES, .gate_up = Fused::SPLIT}},
    {"fused_one_kv_head", {.num_kv_heads = 1, .qkv = Fused::SLICES}},
    // Fewer KV heads than ranks: the ranks sharing a KV head each expand it to their part of its group.
    {"kv1", {.num_heads = 12, .num_kv_heads = 1, .stateful = true}},
    {"paged_kv1", {.num_heads = 12, .num_kv_heads = 1}, Kind::PAGED},
};

// Two KV heads, each shared by two of four ranks; three ranks cannot split them.
const std::vector<BlockCase> two_kv_head_blocks{
    {"kv2", {.num_heads = 12, .num_kv_heads = 2, .stateful = true}},
    {"paged_kv2", {.num_heads = 12, .num_kv_heads = 2}, Kind::PAGED},
};

/// A block, a world size and a rank of it.
using BlockRank = std::tuple<BlockCase, uint32_t, uint32_t>;

}  // namespace

class TPRankPassesBlockReferenceTest : public TransformationTestsF, public ::testing::WithParamInterface<BlockRank> {
public:
    TPRankPassesBlockReferenceTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const ::testing::TestParamInfo<BlockRank>& info) {
        const auto& [block, world_size, rank] = info.param;
        return block.name + "_world" + std::to_string(world_size) + "_rank" + std::to_string(rank);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [block, world_size, rank] = GetParam();
        model = block.build({});
        manager.register_pass<TPLayerAnalyzer>(TPAnalyzerConfig{world_size, block.shard_lm_head},
                                               std::make_shared<TPAnalysisReport>());
        manager.register_pass<TPWeightShardingPass>(rank, world_size);
        manager.register_pass<TPInsertCollectives>(rank, world_size);
        model_ref = block.build({rank, world_size, block.shard_lm_head});
        // The vocabulary Gather takes over the model output, under a name that contains the projection's.
        if (block.kind == Kind::LM_HEAD && block.shard_lm_head)
            enable_soft_names_comparison();
    }
};

TEST_P(TPRankPassesBlockReferenceTest, LeavesTheRankItsShareOfTheBlock) {}

INSTANTIATE_TEST_SUITE_P(TPRankPassesWorld2,
                         TPRankPassesBlockReferenceTest,
                         ::testing::Combine(::testing::ValuesIn(blocks),
                                            ::testing::Values(2u),
                                            ::testing::Values(0u, 1u)),
                         TPRankPassesBlockReferenceTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(TPRankPassesWorld3,
                         TPRankPassesBlockReferenceTest,
                         ::testing::Combine(::testing::ValuesIn(blocks),
                                            ::testing::Values(3u),
                                            ::testing::Values(0u, 1u, 2u)),
                         TPRankPassesBlockReferenceTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(TPRankPassesWorld4,
                         TPRankPassesBlockReferenceTest,
                         ::testing::Combine(::testing::ValuesIn(blocks),
                                            ::testing::Values(4u),
                                            ::testing::Values(0u, 1u, 2u, 3u)),
                         TPRankPassesBlockReferenceTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(TPRankPassesTwoKvHeadsWorld4,
                         TPRankPassesBlockReferenceTest,
                         ::testing::Combine(::testing::ValuesIn(two_kv_head_blocks),
                                            ::testing::Values(4u),
                                            ::testing::Values(0u, 1u, 2u, 3u)),
                         TPRankPassesBlockReferenceTest::getTestCaseName);

}  // namespace ov::mp::tp::tests

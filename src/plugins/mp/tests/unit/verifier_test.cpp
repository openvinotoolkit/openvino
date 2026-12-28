// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/verifier.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/ops.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::AllOf;
using ::testing::HasSubstr;

constexpr size_t hidden = 16;
constexpr size_t heads = 4;
constexpr size_t head_dim = 8;
constexpr size_t features = heads * head_dim;
const std::vector<Segment> by_head{{features, head_dim}};

std::shared_ptr<ov::op::v0::Parameter> input() {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
}

std::shared_ptr<ov::op::v0::Constant> weight(ov::Shape shape, int64_t axis) {
    auto w = ov::op::v0::Constant::create(ov::element::f32, shape, std::vector<float>(ov::shape_size(shape), 0.1f));
    if (axis >= 0)
        set_shard(w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, axis, by_head, "test"));
    return w;
}

/// x[1, S, hidden] -> [1, S, features], split over the features.
std::shared_ptr<ov::Node> column(const ov::Output<ov::Node>& x) {
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight({features, hidden}, 0), false, true);
    mm->set_friendly_name("column");
    set_role(mm, ProjectionRole(ShardStrategy::COLUMN_PARALLEL, Collective::NONE, 0, "test"));
    return mm;
}

/// [1, S, features] split -> [1, S, hidden]; `role` false leaves the Partial sum without a CollectiveAllReduce.
std::shared_ptr<ov::Node> row(const ov::Output<ov::Node>& x, bool role = true) {
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight({hidden, features}, 1), false, true);
    mm->set_friendly_name("row");
    if (role)
        set_role(mm, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
    return mm;
}

std::shared_ptr<ov::op::v0::Constant> shape(std::vector<int64_t> values, std::vector<size_t> annotated = {}) {
    auto c = ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
    if (!annotated.empty()) {
        ShardAnnotation a(
            ShardStrategy::COLUMN_PARALLEL,
            -1,
            annotated.size() && values[annotated[0]] == heads ? std::vector<Segment>{{heads, 1}} : by_head,
            "test");
        a.elements = annotated;
        set_shard(c, a);
    }
    return c;
}

void verify(const ov::OutputVector& results, const ov::ParameterVector& parameters, const ov::SinkVector& sinks = {}) {
    auto model = std::make_shared<ov::Model>(results, sinks, parameters);
    TPShardingVerifier(2).run_on_model(model);
}

/// A paged-attention block whose PagedAttention takes a constant of `shape` as input `index`.
std::shared_ptr<ov::Model> paged_attention_with(size_t index, const ov::Shape& shape) {
    auto model = make_paged_attention_block(BlockConfig{});
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
            const std::vector<float> values(ov::shape_size(shape), 0.5f);
            op->input(index).replace_source_output(ov::op::v0::Constant::create(ov::element::f32, shape, values));
        }
    }
    return model;
}

/// A transformer block whose SDPA also takes a mask, a scale and an attention sink of `sink_shape`.
std::shared_ptr<ov::Model> sdpa_with_sink(const ov::Shape& sink_shape) {
    auto model = make_transformer_block(BlockConfig{});
    auto scalar = [](float value) {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {value});
    };
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(op)) {
            const std::vector<float> values(ov::shape_size(sink_shape), 0.5f);
            auto sink = ov::op::v0::Constant::create(ov::element::f32, sink_shape, values);
            ov::replace_node(sdpa,
                             std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa->input_value(0),
                                                                                      sdpa->input_value(1),
                                                                                      sdpa->input_value(2),
                                                                                      scalar(0.0f),
                                                                                      scalar(0.125f),
                                                                                      sink,
                                                                                      /*causal=*/true));
        }
    }
    return model;
}

}  // namespace

TEST(TPShardingVerifierTest, ProvesAColumnThenRowParallelPair) {
    auto x = input();
    OV_ASSERT_NO_THROW(verify({row(std::make_shared<ov::op::v4::Swish>(column(x)))}, {x}));
}

TEST(TPShardingVerifierTest, DumpsEverySplitOrAnnotatedNode) {
    auto x = input();
    auto act = std::make_shared<ov::op::v4::Swish>(column(x));
    act->set_friendly_name("act");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{row(act)}, ov::ParameterVector{x});
    std::ostringstream dump;
    TPShardingVerifier(2, &dump).run_on_model(model);

    const auto text = dump.str();
    EXPECT_THAT(text, HasSubstr("MatMul \"column\" [1,?,32]: Split(axis 2 r0:[0,16) r1:[16,32)) from Constant"));
    EXPECT_THAT(text, HasSubstr("\n    tp_role: COLUMN_PARALLEL NONE by test\n"));
    EXPECT_THAT(text, HasSubstr("Swish \"act\" [1,?,32]: Split(axis 2 r0:[0,16) r1:[16,32))"));
    // The row-parallel projection's Partial sum is Replicated past its CollectiveAllReduce.
    EXPECT_THAT(
        text,
        HasSubstr("MatMul \"row\" [1,?,16]: Replicated\n    tp_role: ROW_PARALLEL ALL_REDUCE group 0 id 0 by test\n"));
    EXPECT_THAT(text, HasSubstr("\n    tp_shard: COLUMN_PARALLEL axis 0 segments [32/8] by test\n"));
    // Parameter and Result.
    EXPECT_THAT(text, HasSubstr("# 2 other nodes are Replicated\n# Verified\n"));
}

TEST(TPShardingVerifierTest, DumpsTheStatesUpToAFailure) {
    auto x = input();
    auto act = std::make_shared<ov::op::v4::Swish>(row(column(x), /*role=*/false));
    act->set_friendly_name("act");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{act}, ov::ParameterVector{x});
    std::ostringstream dump;
    EXPECT_THROW(TPShardingVerifier(2, &dump).run_on_model(model), ov::Exception);

    const auto text = dump.str();
    EXPECT_THAT(text, HasSubstr("MatMul \"row\" [1,?,16]: Partial from MatMul \"row\""));
    EXPECT_THAT(text, HasSubstr("# Failed\n[MP][TP] Sharding verification failed at node \"act\" (Swish)"));
    EXPECT_THAT(text,
                HasSubstr("Input states:\n  0 [1,?,16]: Partial from MatMul \"row\", a contraction over a split axis"));
    EXPECT_THAT(text, ::testing::Not(HasSubstr("# Verified")));
}

TEST(TPShardingVerifierTest, ProvesAnnotatedHeadReshapes) {
    auto x = input();
    auto split_heads = std::make_shared<ov::op::v1::Reshape>(column(x), shape({0, 0, heads, head_dim}, {2}), true);
    auto act = std::make_shared<ov::op::v4::Swish>(split_heads);
    auto merge = std::make_shared<ov::op::v1::Reshape>(act, shape({0, 0, features}, {2}), true);
    OV_ASSERT_NO_THROW(verify({row(merge)}, {x}));
}

TEST(TPShardingVerifierTest, ProvesANormOverTheHeadDimension) {
    auto x = input();
    auto split_heads = std::make_shared<ov::op::v1::Reshape>(column(x), shape({0, 0, heads, head_dim}, {2}), true);
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(split_heads, axes, true);
    auto norm = std::make_shared<ov::op::v1::Divide>(split_heads, mean);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {head_dim}, std::vector<float>(head_dim, 1.f));
    auto scaled = std::make_shared<ov::op::v1::Multiply>(norm, scale);
    auto merge = std::make_shared<ov::op::v1::Reshape>(scaled, shape({0, 0, features}, {2}), true);
    OV_ASSERT_NO_THROW(verify({row(merge)}, {x}));
}

TEST(TPShardingVerifierTest, ProvesTheSizeOfAnotherAxis) {
    // The causal mask: ShapeOf of a split tensor, its sequence length.
    auto x = input();
    auto projected = column(x);
    auto sizes = std::make_shared<ov::op::v3::ShapeOf>(projected);
    auto index = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto length = std::make_shared<ov::op::v8::Gather>(sizes, index, axis);
    auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto one = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto positions = std::make_shared<ov::op::v4::Range>(zero, length, one, ov::element::i64);
    OV_ASSERT_NO_THROW(verify({row(projected), positions}, {x}));
}

// The analyzer runs the verifier: an export whose computed shape holds the global feature count
// in front of the O projection fails the compilation instead of producing wrong output.
TEST(TPShardingVerifierTest, FailsTheAnalysisOfAnUnadjustedComputedShape) {
    BlockConfig config;
    auto model = make_transformer_block(config);
    bool replaced = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v0::MatMul>(node) || !ov::is_type<ov::op::v1::Reshape>(node->get_input_node_ptr(0)))
            continue;
        auto reshape = node->get_input_node_shared_ptr(0);
        auto copied = ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 0});
        auto features = ov::op::v0::Constant::create(ov::element::i64,
                                                     {1},
                                                     {static_cast<int64_t>(config.num_heads * config.head_dim)});
        reshape->input(1).replace_source_output(
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{copied, features}, 0));
        replaced = true;
        break;
    }
    ASSERT_TRUE(replaced);
    model->validate_nodes_and_infer_types();
    const auto q_features = std::to_string(config.num_heads * config.head_dim);
    OV_EXPECT_THROW(analyze(model, 2),
                    ov::Exception,
                    AllOf(HasSubstr("Sharding verification failed"),
                          HasSubstr("holds " + q_features + " for the split output axis 2")));
}

// ALiBi slopes and attention sinks hold one value per head; they are not split with the heads yet.
TEST(TPShardingVerifierTest, RejectsPerHeadAttentionInputs) {
    const BlockConfig config;
    OV_ASSERT_NO_THROW(analyze(paged_attention_with(11, {0}), 2));
    OV_EXPECT_THROW(analyze(paged_attention_with(11, {config.num_heads}), 2),
                    ov::Exception,
                    HasSubstr("has ALiBi slopes, which tensor parallelism does not support yet"));
    OV_EXPECT_THROW(analyze(paged_attention_with(20, {1, config.num_heads, 1, 1}), 2),
                    ov::Exception,
                    HasSubstr("has attention sinks, which tensor parallelism does not support yet"));
}

// An SDPA sink is per head unless it broadcasts over the heads; every rank would read the first heads'.
TEST(TPShardingVerifierTest, RejectsAPerHeadSdpaSink) {
    const BlockConfig config;
    OV_ASSERT_NO_THROW(analyze(sdpa_with_sink({1, 1, 1, 1}), 2));
    OV_EXPECT_THROW(analyze(sdpa_with_sink({1, config.num_heads, 1, 1}), 2),
                    ov::Exception,
                    AllOf(HasSubstr("(ScaledDotProductAttention)"),
                          HasSubstr("the attention sink does not broadcast along the head axis")));
}

namespace {

/// A head size entry of the PagedAttention rt_info and the value it is given.
using HeadSize = std::pair<std::string, int64_t>;

class TPShardingVerifierHeadSizeTest : public ::testing::TestWithParam<HeadSize> {};

}  // namespace

// The head sizes come from the model file: a zero would divide by zero, a negative one wrap around.
TEST_P(TPShardingVerifierHeadSizeTest, RejectsAHeadSizeThatIsNotPositive) {
    const auto& [key, size] = GetParam();
    auto model = make_paged_attention_block(BlockConfig{});
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(op))
            op->get_rt_info()[key] = size;
    }
    OV_EXPECT_THROW(analyze(model, 2),
                    ov::Exception,
                    HasSubstr("the head size '" + key + "' must be positive, got " + std::to_string(size)));
}

INSTANTIATE_TEST_SUITE_P(TPShardingVerifier,
                         TPShardingVerifierHeadSizeTest,
                         ::testing::Values(HeadSize{"k_head_size", 0}, HeadSize{"v_head_size", -32}),
                         [](const ::testing::TestParamInfo<HeadSize>& info) {
                             return info.param.first + (info.param.second == 0 ? "_zero" : "_negative");
                         });

// Slice-8 takes empty start, stop and step and then copies its input, here a rank-dependent size vector.
TEST(TPShardingVerifierTest, ProvesASliceOverNoAxes) {
    auto x = input();
    auto projected = column(x);
    auto none = ov::op::v0::Constant::create(ov::element::i64, {0}, std::vector<int64_t>{});
    auto copy = std::make_shared<ov::op::v8::Slice>(std::make_shared<ov::op::v3::ShapeOf>(projected), none, none, none);
    copy->set_friendly_name("copy");
    auto index = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto length = std::make_shared<ov::op::v8::Gather>(copy, index, axis);
    auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto one = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto positions = std::make_shared<ov::op::v4::Range>(zero, length, one, ov::element::i64);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{row(projected), positions}, ov::ParameterVector{x});
    std::ostringstream dump;
    OV_ASSERT_NO_THROW(TPShardingVerifier(2, &dump).run_on_model(model));
    EXPECT_THAT(dump.str(), HasSubstr("Slice \"copy\" [3]: rank-dependent sizes at element 2 (r0:[0,16) r1:[16,32))"));
}

namespace {

/// The node the verifier is expected to refuse.
std::shared_ptr<ov::Node> refused(const std::shared_ptr<ov::Node>& node) {
    node->set_friendly_name("refused");
    return node;
}

std::shared_ptr<ov::op::v0::Constant> i64(const ov::Shape& shape, const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, shape, values);
}

/// Split along `axis` into two fused parts: the ranks hold other features than by_head gives them.
std::shared_ptr<ov::op::v0::Constant> fused_weight(const ov::Shape& shape, int64_t axis) {
    auto w = ov::op::v0::Constant::create(ov::element::f32, shape, std::vector<float>(ov::shape_size(shape), 0.1f));
    const std::vector<Segment> parts{{features / 2, head_dim}, {features / 2, head_dim}};
    set_shard(w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, axis, parts, "test"));
    return w;
}

/// A vector of ones split by_head.
std::shared_ptr<ov::op::v0::Constant> split_vector() {
    auto v = i64({features}, std::vector<int64_t>(features, 1));
    set_shard(v, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, by_head, "test"));
    return v;
}

std::shared_ptr<ov::Node> partial(const ov::Output<ov::Node>& x) {
    return row(column(x), /*role=*/false);
}

std::shared_ptr<ov::op::v0::Constant> whole_weight(ov::Shape shape) {
    return weight(std::move(shape), -1);
}

std::shared_ptr<ov::Model> model_of(const std::shared_ptr<ov::Node>& node, const ov::ParameterVector& parameters) {
    return std::make_shared<ov::Model>(ov::OutputVector{node}, parameters);
}

struct Refusal {
    std::string name;
    std::function<std::shared_ptr<ov::Model>()> build;
    std::string failure;  ///< "(op type): rule"
};

void PrintTo(const Refusal& refusal, std::ostream* os) {
    *os << refusal.name;
}

std::vector<Refusal> refusals() {
    using ov::op::v0::MatMul;
    return {
        {"PartialSumOutsideACollectiveAllReduce",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v4::Swish>(partial(x))), {x});
         },
         "(Swish): input 0 is a Partial sum, which may only enter a CollectiveAllReduce"},
        {"SplitModelOutput",
         [] {
             auto x = input();
             auto result = std::make_shared<ov::op::v0::Result>(column(x));
             refused(result);
             return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{x});
         },
         "(Result): a model output must be Replicated"},
        {"RowParallelRoleWithoutAPartialSum",
         [] {
             auto x = input();
             auto mm = refused(std::make_shared<MatMul>(x, whole_weight({hidden, hidden}), false, true));
             set_role(mm, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
             return model_of(mm, {x});
         },
         "(MatMul): a row-parallel projection must produce a Partial sum for its CollectiveAllReduce"},
        {"GlobalHeadCountInAShape",
         [] {
             auto x = input();
             auto split_heads =
                 refused(std::make_shared<ov::op::v1::Reshape>(column(x), shape({0, 0, heads, head_dim}), true));
             auto merge = std::make_shared<ov::op::v1::Reshape>(split_heads, shape({0, 0, features}, {2}), true);
             return model_of(row(merge), {x});
         },
         "(Reshape): the shape input holds 4 for the split output axis 2"},
        // [1, S, heads, head_dim] -> [1, S * heads, head_dim]: the split no longer is one axis.
        {"MergingTheSplitAxisBehindAnother",
         [] {
             auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, hidden});
             auto split_heads =
                 std::make_shared<ov::op::v1::Reshape>(column(x), shape({1, 3, heads, head_dim}, {2}), false);
             return model_of(
                 refused(std::make_shared<ov::op::v1::Reshape>(split_heads, shape({1, -1, head_dim}), false)),
                 {x});
         },
         "(Reshape): the split axis 2 does not map to one output axis"},
        {"ReductionOverTheSplitAxis",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v1::ReduceMean>(column(x), i64({1}, {-1}), true)), {x});
         },
         "(ReduceMean): a reduction over the split axis 2"},
        {"TheSizeOfTheSplitAxisAsData",
         [] {
             auto x = input();
             auto projected = column(x);
             auto width = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(projected),
                                                               i64({}, {2}),
                                                               i64({}, {0}));
             auto as_float = std::make_shared<ov::op::v0::Convert>(width, ov::element::f32);
             auto scaled = refused(std::make_shared<ov::op::v1::Multiply>(x, as_float));
             return std::make_shared<ov::Model>(ov::OutputVector{row(projected), scaled}, ov::ParameterVector{x});
         },
         "(Multiply): input 1 holds rank-dependent sizes, which may only enter a shape input"},
        {"OpWithoutARule",
         [] {
             auto x = input();
             auto top = refused(std::make_shared<ov::op::v11::TopK>(column(x), i64({}, {2}), 1, "max", "value"));
             return std::make_shared<ov::Model>(ov::OutputVector{top->output(0)}, ov::ParameterVector{x});
         },
         "(TopK): no sharding rule for this op type"},
        {"AssignThatWritesAnotherState",
         [] {
             auto info =
                 ov::op::util::VariableInfo{ov::PartialShape{1, heads, -1, head_dim}, ov::element::f32, "cache"};
             auto variable = std::make_shared<ov::op::util::Variable>(info);
             auto read = std::make_shared<ov::op::v6::ReadValue>(variable);
             set_shard(read, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 1, {{heads, 1}}, "test"));
             auto x =
                 std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, heads, -1, head_dim});
             auto assign = std::make_shared<ov::op::v6::Assign>(x, variable);
             refused(assign);
             // The cache length, read from the split cache.
             auto length = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(read),
                                                                i64({}, {2}),
                                                                i64({}, {0}));
             return std::make_shared<ov::Model>(ov::OutputVector{x, length},
                                                ov::SinkVector{assign},
                                                ov::ParameterVector{x});
         },
         "(Assign): what one inference writes must be what the next one reads"},
        // A fused gate_up_proj split with the global lengths would hand rank 0 only gate features and rank 1 only up
        // features.
        {"FusedSplitWithGlobalLengths",
         [] {
             BlockConfig config;
             config.gate_up = Fused::VARIADIC_SPLIT;
             auto model = make_transformer_block(config);
             analyze(model, 2);
             for (const auto& node : model->get_ordered_ops()) {
                 if (ov::is_type<ov::op::v1::VariadicSplit>(node)) {
                     refused(node);
                     node->get_input_node_ptr(2)->get_rt_info().erase(ShardAnnotation::get_type_info_static());
                 }
             }
             return model;
         },
         "(VariadicSplit): rank 0's part 0 is not its share of the global part"},
        // Slice-8 without an axes input cuts the first len(start) axes: unknown for a start of unknown length.
        {"SliceWhoseAxesAreUnknown",
         [] {
             auto x = input();
             auto bound = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
             auto slice = refused(std::make_shared<ov::op::v8::Slice>(column(x), bound, bound, bound));
             return model_of(row(slice), {x, bound});
         },
         "(Slice): the Slice start has no static length"},
        {"MatMulOverAVector",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<MatMul>(column(x), whole_weight({features}), false, false)), {x});
         },
         "(MatMul): no sharding rule for a MatMul over a vector"},
        {"MatMulOfAPartialSum",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<MatMul>(partial(x), whole_weight({hidden, hidden}), false, true)),
                             {x});
         },
         "(MatMul): a MatMul input is a Partial sum or rank-dependent sizes"},
        {"MatMulOfTwoSplitAxes",
         [] {
             auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, hidden});
             auto by_last = column(x);
             auto by_middle = std::make_shared<ov::op::v1::Transpose>(by_last, i64({3}, {0, 2, 1}));
             auto both = std::make_shared<ov::op::v1::Add>(by_last, by_middle);
             return model_of(refused(std::make_shared<MatMul>(both, whole_weight({hidden, features}), false, true)),
                             {x});
         },
         "(MatMul): a MatMul input is split along more than one axis"},
        {"MatMulOverDifferentlySplitContractions",
         [] {
             auto x = input();
             return model_of(
                 refused(std::make_shared<MatMul>(column(x), fused_weight({hidden, features}, 1), false, true)),
                 {x});
         },
         "(MatMul): the contraction axis is split differently in the two inputs"},
        {"MatMulOverASplitAgainstAWholeContraction",
         [] {
             auto x = input();
             return model_of(
                 refused(std::make_shared<MatMul>(column(x), whole_weight({hidden, features}), false, true)),
                 {x});
         },
         "(MatMul): no sharding rule for this combination of MatMul input states"},
        {"ConcatOfSizesAndADynamicVector",
         [] {
             auto x = input();
             auto lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
             auto sizes = std::make_shared<ov::op::v3::ShapeOf>(column(x));
             return model_of(refused(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{sizes, lengths}, 0)),
                             {x, lengths});
         },
         "(Concat): no sharding rule for concatenating rank-dependent sizes beyond static vectors"},
        {"ConcatOfSizesAndASplitVector",
         [] {
             auto x = input();
             auto sizes = std::make_shared<ov::op::v3::ShapeOf>(column(x));
             return model_of(refused(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{sizes, split_vector()}, 0)),
                             {x});
         },
         "(Concat): a shape vector is concatenated with a split tensor"},
        {"ConcatOfASplitAndAReplicatedTensor",
         [] {
             auto x = input();
             auto whole = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, features});
             return model_of(refused(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{column(x), whole}, 1)),
                             {x, whole});
         },
         "(Concat): input 1 is Replicated while another is Split"},
        {"ConcatAlongTheSplitAxis",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{column(x), column(x)}, 2)),
                             {x});
         },
         "(Concat): concatenation along the split axis"},
        {"ConcatOfDifferentlySplitInputs",
         [] {
             auto x = input();
             auto fused = std::make_shared<MatMul>(x, fused_weight({features, hidden}, 0), false, true);
             return model_of(refused(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{column(x), fused}, 1)), {x});
         },
         "(Concat): the inputs are split differently"},
        {"GatherBySplitIndices",
         [] {
             auto x = input();
             auto indices = std::make_shared<ov::op::v0::Convert>(column(x), ov::element::i32);
             auto table = whole_weight({64, hidden});
             return model_of(refused(std::make_shared<ov::op::v8::Gather>(table, indices, i64({}, {0}))), {x});
         },
         "(Gather): the Gather indices or axis are not Replicated"},
        {"GatherOfSizesByUnknownIndices",
         [] {
             auto x = input();
             auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});
             auto sizes = std::make_shared<ov::op::v3::ShapeOf>(column(x));
             return model_of(refused(std::make_shared<ov::op::v8::Gather>(sizes, indices, i64({}, {0}))), {x, indices});
         },
         "(Gather): rank-dependent sizes gathered by indices unknown at compile time"},
        {"GatherOfAPartialSum",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v8::Gather>(partial(x), i64({1}, {0}), i64({}, {1}))),
                             {x});
         },
         "(Gather): no sharding rule for gathering a Partial sum"},
        {"GatherAlongTheSplitAxis",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v8::Gather>(column(x), i64({2}, {0, 1}), i64({}, {2}))),
                             {x});
         },
         "(Gather): a Gather along the split axis"},
        {"GatherWithBatchDimensionsOverTheSplitAxis",
         [] {
             auto x = input();
             auto features_first = std::make_shared<ov::op::v1::Transpose>(column(x), i64({3}, {2, 1, 0}));
             auto indices = i64({features, 2}, std::vector<int64_t>(features * 2, 0));
             return model_of(
                 refused(std::make_shared<ov::op::v8::Gather>(features_first, indices, i64({}, {1}), /*batch_dims=*/1)),
                 {x});
         },
         "(Gather): a Gather with batch dimensions over the split axis"},
        {"BroadcastOfAnExplicitMode",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v3::Broadcast>(column(x),
                                                                             i64({3}, {1, 4, features}),
                                                                             i64({3}, {0, 1, 2}),
                                                                             ov::op::BroadcastType::EXPLICIT)),
                             {x});
         },
         "(Broadcast): no sharding rule for this broadcast mode"},
        {"BroadcastOfAPartialSum",
         [] {
             auto x = input();
             return model_of(refused(std::make_shared<ov::op::v3::Broadcast>(partial(x), i64({3}, {1, 1, hidden}))),
                             {x});
         },
         "(Broadcast): no sharding rule for broadcasting Partial"},
        {"BroadcastToASplitShape",
         [] {
             auto x = input();
             auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
             return model_of(refused(std::make_shared<ov::op::v3::Broadcast>(one, split_vector())), {x});
         },
         "(Broadcast): the target shape is neither Replicated nor a rank-dependent size vector"},
    };
}

class TPShardingVerifierRefusalTest : public ::testing::TestWithParam<Refusal> {};

}  // namespace

// Each refusal names the node it refuses and the rule.
TEST_P(TPShardingVerifierRefusalTest, NamesTheRefusedNodeAndTheRule) {
    const auto model = GetParam().build();
    OV_EXPECT_THROW(TPShardingVerifier(2).run_on_model(model),
                    ov::Exception,
                    HasSubstr("at node \"refused\" " + GetParam().failure));
}

INSTANTIATE_TEST_SUITE_P(TPShardingVerifier,
                         TPShardingVerifierRefusalTest,
                         ::testing::ValuesIn(refusals()),
                         [](const ::testing::TestParamInfo<Refusal>& info) {
                             return info.param.name;
                         });

}  // namespace ov::mp::tp::tests

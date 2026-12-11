// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/verifier.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/ops.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"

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

/// [1, S, features] split -> [1, S, hidden]; `role` false leaves the Partial sum without a TPAllReduce.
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

}  // namespace

TEST(TPShardingVerifierTest, ProvesAColumnThenRowParallelPair) {
    auto x = input();
    OV_ASSERT_NO_THROW(verify({row(std::make_shared<ov::op::v4::Swish>(column(x)))}, {x}));
}

TEST(TPShardingVerifierTest, RejectsAPartialSumOutsideATPAllReduce) {
    auto x = input();
    auto act = std::make_shared<ov::op::v4::Swish>(row(column(x), /*role=*/false));
    act->set_friendly_name("act");
    OV_EXPECT_THROW(verify({act}, {x}),
                    ov::Exception,
                    AllOf(HasSubstr("failed at node \"act\" (Swish)"),
                          HasSubstr("may only enter a TPAllReduce"),
                          HasSubstr("Partial from MatMul \"row\", a contraction over a split axis")));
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
    // The row-parallel projection's Partial sum is Replicated past its TPAllReduce.
    EXPECT_THAT(text, HasSubstr("MatMul \"row\" [1,?,16]: Replicated\n    tp_role: ROW_PARALLEL ALL_REDUCE group 0 id 0 by test\n"));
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
    EXPECT_THAT(text, ::testing::Not(HasSubstr("# Verified")));
}

TEST(TPShardingVerifierTest, RejectsASplitModelOutput) {
    auto x = input();
    OV_EXPECT_THROW(
        verify({column(x)}, {x}),
        ov::Exception,
        AllOf(HasSubstr("a model output must be Replicated"), HasSubstr("Split(axis 2 r0:[0,16) r1:[16,32))")));
}

TEST(TPShardingVerifierTest, RejectsARowParallelRoleWithoutAPartialSum) {
    auto x = input();
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight({hidden, hidden}, -1), false, true);
    set_role(mm, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
    OV_EXPECT_THROW(verify({mm}, {x}), ov::Exception, HasSubstr("must produce a Partial sum"));
}

TEST(TPShardingVerifierTest, ProvesAnnotatedHeadReshapes) {
    auto x = input();
    auto split_heads = std::make_shared<ov::op::v1::Reshape>(column(x), shape({0, 0, heads, head_dim}, {2}), true);
    auto act = std::make_shared<ov::op::v4::Swish>(split_heads);
    auto merge = std::make_shared<ov::op::v1::Reshape>(act, shape({0, 0, features}, {2}), true);
    OV_ASSERT_NO_THROW(verify({row(merge)}, {x}));
}

TEST(TPShardingVerifierTest, RejectsAGlobalHeadCountInAShape) {
    auto x = input();
    auto split_heads = std::make_shared<ov::op::v1::Reshape>(column(x), shape({0, 0, heads, head_dim}), true);
    split_heads->set_friendly_name("heads");
    auto merge = std::make_shared<ov::op::v1::Reshape>(split_heads, shape({0, 0, features}, {2}), true);
    OV_EXPECT_THROW(verify({row(merge)}, {x}),
                    ov::Exception,
                    AllOf(HasSubstr("\"heads\" (Reshape)"), HasSubstr("holds 4 for the split output axis 2")));
}

TEST(TPShardingVerifierTest, RejectsMergingTheSplitAxisBehindAnother) {
    // [1, S, heads, head_dim] -> [1, S * heads, head_dim]: the split no longer is one axis.
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, hidden});
    auto split_heads = std::make_shared<ov::op::v1::Reshape>(column(x), shape({1, 3, heads, head_dim}, {2}), false);
    auto merged = std::make_shared<ov::op::v1::Reshape>(split_heads, shape({1, -1, head_dim}), false);
    OV_EXPECT_THROW(verify({merged}, {x}), ov::Exception, HasSubstr("does not map to one output axis"));
}

TEST(TPShardingVerifierTest, RejectsAReductionOverTheSplitAxis) {
    auto x = input();
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(column(x), axes, true);
    OV_EXPECT_THROW(verify({mean}, {x}), ov::Exception, HasSubstr("a reduction over the split axis 2"));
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

TEST(TPShardingVerifierTest, RejectsTheSizeOfTheSplitAxisAsData) {
    auto x = input();
    auto projected = column(x);
    auto sizes = std::make_shared<ov::op::v3::ShapeOf>(projected);
    auto index = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto width = std::make_shared<ov::op::v8::Gather>(sizes, index, axis);
    auto as_float = std::make_shared<ov::op::v0::Convert>(width, ov::element::f32);
    auto scaled = std::make_shared<ov::op::v1::Multiply>(x, as_float);
    scaled->set_friendly_name("scaled");
    OV_EXPECT_THROW(verify({row(projected), scaled}, {x}),
                    ov::Exception,
                    AllOf(HasSubstr("\"scaled\" (Multiply)"), HasSubstr("rank-dependent sizes")));
}

TEST(TPShardingVerifierTest, RejectsAnOpWithoutARule) {
    auto x = input();
    auto k = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto top = std::make_shared<ov::op::v11::TopK>(column(x), k, 1, "max", "value");
    OV_EXPECT_THROW(verify({top->output(0)}, {x}), ov::Exception, HasSubstr("no sharding rule for this op type"));
}

TEST(TPShardingVerifierTest, RejectsAnAssignThatWritesAnotherState) {
    auto info = ov::op::util::VariableInfo{ov::PartialShape{1, heads, -1, head_dim}, ov::element::f32, "cache"};
    auto variable = std::make_shared<ov::op::util::Variable>(info);
    auto read = std::make_shared<ov::op::v6::ReadValue>(variable);
    set_shard(read, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 1, {{heads, 1}}, "test"));
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, heads, -1, head_dim});
    auto assign = std::make_shared<ov::op::v6::Assign>(x, variable);
    // The cache length, read from the split cache.
    auto sizes = std::make_shared<ov::op::v3::ShapeOf>(read);
    auto index = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto length = std::make_shared<ov::op::v8::Gather>(sizes, index, axis);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{x, length}, ov::SinkVector{assign}, ov::ParameterVector{x});
    OV_EXPECT_THROW(TPShardingVerifier(2).run_on_model(model),
                    ov::Exception,
                    HasSubstr("what one inference writes must be what the next one reads"));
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

// A fused gate_up_proj split with the global lengths would hand rank 0 only gate features and
// rank 1 only up features.
TEST(TPShardingVerifierTest, RejectsAFusedSplitWithGlobalLengths) {
    BlockConfig config;
    config.gate_up = Fused::VARIADIC_SPLIT;
    auto model = make_transformer_block(config);
    analyze(model, 2);
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v1::VariadicSplit>(node))
            node->get_input_node_ptr(2)->get_rt_info().erase(ShardAnnotation::get_type_info_static());
    }
    OV_EXPECT_THROW(TPShardingVerifier(2).run_on_model(model),
                    ov::Exception,
                    AllOf(HasSubstr("(VariadicSplit)"), HasSubstr("is not its share of the global part")));
}


// ---- From qwen35-mp-t02 ----

TEST(TPShardingVerifierTest, ProvesCombinedMoEPartialLinearityChain) {
    auto x = input();
    // Routed branch: Partial -> Reshape -> Multiply(Replicated) -> ReduceSum -> Partial
    auto routed_down = row(column(x), /*role=*/false);
    routed_down->set_friendly_name("routed_down");
    auto routed_reshaped =
        std::make_shared<ov::op::v1::Reshape>(routed_down, shape({1, 1, -1, static_cast<int64_t>(hidden)}), false);
    auto router_weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, 1});
    auto routed_weighted = std::make_shared<ov::op::v1::Multiply>(routed_reshaped, router_weights);
    auto reduce_axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto routed_sum = std::make_shared<ov::op::v1::ReduceSum>(routed_weighted, reduce_axes, false);

    // Shared branch: Partial -> Unsqueeze -> Squeeze -> Multiply(Replicated, Partial) -> Partial
    auto shared_down = row(column(x), /*role=*/false);
    shared_down->set_friendly_name("shared_down");
    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(shared_down, unsqueeze_axis);
    auto squeezed = std::make_shared<ov::op::v0::Squeeze>(unsqueezed, unsqueeze_axis);
    auto shared_gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto shared_gated = std::make_shared<ov::op::v1::Multiply>(shared_gate, squeezed);

    // Combined MoE Add with single TPAllReduce
    auto combined = std::make_shared<ov::op::v1::Add>(routed_sum, shared_gated);
    combined->set_friendly_name("moe_add");
    set_role(combined, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));

    auto model = std::make_shared<ov::Model>(ov::OutputVector{combined}, ov::ParameterVector{x, router_weights, shared_gate});
    std::ostringstream dump;
    OV_ASSERT_NO_THROW(TPShardingVerifier(2, &dump).run_on_model(model));

    const auto text = dump.str();
    EXPECT_THAT(text, HasSubstr("Reshape"));
    EXPECT_THAT(text, HasSubstr("Partial from MatMul \"routed_down\""));
    EXPECT_THAT(text, HasSubstr("Partial from MatMul \"shared_down\""));
    EXPECT_THAT(text, HasSubstr("Add \"moe_add\" [1,?,16]: Replicated\n    tp_role: ROW_PARALLEL ALL_REDUCE"));
    EXPECT_THAT(text, HasSubstr("# Verified\n"));
}

TEST(TPShardingVerifierTest, ProvesAllReduceDirectlyOnReduceSumAndSqueezeVariants) {
    auto x = input();
    auto partial = row(column(x), /*role=*/false);
    auto axis0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(partial, axis0);
    auto squeezed_v15 = std::make_shared<ov::op::v15::Squeeze>(unsqueezed, axis0);
    auto unsqueezed2 = std::make_shared<ov::op::v0::Unsqueeze>(squeezed_v15, axis0);
    // 1-input Squeeze removes all static size-1 axes.
    auto squeezed_1in = std::make_shared<ov::op::v0::Squeeze>(unsqueezed2);
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(squeezed_1in, shape({1, -1, static_cast<int64_t>(hidden)}), false);
    auto sum_axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto reduced = std::make_shared<ov::op::v1::ReduceSum>(reshaped, sum_axes, true);
    reduced->set_friendly_name("moe_reduce_sum");
    set_role(reduced, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
    OV_ASSERT_NO_THROW(verify({reduced}, {x}));
}

TEST(TPShardingVerifierTest, ProvesReplicatedRoleWithNoCollective) {
    auto x = input();
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight({hidden, hidden}, -1), false, true);
    mm->set_friendly_name("router");
    set_role(mm, ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, "test"));
    OV_ASSERT_NO_THROW(verify({mm}, {x}));
}

TEST(TPShardingVerifierTest, RejectsReplicatedRoleOnNonReplicatedOutput) {
    auto x = input();
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, weight({features, hidden}, 0), false, true);
    mm->set_friendly_name("bad_rep");
    set_role(mm, ProjectionRole(ShardStrategy::REPLICATED, Collective::NONE, 0, "test"));
    OV_EXPECT_THROW(verify({mm}, {x}),
                    ov::Exception,
                    AllOf(HasSubstr("\"bad_rep\" (MatMul)"), HasSubstr("a Replicated role must produce a Replicated output")));
}

TEST(TPShardingVerifierTest, RejectsAddOfPartialWithReplicatedOrSplit) {
    {
        auto x = input();
        auto add = std::make_shared<ov::op::v1::Add>(row(column(x), /*role=*/false), x);
        add->set_friendly_name("add_pr");
        set_role(add, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
        OV_EXPECT_THROW(verify({add}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"add_pr\" (Add)"), HasSubstr("requires both inputs to be Partial")));
    }
    {
        auto x = input();
        auto add = std::make_shared<ov::op::v1::Add>(x, row(column(x), /*role=*/false));
        add->set_friendly_name("add_rp");
        set_role(add, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
        OV_EXPECT_THROW(verify({add}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"add_rp\" (Add)"), HasSubstr("requires both inputs to be Partial")));
    }
    {
        auto x = input();
        auto split_w = ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, std::vector<float>(hidden * hidden, 0.1f));
        set_shard(split_w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{hidden, 1}}, "test"));
        auto split_mm = std::make_shared<ov::op::v0::MatMul>(x, split_w, false, true);
        auto add = std::make_shared<ov::op::v1::Add>(row(column(x), /*role=*/false), split_mm);
        add->set_friendly_name("add_ps");
        OV_EXPECT_THROW(verify({add}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"add_ps\" (Add)"), HasSubstr("requires both inputs to be Partial")));
    }
}

TEST(TPShardingVerifierTest, RejectsMultiplyOfPartialWithPartialOrSplit) {
    {
        auto x = input();
        auto mul = std::make_shared<ov::op::v1::Multiply>(row(column(x), /*role=*/false), row(column(x), /*role=*/false));
        mul->set_friendly_name("mul_pp");
        set_role(mul, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
        OV_EXPECT_THROW(verify({mul}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"mul_pp\" (Multiply)"), HasSubstr("requires the other input to be Replicated")));
    }
    {
        auto x = input();
        auto split_w = ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, std::vector<float>(hidden * hidden, 0.1f));
        set_shard(split_w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{hidden, 1}}, "test"));
        auto split_mm = std::make_shared<ov::op::v0::MatMul>(x, split_w, false, true);
        auto mul = std::make_shared<ov::op::v1::Multiply>(row(column(x), /*role=*/false), split_mm);
        mul->set_friendly_name("mul_ps");
        OV_EXPECT_THROW(verify({mul}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"mul_ps\" (Multiply)"), HasSubstr("requires the other input to be Replicated")));
    }
}

TEST(TPShardingVerifierTest, RejectsNonlinearElementwiseOpsOnPartial) {
    {
        auto x = input();
        auto sig = std::make_shared<ov::op::v0::Sigmoid>(row(column(x), /*role=*/false));
        sig->set_friendly_name("sig");
        OV_EXPECT_THROW(verify({sig}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"sig\" (Sigmoid)"), HasSubstr("may only enter a TPAllReduce")));
    }
    {
        auto x = input();
        auto denom = ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0f});
        auto div = std::make_shared<ov::op::v1::Divide>(row(column(x), /*role=*/false), denom);
        div->set_friendly_name("div");
        OV_EXPECT_THROW(verify({div}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"div\" (Divide)"), HasSubstr("may only enter a TPAllReduce")));
    }
}

TEST(TPShardingVerifierTest, RejectsNonLinearReductionsAndNonReplicatedReduceSumAxesOnPartial) {
    {
        auto x = input();
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto rmax = std::make_shared<ov::op::v1::ReduceMax>(row(column(x), /*role=*/false), axes, true);
        rmax->set_friendly_name("rmax");
        OV_EXPECT_THROW(verify({rmax}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"rmax\" (ReduceMax)"), HasSubstr("no sharding rule for reducing Partial")));
    }
    {
        auto x = input();
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto rmean = std::make_shared<ov::op::v1::ReduceMean>(row(column(x), /*role=*/false), axes, true);
        rmean->set_friendly_name("rmean");
        OV_EXPECT_THROW(verify({rmean}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"rmean\" (ReduceMean)"), HasSubstr("no sharding rule for reducing Partial")));
    }
    {
        auto x = input();
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        ShardAnnotation ann(ShardStrategy::COLUMN_PARALLEL, -1, {{heads, 1}}, "test");
        ann.elements = {0};
        set_shard(axes, ann);
        auto rsum = std::make_shared<ov::op::v1::ReduceSum>(row(column(x), /*role=*/false), axes, true);
        rsum->set_friendly_name("rsum_bad_axes");
        OV_EXPECT_THROW(verify({rsum}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"rsum_bad_axes\" (ReduceSum)"), HasSubstr("the reduction axes are not Replicated")));
    }
}

TEST(TPShardingVerifierTest, RejectsReshapeOrUnsqueezeOfPartialWithNonReplicatedShapeOrAxes) {
    {
        auto x = input();
        auto target_shape = shape({1, -1, static_cast<int64_t>(hidden)}, {2});
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(row(column(x), /*role=*/false), target_shape, false);
        reshaped->set_friendly_name("bad_partial_reshape");
        OV_EXPECT_THROW(verify({reshaped}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"bad_partial_reshape\" (Reshape)"),
                              HasSubstr("the target shape for a Partial sum must be Replicated")));
    }
    {
        auto x = input();
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        ShardAnnotation ann(ShardStrategy::COLUMN_PARALLEL, -1, {{heads, 1}}, "test");
        ann.elements = {0};
        set_shard(axes, ann);
        auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(row(column(x), /*role=*/false), axes);
        unsqueezed->set_friendly_name("bad_partial_unsqueeze");
        OV_EXPECT_THROW(verify({unsqueezed}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"bad_partial_unsqueeze\" (Unsqueeze)"),
                              HasSubstr("the axes input for a Partial sum must be Replicated")));
    }
}

TEST(TPShardingVerifierTest, RejectsAllReduceRoleOnReplicatedAddOrReduceSum) {
    {
        auto x = input();
        auto y = input();
        auto add = std::make_shared<ov::op::v1::Add>(x, y);
        add->set_friendly_name("rep_add");
        set_role(add, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
        OV_EXPECT_THROW(verify({add}, {x, y}),
                        ov::Exception,
                        AllOf(HasSubstr("\"rep_add\" (Add)"), HasSubstr("must produce a Partial sum")));
    }
    {
        auto x = input();
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto rsum = std::make_shared<ov::op::v1::ReduceSum>(x, axes, true);
        rsum->set_friendly_name("rep_rsum");
        set_role(rsum, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
        OV_EXPECT_THROW(verify({rsum}, {x}),
                        ov::Exception,
                        AllOf(HasSubstr("\"rep_rsum\" (ReduceSum)"), HasSubstr("must produce a Partial sum")));
    }
}

namespace {

struct LinearAttentionInputs {
    ov::ParameterVector params;
    ov::OutputVector meta;  // subsequence_begins, block_indices, block_indices_begins, processed_tokens, cache_interval
};

LinearAttentionInputs make_la_meta() {
    auto subseq = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{3});
    auto block_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{5});
    auto block_begins = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{3});
    auto processed = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2});
    auto interval = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2});
    return {{subseq, block_idx, block_begins, processed, interval}, {subseq, block_idx, block_begins, processed, interval}};
}

std::shared_ptr<ov::Node> make_sizes_i32_vec3(const ov::Output<ov::Node>& split_3d) {
    auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(split_3d);
    return std::make_shared<ov::op::v0::Convert>(shape_of, ov::element::i32);
}

}  // namespace

TEST(TPShardingVerifierTest, ProvesReplicatedLinearAttentionOps) {
    {
        auto la = make_la_meta();
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 16});
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, 4, 16, 8});
        auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto op = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
            ov::OutputVector{q, k, v, state, gate, beta, la.meta[0], la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        ov::ParameterVector params{q, k, v, state, gate, beta};
        params.insert(params.end(), la.params.begin(), la.params.end());
        OV_ASSERT_NO_THROW(verify({op}, params));
    }
    {
        auto la = make_la_meta();
        auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, hidden});
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, hidden, 4});
        auto w = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden, 1, 4});
        auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto op = std::make_shared<ov::op::internal::PagedCausalConv1D>(
            ov::OutputVector{embeds, state, w, b, la.meta[0], la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        ov::ParameterVector params{embeds, state, w, b};
        params.insert(params.end(), la.params.begin(), la.params.end());
        OV_ASSERT_NO_THROW(verify({op}, params));
    }
    {
        auto la = make_la_meta();
        auto A = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        auto dt = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto B = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 2, 8});
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto C = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 2, 8});
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, 4, 8, 8});
        auto op = std::make_shared<ov::op::internal::PagedSelectiveSSM>(
            ov::OutputVector{A, dt, B, x, C, state, la.meta[0], la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        ov::ParameterVector params{A, dt, B, x, C, state};
        params.insert(params.end(), la.params.begin(), la.params.end());
        OV_ASSERT_NO_THROW(verify({op}, params));
    }
}

TEST(TPShardingVerifierTest, RejectsNonReplicatedInputsToPagedGatedDeltaNet) {
    auto build = [](const ov::Output<ov::Node>& q_in,
                    const ov::Output<ov::Node>& subseq_override,
                    const ov::ParameterVector& extra_params) {
        auto la = make_la_meta();
        auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 16});
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, 4, 16, 8});
        auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto subseq = subseq_override.get_node() ? subseq_override : la.meta[0];
        auto op = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
            ov::OutputVector{q_in, k, v, state, gate, beta, subseq, la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        op->set_friendly_name("gdn");
        ov::ParameterVector params = extra_params;
        params.insert(params.end(), {k, v, state, gate, beta});
        if (!subseq_override.get_node())
            params.push_back(la.params[0]);
        params.insert(params.end(), la.params.begin() + 1, la.params.end());
        return std::make_pair(op, params);
    };

    // Split query
    {
        auto split_q = ov::op::v0::Constant::create(ov::element::f32, {10, 4, 8}, std::vector<float>(10 * 4 * 8, 0.1f));
        set_shard(split_q, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 1, {{4, 1}}, "test"));
        auto [op, params] = build(split_q, {}, {});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"gdn\" (PagedGatedDeltaNet)"),
                              HasSubstr("PagedGatedDeltaNet requires all inputs to be Replicated")));
    }
    // Partial query
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 20, hidden});
        auto partial = row(column(x), /*role=*/false);
        auto partial_q = std::make_shared<ov::op::v1::Reshape>(partial, shape({10, 4, 8}), false);
        auto [op, params] = build(partial_q, {}, {x});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"gdn\" (PagedGatedDeltaNet)"),
                              HasSubstr("PagedGatedDeltaNet requires all inputs to be Replicated")));
    }
    // SIZES metadata input
    {
        auto x = input();
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto [op, params] = build(q, make_sizes_i32_vec3(column(x)), {x, q});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"gdn\" (PagedGatedDeltaNet)"),
                              HasSubstr("PagedGatedDeltaNet requires all inputs to be Replicated")));
    }
}

TEST(TPShardingVerifierTest, RejectsNonReplicatedInputsToPagedCausalConv1D) {
    auto build = [](const ov::Output<ov::Node>& embeds_in,
                    const ov::Output<ov::Node>& subseq_override,
                    const ov::ParameterVector& extra_params) {
        auto la = make_la_meta();
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, hidden, 4});
        auto w = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden, 1, 4});
        auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto subseq = subseq_override.get_node() ? subseq_override : la.meta[0];
        auto op = std::make_shared<ov::op::internal::PagedCausalConv1D>(
            ov::OutputVector{embeds_in, state, w, b, subseq, la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        op->set_friendly_name("conv1d");
        ov::ParameterVector params = extra_params;
        params.insert(params.end(), {state, w, b});
        if (!subseq_override.get_node())
            params.push_back(la.params[0]);
        params.insert(params.end(), la.params.begin() + 1, la.params.end());
        return std::make_pair(op, params);
    };

    // Split embeds
    {
        auto split_e = ov::op::v0::Constant::create(ov::element::f32, {10, hidden}, std::vector<float>(10 * hidden, 0.1f));
        set_shard(split_e, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 1, {{hidden, 1}}, "test"));
        auto [op, params] = build(split_e, {}, {});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"conv1d\" (PagedCausalConv1D)"),
                              HasSubstr("PagedCausalConv1D requires all inputs to be Replicated")));
    }
    // Partial embeds
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 10, hidden});
        auto partial = row(column(x), /*role=*/false);
        auto partial_e = std::make_shared<ov::op::v1::Reshape>(partial, shape({10, static_cast<int64_t>(hidden)}), false);
        auto [op, params] = build(partial_e, {}, {x});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"conv1d\" (PagedCausalConv1D)"),
                              HasSubstr("PagedCausalConv1D requires all inputs to be Replicated")));
    }
    // SIZES metadata input
    {
        auto x = input();
        auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, hidden});
        auto [op, params] = build(embeds, make_sizes_i32_vec3(column(x)), {x, embeds});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"conv1d\" (PagedCausalConv1D)"),
                              HasSubstr("PagedCausalConv1D requires all inputs to be Replicated")));
    }
}

TEST(TPShardingVerifierTest, RejectsNonReplicatedInputsToPagedSelectiveSSM) {
    auto build = [](const ov::Output<ov::Node>& x_in,
                    const ov::Output<ov::Node>& subseq_override,
                    const ov::ParameterVector& extra_params) {
        auto la = make_la_meta();
        auto A = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        auto dt = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4});
        auto B = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 2, 8});
        auto C = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 2, 8});
        auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5, 4, 8, 8});
        auto subseq = subseq_override.get_node() ? subseq_override : la.meta[0];
        auto op = std::make_shared<ov::op::internal::PagedSelectiveSSM>(
            ov::OutputVector{A, dt, B, x_in, C, state, subseq, la.meta[1], la.meta[2], la.meta[3], la.meta[4]});
        op->set_friendly_name("ssm");
        ov::ParameterVector params = extra_params;
        params.insert(params.end(), {A, dt, B, C, state});
        if (!subseq_override.get_node())
            params.push_back(la.params[0]);
        params.insert(params.end(), la.params.begin() + 1, la.params.end());
        return std::make_pair(op, params);
    };

    // Split x
    {
        auto split_x = ov::op::v0::Constant::create(ov::element::f32, {10, 4, 8}, std::vector<float>(10 * 4 * 8, 0.1f));
        set_shard(split_x, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 1, {{4, 1}}, "test"));
        auto [op, params] = build(split_x, {}, {});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"ssm\" (PagedSelectiveSSM)"),
                              HasSubstr("PagedSelectiveSSM requires all inputs to be Replicated")));
    }
    // Partial x
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 20, hidden});
        auto partial = row(column(x), /*role=*/false);
        auto partial_x = std::make_shared<ov::op::v1::Reshape>(partial, shape({10, 4, 8}), false);
        auto [op, params] = build(partial_x, {}, {x});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"ssm\" (PagedSelectiveSSM)"),
                              HasSubstr("PagedSelectiveSSM requires all inputs to be Replicated")));
    }
    // SIZES metadata input
    {
        auto x = input();
        auto ssm_x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{10, 4, 8});
        auto [op, params] = build(ssm_x, make_sizes_i32_vec3(column(x)), {x, ssm_x});
        OV_EXPECT_THROW(verify({op}, params),
                        ov::Exception,
                        AllOf(HasSubstr("\"ssm\" (PagedSelectiveSSM)"),
                              HasSubstr("PagedSelectiveSSM requires all inputs to be Replicated")));
    }
}


// ---- From qwen35-mp-t03 ----
// Gated Output Attention: VariadicSplit on non-split axis 3 with ShapeOf-computed split lengths
// keeps both (Q, gate) split along the head axis, and Multiply(attn_out, Sigmoid(gate)) matches.
TEST(TPShardingVerifierTest, ProvesGatedOutputAttentionDynamicVariadicSplitAndMultiply) {
    BlockConfig config;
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

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world" + std::to_string(world_size));
        auto model = make_transformer_block(config);
        OV_ASSERT_NO_THROW(analyze(model, world_size));
    }
}

// If the gate flatten Reshape keeps the global feature count unannotated, the verifier refuses it.
TEST(TPShardingVerifierTest, RejectsUnannotatedGateReshape) {
    BlockConfig config;
    config.attn_output_gate = true;
    config.gate_split = GateSplit::VARIADIC_DYNAMIC;
    config.q_branch_reshape = true;
    config.qk_norm = true;

    auto model = make_transformer_block(config);
    analyze(model, 2);

    bool cleared = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == "gate_reshape") {
            node->get_input_node_ptr(1)->get_rt_info().erase(ShardAnnotation::get_type_info_static());
            cleared = true;
            break;
        }
    }
    ASSERT_TRUE(cleared);
    const auto o_features = std::to_string(config.num_heads * config.head_dim);
    OV_EXPECT_THROW(TPShardingVerifier(2).run_on_model(model),
                    ov::Exception,
                    AllOf(HasSubstr("Sharding verification failed"),
                          HasSubstr("\"gate_reshape\" (Reshape)"),
                          HasSubstr("holds " + o_features + " for the split output axis 2")));
}


// Dynamic [?, ?, H, D] split on axis 2 reshaped with Concat(Gather(ShapeOf(ref), {0, 1}), -1) -> [?, ?, ?]
// into a consumer (o_proj) that statically pins axis 2 to H*D (exact stateful Qwen3.5 attention output reshape).
TEST(TPShardingVerifierTest, ProvesInferredDynamicReshapeBeforeGatedOutput) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 1, 16});
    auto w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 1}, {1.0f});
    set_shard(w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{32, 1}}, "test"));
    auto split_x = std::make_shared<ov::op::v1::Multiply>(
        x,
        std::make_shared<ov::op::v1::Reshape>(
            w, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, 1, -1, 1}), false));

    // Separate Parameter for shape source so OpenVINO leaves out[2] dynamic (matching SDPA vs input_layernorm symbols).
    auto ref = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 64});
    auto bs = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(ref, ov::element::i64),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, 1}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    auto target = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{bs, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})},
        0);
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(split_x, target, false);
    ASSERT_TRUE(reshaped->get_output_partial_shape(0)[2].is_dynamic());

    auto out_w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{64, 512}, {0.1f});
    set_shard(out_w, ShardAnnotation(ShardStrategy::ROW_PARALLEL, 1, {{512, 16}}, "test"));
    auto out_mm = std::make_shared<ov::op::v0::MatMul>(reshaped, out_w, false, true);
    set_role(out_mm, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));

    auto model = std::make_shared<ov::Model>(ov::OutputVector{out_mm}, ov::ParameterVector{x, ref});
    OV_ASSERT_NO_THROW(TPShardingVerifier(4).run_on_model(model));
}

// Dynamic [B*S, 32, 16] split on axis 1 reshaped via an unrelated dynamic [B, -1] -> [?, ?]
// could fold a dynamic non-split dimension ahead of the split axis and must be rejected.
TEST(TPShardingVerifierTest, RejectsDynamicReshapeWithUnrelatedLeadingDynamicDim) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, 16});
    auto w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 1}, {1.0f});
    set_shard(w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{32, 1}}, "test"));
    auto split_x = std::make_shared<ov::op::v1::Multiply>(
        x,
        std::make_shared<ov::op::v1::Reshape>(
            w, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, 1}), false));

    auto unrelated = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 64});
    auto leading = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(unrelated, ov::element::i64),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    auto target = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{leading, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})},
        0);
    auto bad = std::make_shared<ov::op::v1::Reshape>(split_x, target, false);
    bad->set_friendly_name("bad_unrelated_leading");
    ASSERT_TRUE(bad->get_output_partial_shape(0)[1].is_dynamic());

    auto model = std::make_shared<ov::Model>(ov::OutputVector{bad}, ov::ParameterVector{x, unrelated});
    OV_EXPECT_THROW(TPShardingVerifier(4).run_on_model(model),
                    ov::Exception,
                    AllOf(HasSubstr("Sharding verification failed"), HasSubstr("\"bad_unrelated_leading\" (Reshape)")));
}

// Dynamic [?, ?, 32, 16] split on axis 2 flattened with {0, -1} -> [?, ?] over a non-unit dynamic dim 1
// must still be rejected by the verifier.
TEST(TPShardingVerifierTest, Rejects4DTo2DDynamicFlattenOverNonUnitAxis) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 1, 16});
    auto w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 1}, {1.0f});
    set_shard(w, ShardAnnotation(ShardStrategy::COLUMN_PARALLEL, 0, {{32, 1}}, "test"));
    auto split_x = std::make_shared<ov::op::v1::Multiply>(
        x,
        std::make_shared<ov::op::v1::Reshape>(
            w, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, 1, -1, 1}), false));
    auto bad = std::make_shared<ov::op::v1::Reshape>(
        split_x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1}), true);
    bad->set_friendly_name("bad_4d_to_2d");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{bad}, ov::ParameterVector{x});

    OV_EXPECT_THROW(TPShardingVerifier(4).run_on_model(model),
                    ov::Exception,
                    AllOf(HasSubstr("Sharding verification failed"), HasSubstr("\"bad_4d_to_2d\" (Reshape)")));
}

}  // namespace ov::mp::tp::tests

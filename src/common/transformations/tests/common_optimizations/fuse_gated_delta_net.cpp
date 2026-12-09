// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/fuse_gated_delta_net.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <queue>
#include <set>

#include "common_test_utils/ov_test_utils.hpp"
#include "gdn_test_models.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "transformations/convert_precision.hpp"

namespace ov::test {

using gdn::adjust_input_shape;
using gdn::build_looped_gdn;

std::shared_ptr<ov::Model> build_fused_gdn_ref(int32_t batch,
                                               int32_t seq_len,
                                               int32_t qk_head_num,
                                               int32_t v_head_num,
                                               int32_t qk_head_size,
                                               int32_t v_head_size,
                                               ov::element::Type dtype = ov::element::f32,
                                               std::vector<size_t> input_order = {0, 2, 1, 3}) {
    bool ordered = std::is_sorted(input_order.begin(), input_order.end());
    ov::PartialShape qk_shape{batch, qk_head_num, seq_len, qk_head_size};
    ov::PartialShape v_tensor_shape{batch, v_head_num, seq_len, v_head_size};
    ov::PartialShape gv_shape{batch, qk_head_num, seq_len};
    ov::PartialShape h_shape{batch, qk_head_num, qk_head_size, v_head_size};

    qk_shape = adjust_input_shape(qk_shape, input_order);
    v_tensor_shape = adjust_input_shape(v_tensor_shape, input_order);
    gv_shape = adjust_input_shape(gv_shape, input_order);

    auto q = std::make_shared<ov::op::v0::Parameter>(dtype, qk_shape);
    auto k = std::make_shared<ov::op::v0::Parameter>(dtype, qk_shape);
    auto v = std::make_shared<ov::op::v0::Parameter>(dtype, v_tensor_shape);
    auto h0 = std::make_shared<ov::op::v0::Parameter>(dtype, h_shape);
    auto g = std::make_shared<ov::op::v0::Parameter>(dtype, gv_shape);
    auto beta = std::make_shared<ov::op::v0::Parameter>(dtype, gv_shape);

    auto perm_bshd = ov::op::v0::Constant::create(
        ov::element::i64,
        {4},
        std::vector<size_t>{input_order[0], input_order[2], input_order[1], input_order[3]});
    auto perm_bsh = ov::op::v0::Constant::create(ov::element::i64,
                                                 {3},
                                                 std::vector<size_t>{input_order[0], input_order[2], input_order[1]});
    std::shared_ptr<ov::Node> q_in = q;
    std::shared_ptr<ov::Node> k_in = k;
    std::shared_ptr<ov::Node> v_in = v;
    std::shared_ptr<ov::Node> g_in = g;
    std::shared_ptr<ov::Node> beta_in = beta;
    if (ordered) {
        q_in = std::make_shared<ov::op::v1::Transpose>(q, perm_bshd);
        k_in = std::make_shared<ov::op::v1::Transpose>(k, perm_bshd);
        v_in = std::make_shared<ov::op::v1::Transpose>(v, perm_bshd);
        g_in = std::make_shared<ov::op::v1::Transpose>(g, perm_bsh);
        beta_in = std::make_shared<ov::op::v1::Transpose>(beta, perm_bsh);
    }

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(ov::OutputVector{q_in, k_in, v_in, h0, g_in, beta_in},
                                                                 true,
                                                                 1e-6F,
                                                                 1e-6F);

    ov::Output<ov::Node> gdn_core_output = gdn->output(0);
    if (ordered) {
        gdn_core_output = std::make_shared<ov::op::v1::Transpose>(gdn->output(0), perm_bshd);
    }

    auto final_shape = ov::op::v0::Constant::create(ov::element::i64, {2}, {-1, v_head_size});
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(gdn_core_output, final_shape, false);
    return std::make_shared<ov::Model>(ov::OutputVector{reshaped, gdn->output(1)},
                                       ov::ParameterVector{q, k, v, h0, g, beta});
}

TEST_F(TransformationTestsF, GatedDeltaNetFusion_BuildBHLSLoopedGDNMode) {
    disable_rt_info_check();
    disable_result_friendly_names_check();
    constexpr int32_t batch = -1;
    constexpr int32_t seq_len = -1;
    constexpr int32_t qk_head_num = 4;
    constexpr int32_t v_head_num = 4;
    constexpr int32_t qk_head_size = 8;
    constexpr int32_t v_head_size = 16;
    std::vector<size_t> input_order{0, 1, 2, 3};
    model = build_looped_gdn(batch,
                             seq_len,
                             qk_head_num,
                             v_head_num,
                             qk_head_size,
                             v_head_size,
                             ov::element::f32,
                             input_order);
    manager.register_pass<ov::pass::GatedDeltaNetFusion>();
    model_ref = build_fused_gdn_ref(batch,
                                    seq_len,
                                    qk_head_num,
                                    v_head_num,
                                    qk_head_size,
                                    v_head_size,
                                    ov::element::f32,
                                    input_order);
}

TEST_F(TransformationTestsF, GatedDeltaNetFusion_BuildBLHSLoopedGDNMode) {
    disable_rt_info_check();
    disable_result_friendly_names_check();
    constexpr int32_t batch = -1;
    constexpr int32_t seq_len = -1;
    constexpr int32_t qk_head_num = 4;
    constexpr int32_t v_head_num = 4;
    constexpr int32_t qk_head_size = 8;
    constexpr int32_t v_head_size = 16;
    std::vector<size_t> input_order{0, 2, 1, 3};
    model = build_looped_gdn(batch,
                             seq_len,
                             qk_head_num,
                             v_head_num,
                             qk_head_size,
                             v_head_size,
                             ov::element::f32,
                             input_order);
    manager.register_pass<ov::pass::GatedDeltaNetFusion>();
    model_ref = build_fused_gdn_ref(batch, seq_len, qk_head_num, v_head_num, qk_head_size, v_head_size);
}

TEST(TransformationTests, FuseGDNLoop_TransformationCallbackPreventsLoopFusion) {
    constexpr int32_t batch = -1;
    constexpr int32_t seq_len = -1;
    constexpr int32_t qk_head_num = 4;
    constexpr int32_t v_head_num = 4;
    constexpr int32_t qk_head_size = 8;
    constexpr int32_t v_head_size = 16;
    std::vector<size_t> input_order{0, 1, 2, 3};
    auto model = build_looped_gdn(batch,
                                  seq_len,
                                  qk_head_num,
                                  v_head_num,
                                  qk_head_size,
                                  v_head_size,
                                  ov::element::f32,
                                  input_order);

    ov::pass::Manager manager;
    auto callback = [](const std::shared_ptr<const ov::Node>& node) -> bool {
        return true;
    };
    manager.get_pass_config()->set_callback<ov::pass::FuseGDNLoop>(callback);
    manager.register_pass<ov::pass::FuseGDNLoop>();
    manager.run_passes(model);

    for (const auto& op : model->get_ordered_ops()) {
        ASSERT_FALSE(ov::is_type<ov::op::internal::GatedDeltaNet>(op))
            << "FuseGDNLoop should not apply when transformation_callback returns true";
    }
}

namespace {

std::shared_ptr<ov::Model> build_gdn_with_shared_qk_anchor(bool shared_anchor) {
    using ov::op::v0::Constant;
    using ov::op::v0::Parameter;
    using ov::op::v0::Squeeze;
    using ov::op::v0::Unsqueeze;
    using ov::op::v1::Reshape;
    using ov::op::v1::Split;
    using ov::op::v1::Transpose;
    using ov::op::v8::Gather;

    auto q_src = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto k_src = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto v_src = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});

    auto split_axis = Constant::create(ov::element::i64, {}, {1});
    auto q_split = std::make_shared<Split>(q_src, split_axis, 2);
    auto k_split = shared_anchor ? q_split : std::make_shared<Split>(k_src, split_axis, 2);
    auto v_split = shared_anchor ? q_split : std::make_shared<Split>(v_src, split_axis, 2);

    auto q_anchor = q_split->output(0);
    auto k_anchor = k_split->output(1);
    auto v_anchor = v_split->output(0);

    auto gather_idx = Constant::create(ov::element::i64, {2}, {0, 1});
    auto gather_axis = Constant::create(ov::element::i64, {}, {1});
    auto q_gather = std::make_shared<Gather>(q_anchor, gather_idx, gather_axis);
    auto k_gather = std::make_shared<Gather>(k_anchor, gather_idx, gather_axis);
    auto v_gather = std::make_shared<Gather>(v_anchor, gather_idx, gather_axis);

    auto q_shape = Constant::create(ov::element::i64, {4}, {1, 2, 4, 8});
    auto k_shape = Constant::create(ov::element::i64, {4}, {1, 2, 4, 8});
    auto v_shape = Constant::create(ov::element::i64, {4}, {1, 2, 4, 8});
    auto q_reshape = std::make_shared<Reshape>(q_gather, q_shape, false);
    auto k_reshape = std::make_shared<Reshape>(k_gather, k_shape, false);
    auto v_reshape = std::make_shared<Reshape>(v_gather, v_shape, false);

    auto perm = Constant::create(ov::element::i64, {4}, {0, 1, 2, 3});
    auto q_transpose = std::make_shared<Transpose>(q_reshape, perm);
    auto k_transpose = std::make_shared<Transpose>(k_reshape, perm);
    auto v_transpose = std::make_shared<Transpose>(v_reshape, perm);

    auto unsq_axis = Constant::create(ov::element::i32, {1}, {0});
    auto q_unsq = std::make_shared<Unsqueeze>(q_transpose, unsq_axis);
    auto k_unsq = std::make_shared<Unsqueeze>(k_transpose, unsq_axis);
    auto v_unsq = std::make_shared<Unsqueeze>(v_transpose, unsq_axis);

    auto sq_axis = Constant::create(ov::element::i32, {1}, {0});
    auto q = std::make_shared<Squeeze>(q_unsq, sq_axis);
    auto k = std::make_shared<Squeeze>(k_unsq, sq_axis);
    auto v = std::make_shared<Squeeze>(v_unsq, sq_axis);

    auto state = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
    auto gate = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4});
    auto beta = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4});

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    auto result0 = std::make_shared<ov::op::v0::Result>(gdn->output(0));
    auto result1 = std::make_shared<ov::op::v0::Result>(gdn->output(1));

    ov::ParameterVector params = {q_src, k_src, v_src, state, gate, beta};
    return std::make_shared<ov::Model>(ov::ResultVector{result0, result1}, params);
}

}  // namespace

TEST(TransformationTests, FuseGroupedQueryIntoGDN_Positive) {
    auto model = build_gdn_with_shared_qk_anchor(true);
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    manager.run_passes(model);

    auto gdn = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(
        model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(gdn, nullptr);

    auto q_input = gdn->input_value(0);
    auto k_input = gdn->input_value(1);
    auto v_input = gdn->input_value(2);

    // Find the anchor (Split) node for Q input
    // It may be wrapped in Reshape/Transpose/etc
    auto find_split_ancestor = [](const ov::Output<ov::Node>& output) -> std::shared_ptr<ov::Node> {
        auto node = output.get_node_shared_ptr();
        std::set<std::shared_ptr<ov::Node>> visited;
        std::queue<std::shared_ptr<ov::Node>> to_visit;
        to_visit.push(node);

        while (!to_visit.empty()) {
            auto current = to_visit.front();
            to_visit.pop();

            if (visited.count(current))
                continue;
            visited.insert(current);

            if (ov::is_type<ov::op::v1::Split>(current)) {
                return current;
            }

            // Continue searching upwards
            for (size_t i = 0; i < current->get_input_size(); ++i) {
                to_visit.push(current->input_value(i).get_node_shared_ptr());
            }
        }
        return nullptr;
    };

    auto q_split = find_split_ancestor(q_input);
    auto k_split = find_split_ancestor(k_input);
    auto v_split = find_split_ancestor(v_input);

    ASSERT_NE(q_split, nullptr);
    ASSERT_NE(k_split, nullptr);
    ASSERT_NE(v_split, nullptr);
    ASSERT_EQ(q_split, k_split);
    ASSERT_EQ(k_split, v_split);
}

TEST(TransformationTests, FuseGroupedQueryIntoGDN_NegativeDifferentAnchors) {
    auto model = build_gdn_with_shared_qk_anchor(false);
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    manager.run_passes(model);

    auto gdn = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(
        model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(gdn, nullptr);

    auto q_input_node = gdn->input_value(0).get_node_shared_ptr();
    auto k_input_node = gdn->input_value(1).get_node_shared_ptr();
    auto v_input_node = gdn->input_value(2).get_node_shared_ptr();

    if (ov::is_type<ov::op::v1::Reshape>(q_input_node)) {
        q_input_node = q_input_node->input_value(0).get_node_shared_ptr();
    }
    if (ov::is_type<ov::op::v1::Reshape>(k_input_node)) {
        k_input_node = k_input_node->input_value(0).get_node_shared_ptr();
    }
    if (ov::is_type<ov::op::v1::Reshape>(v_input_node)) {
        v_input_node = v_input_node->input_value(0).get_node_shared_ptr();
    }

    // With different anchors, transformation should not apply, so at least one should not be Split
    ASSERT_FALSE(ov::is_type<ov::op::v1::Split>(q_input_node) && q_input_node == k_input_node &&
                 k_input_node == v_input_node);
}

TEST_F(TransformationTestsF, GatedDeltaNetFusion_BuildBHLSLoopedGDNMode_F16) {
    disable_rt_info_check();
    disable_result_friendly_names_check();
    constexpr int32_t batch = -1;
    constexpr int32_t seq_len = -1;
    constexpr int32_t qk_head_num = 4;
    constexpr int32_t v_head_num = 4;
    constexpr int32_t qk_head_size = 8;
    constexpr int32_t v_head_size = 16;
    std::vector<size_t> input_order{0, 1, 2, 3};
    model = build_looped_gdn(batch,
                             seq_len,
                             qk_head_num,
                             v_head_num,
                             qk_head_size,
                             v_head_size,
                             ov::element::f16,
                             input_order);
    manager.register_pass<pass::ConvertPrecision>(ov::element::f32,
                                                  ov::element::f16,
                                                  type_to_fuse_map{},
                                                  true,
                                                  true,
                                                  false);
    manager.register_pass<ov::pass::GatedDeltaNetFusion>();
    model_ref = build_fused_gdn_ref(batch,
                                    seq_len,
                                    qk_head_num,
                                    v_head_num,
                                    qk_head_size,
                                    v_head_size,
                                    ov::element::f16,
                                    input_order);
}

TEST_F(TransformationTestsF, GatedDeltaNetFusion_BuildBLHSLoopedGDNMode_F16) {
    disable_rt_info_check();
    disable_result_friendly_names_check();
    constexpr int32_t batch = -1;
    constexpr int32_t seq_len = -1;
    constexpr int32_t qk_head_num = 4;
    constexpr int32_t v_head_num = 4;
    constexpr int32_t qk_head_size = 8;
    constexpr int32_t v_head_size = 16;
    std::vector<size_t> input_order{0, 2, 1, 3};
    model = build_looped_gdn(batch,
                             seq_len,
                             qk_head_num,
                             v_head_num,
                             qk_head_size,
                             v_head_size,
                             ov::element::f16,
                             input_order);
    manager.register_pass<pass::ConvertPrecision>(ov::element::f32,
                                                  ov::element::f16,
                                                  type_to_fuse_map{},
                                                  true,
                                                  true,
                                                  false);
    manager.register_pass<ov::pass::GatedDeltaNetFusion>();
    model_ref =
        build_fused_gdn_ref(batch, seq_len, qk_head_num, v_head_num, qk_head_size, v_head_size, ov::element::f16);
}

namespace {

std::shared_ptr<ov::op::v0::Constant> make_repeated_head_indices(size_t head_count, size_t repeats) {
    std::vector<int64_t> indices;
    indices.reserve(head_count * repeats);
    for (size_t rep = 0; rep < repeats; ++rep) {
        for (size_t head = 0; head < head_count; ++head) {
            indices.push_back(static_cast<int64_t>(head));
        }
    }
    return ov::op::v0::Constant::create(ov::element::i64, {indices.size()}, indices);
}

// Build a model where Q, K, V share one Split anchor, each connected via a single Transpose.
// After FuseGroupedQueryIntoGDN the Transposes are removed and GDN is directly fed from Split outputs.
std::shared_ptr<ov::Model> build_grouped_query_gdn_before() {
    // src: {1, 4, 4, 8} — Split along dim=1 (H) into 2 groups → outputs {1, 2, 4, 8}
    auto src = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});

    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto split = std::make_shared<ov::op::v1::Split>(src, split_axis, 2);
    // split->output(0) and split->output(1) are both {1, 2, 4, 8}

    auto identity_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 2, 3});
    auto q = std::make_shared<ov::op::v1::Transpose>(split->output(0), identity_perm);
    auto k = std::make_shared<ov::op::v1::Transpose>(split->output(1), identity_perm);
    auto v = std::make_shared<ov::op::v1::Transpose>(split->output(0), identity_perm);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src, state, gate, beta});
}

// Reference "after" model: GDN directly fed from Split outputs (Transposes removed).
// align_to_reference_shape: {1,2,4,8} compatible with {1,2,4,8} → no Reshape inserted.
std::shared_ptr<ov::Model> build_grouped_query_gdn_after() {
    auto src = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});

    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto split = std::make_shared<ov::op::v1::Split>(src, split_axis, 2);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(split->output(0),
                                                                 split->output(1),
                                                                 split->output(0),
                                                                 state,
                                                                 gate,
                                                                 beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src, state, gate, beta});
}

// Build a model where Q, K, V each come from their own Split → anchors differ → no transformation.
std::shared_ptr<ov::Model> build_grouped_query_gdn_different_anchors() {
    auto src_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto src_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto src_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 4});

    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto q_split = std::make_shared<ov::op::v1::Split>(src_q, split_axis, 2);
    auto k_split = std::make_shared<ov::op::v1::Split>(src_k, split_axis, 2);
    auto v_split = std::make_shared<ov::op::v1::Split>(src_v, split_axis, 2);

    auto identity_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 2, 3});
    auto q = std::make_shared<ov::op::v1::Transpose>(q_split->output(0), identity_perm);
    auto k = std::make_shared<ov::op::v1::Transpose>(k_split->output(0), identity_perm);
    auto v = std::make_shared<ov::op::v1::Transpose>(v_split->output(0), identity_perm);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src_q, src_k, src_v, state, gate, beta});
}

// Build a model where the shared Concat anchor is 3D, while GDN consumes a 4D tensor.
// This forces the grouped-query fusion path to rebuild the reshape into a 4D shape.
std::shared_ptr<ov::Model> build_grouped_query_gdn_rank3_before() {
    auto src0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8});
    auto src1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 2});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 2});

    auto src = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{src0, src1}, 2);

    auto reshape_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 4, 2, 8});
    auto q = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);
    auto k = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src0, src1, state, gate, beta});
}

std::shared_ptr<ov::Model> build_grouped_query_gdn_rank3_after() {
    auto src0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8});
    auto src1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 2});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 2});

    auto src = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{src0, src1}, 2);

    auto q_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 4, 2, 8}),
                                              false);
    auto k_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 4, 2, 8}),
                                              false);
    auto v_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 4, 2, 8}),
                                              false);

    auto q_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(q_ref);
    auto k_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(k_ref);
    auto v_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(v_ref);
    auto indices = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto updates = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto q_shape = std::make_shared<ov::op::v3::ScatterUpdate>(q_ref_shape, indices, updates, axis);
    auto k_shape = std::make_shared<ov::op::v3::ScatterUpdate>(k_ref_shape, indices, updates, axis);
    auto v_shape = std::make_shared<ov::op::v3::ScatterUpdate>(v_ref_shape, indices, updates, axis);

    auto q = std::make_shared<ov::op::v1::Reshape>(src, q_shape, false);
    auto k = std::make_shared<ov::op::v1::Reshape>(src, k_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(src, v_shape, false);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src0, src1, state, gate, beta});
}

// Same reshape regression, but with batch > 1 and dynamic sequence length.
std::shared_ptr<ov::Model> build_grouped_query_gdn_rank3_dynamic_before() {
    auto src0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto src1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 2, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 2});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 2});

    auto src = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{src0, src1}, 2);

    auto reshape_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {2, -1, 2, 8});
    auto q = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);
    auto k = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(src, reshape_shape, false);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src0, src1, state, gate, beta});
}

std::shared_ptr<ov::Model> build_grouped_query_gdn_rank3_dynamic_after() {
    auto src0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto src1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 2, 8, 8});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 2});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 2});

    auto src = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{src0, src1}, 2);

    auto q_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {2, -1, 2, 8}),
                                              false);
    auto k_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {2, -1, 2, 8}),
                                              false);
    auto v_ref =
        std::make_shared<ov::op::v1::Reshape>(src,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {2, -1, 2, 8}),
                                              false);

    auto q_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(q_ref);
    auto k_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(k_ref);
    auto v_ref_shape = std::make_shared<ov::op::v3::ShapeOf>(v_ref);
    auto indices = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto updates = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto q_shape = std::make_shared<ov::op::v3::ScatterUpdate>(q_ref_shape, indices, updates, axis);
    auto k_shape = std::make_shared<ov::op::v3::ScatterUpdate>(k_ref_shape, indices, updates, axis);
    auto v_shape = std::make_shared<ov::op::v3::ScatterUpdate>(v_ref_shape, indices, updates, axis);

    auto q = std::make_shared<ov::op::v1::Reshape>(src, q_shape, false);
    auto k = std::make_shared<ov::op::v1::Reshape>(src, k_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(src, v_shape, false);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src0, src1, state, gate, beta});
}

// Regression: grouped-query style Q/K expansion. Anchor Q/K tensors carry 2 heads,
// while the GDN reference inputs are expanded to V's 4 heads via Gather on the head dim.
std::shared_ptr<ov::Model> build_grouped_query_gdn_head_expansion_before() {
    auto src = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 4});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 4});

    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto split_lengths = ov::op::v0::Constant::create(ov::element::i64, {3}, {8, 8, 16});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(src, split_axis, split_lengths);

    auto q_base_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 2, 4});
    auto k_base_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 2, 4});
    auto v_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 4, 4});
    auto q_base = std::make_shared<ov::op::v1::Reshape>(split->output(0), q_base_shape, false);
    auto k_base = std::make_shared<ov::op::v1::Reshape>(split->output(1), k_base_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(split->output(2), v_shape, false);

    auto gather_idx = make_repeated_head_indices(2, 2);
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto q = std::make_shared<ov::op::v8::Gather>(q_base, gather_idx, gather_axis, 0);
    auto k = std::make_shared<ov::op::v8::Gather>(k_base, gather_idx, gather_axis, 0);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src, state, gate, beta});
}

std::shared_ptr<ov::Model> build_grouped_query_gdn_head_expansion_after() {
    auto src = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 32});
    auto state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 4, 4});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 4});

    auto split_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
    auto split_lengths = ov::op::v0::Constant::create(ov::element::i64, {3}, {8, 8, 16});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(src, split_axis, split_lengths);
    auto gather_idx = make_repeated_head_indices(2, 2);
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});

    auto q_ref = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v1::Reshape>(split->output(0),
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 2, 4}),
                                              false),
        gather_idx,
        gather_axis,
        0);
    auto k_ref = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v1::Reshape>(split->output(1),
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 2, 4}),
                                              false),
        gather_idx,
        gather_axis,
        0);
    auto v_ref =
        std::make_shared<ov::op::v1::Reshape>(split->output(2),
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 1, 4, 4}),
                                              false);

    auto indices = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});

    auto q_shape = std::make_shared<ov::op::v3::ScatterUpdate>(std::make_shared<ov::op::v3::ShapeOf>(q_ref),
                                                               indices,
                                                               ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
                                                               axis);
    auto k_shape = std::make_shared<ov::op::v3::ScatterUpdate>(std::make_shared<ov::op::v3::ShapeOf>(k_ref),
                                                               indices,
                                                               ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
                                                               axis);
    auto v_shape = std::make_shared<ov::op::v3::ScatterUpdate>(std::make_shared<ov::op::v3::ShapeOf>(v_ref),
                                                               indices,
                                                               ov::op::v0::Constant::create(ov::element::i64, {1}, {4}),
                                                               axis);

    auto q = std::make_shared<ov::op::v1::Reshape>(split->output(0), q_shape, false);
    auto k = std::make_shared<ov::op::v1::Reshape>(split->output(1), k_shape, false);
    auto v = std::make_shared<ov::op::v1::Reshape>(split->output(2), v_shape, false);

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q, k, v, state, gate, beta);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gdn->output(0)),
                                                        std::make_shared<ov::op::v0::Result>(gdn->output(1))},
                                       ov::ParameterVector{src, state, gate, beta});
}

}  // namespace

// Positive: all Q/K/V share one Split anchor via a Transpose each → transformation fuses them.
TEST_F(TransformationTestsF, FuseGroupedQueryIntoGDN_SharedAnchor_Applied) {
    model = build_grouped_query_gdn_before();
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    model_ref = build_grouped_query_gdn_after();
}

// Negative: Q, K, V each come from a distinct Split node → anchors mismatch → transformation skipped.
TEST_F(TransformationTestsF, FuseGroupedQueryIntoGDN_DifferentAnchors_NotApplied) {
    model = build_grouped_query_gdn_different_anchors();
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    model_ref = build_grouped_query_gdn_different_anchors();
}

TEST_F(TransformationTestsF, FuseGroupedQueryIntoGDN_ReshapeTo4D_Applied) {
    model = build_grouped_query_gdn_rank3_before();
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    model_ref = build_grouped_query_gdn_rank3_after();
}

TEST_F(TransformationTestsF, FuseGroupedQueryIntoGDN_ReshapeTo4D_DynamicSeqLen_Applied) {
    model = build_grouped_query_gdn_rank3_dynamic_before();
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    model_ref = build_grouped_query_gdn_rank3_dynamic_after();
}

TEST_F(TransformationTestsF, FuseGroupedQueryIntoGDN_HeadExpansion_Applied) {
    model = build_grouped_query_gdn_head_expansion_before();
    manager.register_pass<ov::pass::FuseGroupedQueryIntoGDN>();
    model_ref = build_grouped_query_gdn_head_expansion_after();
}

}  // namespace ov::test
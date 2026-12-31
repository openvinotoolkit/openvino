// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gated_delta_net.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/utils/utils.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

static OutputVector translate_gated_delta_net_ref(const NodeContext& context,
                                                  const Output<Node>& state,
                                                  const Output<Node>& kept_state);
static std::pair<Output<Node>, Output<Node>> gdn_scan(const NodeContext& context,
                                                      Output<Node> q,
                                                      Output<Node> k,
                                                      Output<Node> v,
                                                      Output<Node> g,
                                                      Output<Node> beta,
                                                      const Output<Node>& state,
                                                      bool mask_chunk,
                                                      const Output<Node>& replay_count = {});

namespace {

struct FeatureSlice {
    std::shared_ptr<ov::op::v1::Reshape> reshape;
    std::shared_ptr<ov::op::v8::Slice> slice;
    int64_t begin, end;
};

std::optional<FeatureSlice> match_feature_slice(const Output<Node>& value, const std::vector<int64_t>& target) {
    using ov::op::util::has_constant_value;
    const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(value.get_node_shared_ptr());
    if (!reshape || !reshape->get_special_zero() ||
        !has_constant_value<int64_t>(reshape->get_input_node_shared_ptr(1), target))
        return std::nullopt;
    const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(reshape->get_input_node_shared_ptr(0));
    if (!slice || slice->get_input_size() != 5 ||
        !has_constant_value<int64_t>(slice->get_input_node_shared_ptr(3), 1) ||
        !has_constant_value<int64_t>(slice->get_input_node_shared_ptr(4), 3))
        return std::nullopt;
    const auto begin = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(1));
    const auto end = ov::as_type_ptr<ov::op::v0::Constant>(slice->get_input_node_shared_ptr(2));
    if (!begin || !end || ov::shape_size(begin->get_shape()) != 1 || ov::shape_size(end->get_shape()) != 1)
        return std::nullopt;
    return FeatureSlice{reshape, slice, begin->cast_vector<int64_t>()[0], end->cast_vector<int64_t>()[0]};
}

}  // namespace

static Output<Node> join_adjacent_qk(const Output<Node>& q, const Output<Node>& k) {
    const auto shape = q.get_partial_shape();
    if (shape.rank() != 4 || !shape[2].is_static() || !shape[3].is_static() ||
        q.get_element_type() != k.get_element_type())
        return {};
    const auto heads = shape[2].get_length(), width = shape[3].get_length();
    const std::vector<int64_t> target{0, -1, heads, width};
    const auto qs = match_feature_slice(q, target);
    const auto ks = match_feature_slice(k, target);
    if (!qs || !ks || qs->slice->input_value(0) != ks->slice->input_value(0))
        return {};
    const auto source_shape = qs->slice->get_input_partial_shape(0);
    if (qs->begin < 0 || qs->end - qs->begin != heads * width || ks->begin != qs->end ||
        ks->end - ks->begin != heads * width || source_shape.rank() != 4 || source_shape[1] != 1 ||
        !source_shape[3].is_static() || ks->end > source_shape[3].get_length())
        return {};
    const auto slice = std::make_shared<ov::op::v8::Slice>(qs->slice->input_value(0),
                                                           qs->slice->input_value(1),
                                                           ks->slice->input_value(2),
                                                           qs->slice->input_value(3),
                                                           qs->slice->input_value(4));
    const auto joined = std::make_shared<ov::op::v1::Reshape>(
        slice,
        ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {0, -1, 2 * heads, width}),
        true);
    ov::copy_runtime_info({qs->slice, ks->slice, qs->reshape, ks->reshape}, {slice, joined});
    return joined;
}

// ggml_gated_delta_net_ext replay: inputs 6-9 are pend_k, pend_v, pend_gb and n_rep. Each sequence
// first runs its first n_rep pending tokens from the input state. Returns the replayed state in the
// ggml state layout.
static Output<Node> gdn_replay_state(const NodeContext& context, const Output<Node>& state) {
    const auto pend_shape = context.get_input_shape(6);  // [B, n_pend, H_k, S_k]
    FRONT_END_OP_CONVERSION_CHECK(pend_shape.rank() == 4 && pend_shape[1].is_static(),
                                  "GATED_DELTA_NET replay requires a static pending token count");
    const int64_t n_pend = pend_shape[1].get_length();
    const auto i64 = [](std::vector<int64_t> values) {
        return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
    };
    // pend_gb [B, 2 * n_pend, H_v, g0]: the gates of the pending tokens, then their betas in element 0.
    auto gb = context.get_input(8);
    Output<Node> g = std::make_shared<ov::op::v8::Slice>(gb, i64({0}), i64({n_pend}), i64({1}), i64({1}));
    Output<Node> beta =
        std::make_shared<ov::op::v8::Slice>(gb, i64({n_pend, 0}), i64({2 * n_pend, 1}), i64({1, 1}), i64({1, 3}));
    // The pending tokens produce no output, so the query is a placeholder.
    const auto& pend_k = context.get_input(6);
    return gdn_scan(context, pend_k, pend_k, context.get_input(7), g, beta, state, false, context.get_input(9)).second;
}

// GGML_OP_GATED_DELTA_NET (qwen3next linear-attention block). Emits the internal (non-opset) op
// ov::op::internal::GatedDeltaNet for the device's fused kernel; a model using it is not
// IR-serializable (see docs/runtime.md). The per-key-dimension gating case (kda) passes a rank-4
// gate [B, T, H_v, S_k] to the same op. The serializable Loop reference path below serves explicit
// decomposition and "force_ref".
static OutputVector translate_gated_delta_net_impl(const NodeContext& context, bool decompose) {
    num_inputs_check(context, 6, 10);
    const bool replay = context.get_input_size() == 10;
    FRONT_END_OP_CONVERSION_CHECK(replay || context.get_input_size() == 6,
                                  "GATED_DELTA_NET takes 6 inputs, or 10 with the pending-token replay");

    auto v_shape = context.get_input_shape(2);  // [B, T, H_v, S_v]
    auto q_shape = context.get_input_shape(0);  // [B, T, H_k, S_k]
    auto g_shape = context.get_input_shape(3);  // [B, T, H_v, 1 or S_v]

    const int64_t H_v = v_shape[2].get_length();
    const int64_t S_v = v_shape[3].get_length();
    const int64_t H_k = q_shape[2].get_length();
    const bool kda = (g_shape[3].get_length() == S_v);

    // ggml reserves K * S_v * n_seqs state rows for K per-token snapshots (K = 1 + n_rs_seq, > 1 only
    // for speculative-decode rollback), while both paths here pack exactly one S_v-row block. Reject
    // K > 1 rather than let the snapshot views read the wrong block.
    const int64_t snapshot_slots = context.get_attribute<int64_t>("gdn_state_slots", 1);
    FRONT_END_OP_CONVERSION_CHECK(snapshot_slots == 1,
                                  "GATED_DELTA_NET supports a single recurrent-state snapshot, got K = ",
                                  snapshot_slots);

    // Builder graphs take attention and the state as separate outputs, the state in the op's
    // [B, H_v, key_dim, value_dim] layout; ggml graphs pack both in ggml's state layout.
    const bool split_outputs = context.get_attribute<bool>("split_outputs", false);
    FRONT_END_OP_CONVERSION_CHECK(!replay || !split_outputs, "GATED_DELTA_NET replay requires the ggml output layout");
    FRONT_END_OP_CONVERSION_CHECK(!replay || !context.get_attribute<bool>("fuse_qk_l2norm", false),
                                  "GATED_DELTA_NET replay does not support fused q/k L2 normalization");

    // With replay, the new tokens start from the replayed state; "gdn_replay_keep" (ggml keep)
    // outputs that state instead of the final one.
    Output<Node> state = context.get_input(5);
    Output<Node> kept_state;
    if (replay) {
        state = gdn_replay_state(context, state);
        if (context.get_attribute<bool>("gdn_replay_keep", false))
            kept_state = state;
    }

    // The fused op takes a per-key gate only when its width is known to match the key head size; any
    // other kda gate takes the Loop path, which rejects unequal widths. "force_ref" lets tests exercise
    // the Loop path's multi-head packing against the ggml-CPU oracle for the scalar-gate and per-key
    // cases too.
    if (decompose || (kda && q_shape[3] != S_v) || context.get_attribute<bool>("force_ref", false)) {
        FRONT_END_OP_CONVERSION_CHECK(q_shape[3].is_dynamic() || q_shape[3] == S_v,
                                      "GATED_DELTA_NET Loop requires equal key and value widths");
        return translate_gated_delta_net_ref(context, state, kept_state);
    }

    auto q = context.get_input(0);
    auto k = context.get_input(1);
    auto v = context.get_input(2);
    auto g = context.get_input(3);
    auto beta = context.get_input(4);

    // ggml normalizes with x / max(||x||, eps); the op computes x / sqrt(||x||^2 + op_eps). With
    // op_eps = eps^2 both agree except near ||x|| == eps (at most sqrt(2) apart there). Fusing keeps
    // plugins from running the explicit normalization and its surrounding layout ops in f32. Fall
    // back to the explicit form when eps^2 is not a normal float. Builders that already normalize
    // with eps under the square root (qwen4exp) match the op exactly with op_eps = eps.
    const bool qk_l2norm = context.get_attribute<bool>("fuse_qk_l2norm", false);
    const float eps = context.get_attribute<float>("qk_l2_norm_eps", 1e-6f);
    const bool under_sqrt = context.get_attribute<bool>("qk_l2_norm_eps_under_sqrt", false);
    const float fused_eps = under_sqrt ? eps : eps * eps;
    const bool fuse_qk_l2norm = qk_l2norm && std::isnormal(fused_eps);
    // Paged conversion requires positive eps attributes even when the op does not normalize.
    const float op_l2_norm_eps = fuse_qk_l2norm ? fused_eps : 1e-6f;
    if (qk_l2norm && !fuse_qk_l2norm) {
        if (const auto joined = join_adjacent_qk(q, k); joined.get_node()) {
            const auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
            const auto normalized = std::make_shared<ov::op::v1::Split>(make_l2_norm(joined, eps), axis, 2);
            q = normalized->output(0);
            k = normalized->output(1);
        } else {
            q = make_l2_norm(q, eps);
            k = make_l2_norm(k, eps);
        }
    }

    // ggml maps GQA heads in tiled order, while the OV op maps repeated heads in grouped order:
    // tile Q/K along the head axis so their head count matches V. A builder that already stored
    // the V heads in grouped order sets "gqa_grouped" and needs no Tile.
    if (H_v != H_k && !context.get_attribute<bool>("gqa_grouped", false)) {
        const int64_t repeat = H_v / H_k;
        auto repeats = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, repeat, 1});
        q = std::make_shared<ov::op::v0::Tile>(q, repeats);
        k = std::make_shared<ov::op::v0::Tile>(k, repeats);
    }

    // ggml state layout (OV notation) is [B, H_v, value_dim, key_dim]; the op expects
    // [B, H_v, key_dim, value_dim].
    auto state_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 1, 3, 2});
    if (!split_outputs)
        state = std::make_shared<ov::op::v1::Transpose>(state, state_perm);

    // Gate/beta carry a trailing singleton in the scalar-gate case; the op takes them rank-3.
    auto sq_axis_3 = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    // A per-key gate (kda) stays rank-4 [B, T, H_v, S_k].
    if (!kda)
        g = std::make_shared<ov::op::v0::Squeeze>(g, sq_axis_3);
    beta = std::make_shared<ov::op::v0::Squeeze>(beta, sq_axis_3);

    if (context.has_input("chunk_valid_len")) {
        const auto& g_shape = g.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(
            g_shape.rank().is_static() && g_shape.rank().get_length() == (kda ? 4 : 3) && g_shape[1].is_static(),
            "GATED_DELTA_NET pad masking requires a static token dimension");
        const int64_t n_tokens = g_shape[1].get_length();
        std::vector<int64_t> positions(n_tokens);
        std::iota(positions.begin(), positions.end(), 0);
        auto valid = std::make_shared<ov::op::v1::Less>(
            ov::op::v0::Constant::create(ov::element::i64, {static_cast<size_t>(n_tokens)}, positions),
            context.get_input("chunk_valid_len"));
        const auto valid_f = std::make_shared<ov::op::v0::Convert>(valid, g.get_element_type());
        // [T] -> [1, T, 1] for beta and a scalar gate, [1, T, 1, 1] for a per-key gate.
        auto mask = std::make_shared<ov::op::v0::Unsqueeze>(
            valid_f,
            ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{0, 2}));
        ov::Output<ov::Node> g_mask = mask;
        if (kda) {
            g_mask = std::make_shared<ov::op::v0::Unsqueeze>(
                valid_f,
                ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 2, 3}));
        }
        g = std::make_shared<ov::op::v1::Multiply>(g, g_mask);
        beta = std::make_shared<ov::op::v1::Multiply>(beta, mask);
    }

    auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(q,
                                                                 k,
                                                                 v,
                                                                 state,
                                                                 g,
                                                                 beta,
                                                                 fuse_qk_l2norm,
                                                                 op_l2_norm_eps,
                                                                 op_l2_norm_eps);
    auto attn_4d = gdn->output(0);
    auto state_4d = gdn->output(1);  // [B, H_v, key_dim, value_dim]
    if (split_outputs) {
        rename_outputs_with_suffix({attn_4d}, context.get_name());
        return {attn_4d, state_4d};
    }

    // Transpose state back to ggml's [B, H_v, value_dim, key_dim] and pack [attn | state] flat,
    // matching the reference path.
    Output<Node> state_transposed = std::make_shared<ov::op::v1::Transpose>(state_4d, state_perm);
    if (kept_state.get_node())
        state_transposed = kept_state;
    auto flat_shape_1d = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto attn = std::make_shared<ov::op::v1::Reshape>(attn_4d, flat_shape_1d, false);
    auto new_state = std::make_shared<ov::op::v1::Reshape>(state_transposed, flat_shape_1d, false);
    auto packed = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{attn, new_state}, 0);
    // [1, 1, T*B + S_v*B, S_v*H_v] with the row axis dynamic via -1.
    auto out_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, -1, S_v * H_v});
    auto res = std::make_shared<ov::op::v1::Reshape>(packed, out_shape, false);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

OutputVector translate_gated_delta_net(const NodeContext& context) {
    return translate_gated_delta_net_impl(context, false);
}

OutputVector translate_gated_delta_net_loop(const NodeContext& context) {
    return translate_gated_delta_net_impl(context, true);
}

// Serializable reference path: a recurrent OV Loop scan over the sequence built from core ops,
// matching ggml's per-token gated delta update. Used for the kda case and as a portable fallback.
static OutputVector translate_gated_delta_net_ref(const NodeContext& context,
                                                  const Output<Node>& state,
                                                  const Output<Node>& kept_state) {
    const bool split = context.get_attribute<bool>("split_outputs", false);
    // The scan multiplies state by a key column. Builder states store keys on the penultimate axis.
    const auto transpose_state = [](const Output<Node>& value) {
        const auto order = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2});
        return std::make_shared<ov::op::v1::Transpose>(value, order);
    };
    auto [attention, final_state] = gdn_scan(context,
                                             context.get_input(0),
                                             context.get_input(1),
                                             context.get_input(2),
                                             context.get_input(3),
                                             context.get_input(4),
                                             split ? Output<Node>(transpose_state(state)) : state,
                                             true);
    if (split) {
        rename_outputs_with_suffix({attention}, context.get_name());
        return {attention, transpose_state(final_state)};
    }
    const auto S_v = context.get_input_shape(2)[3].get_length();
    const auto H_v = context.get_input_shape(2)[2].get_length();
    auto flat_shape_1d = ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{-1});
    auto attn_1d = std::make_shared<ov::op::v1::Reshape>(attention, flat_shape_1d, false);
    auto state_1d =
        std::make_shared<ov::op::v1::Reshape>(kept_state.get_node() ? kept_state : final_state, flat_shape_1d, false);
    auto packed = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{attn_1d, state_1d}, 0);
    // [1, 1, -1, S_v*H_v]: the row axis (T*B + S_v*B) is dynamic via -1.
    auto out_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, -1, S_v * H_v});
    auto res = std::make_shared<ov::op::v1::Reshape>(packed, out_shape, false);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

// One Loop scan of the gated delta rule over the token axis. Returns attention in [B, T, H_v, S_v]
// order and the final state in the ggml [B, H_v, value_dim, key_dim] layout.
static std::pair<Output<Node>, Output<Node>> gdn_scan(const NodeContext& context,
                                                      Output<Node> q,
                                                      Output<Node> k,
                                                      Output<Node> v,
                                                      Output<Node> g,
                                                      Output<Node> beta,
                                                      const Output<Node>& state,
                                                      bool mask_chunk,
                                                      const Output<Node>& replay_count) {
    auto v_shape = context.get_input_shape(2);  // [B, T, H_v, S_v]
    auto q_shape = context.get_input_shape(0);  // [B, T, H_k, S_k]
    auto g_shape = context.get_input_shape(3);  // [B, T, H_v, 1 or S_v]

    const int64_t B = v_shape[0].get_length();
    const int64_t H_v = v_shape[2].get_length();
    const int64_t S_v = v_shape[3].get_length();
    const int64_t H_k = q_shape[2].get_length();
    const bool kda = (g_shape[3].get_length() == S_v);

    const int64_t rq1 = H_v / H_k;  // GQA head repeat factor
    const float scale = 1.0f / std::sqrt((float)S_v);
    const bool gqa_grouped = context.get_attribute<bool>("gqa_grouped", false);

    // Loop binds its body parameters to the incoming types one at a time. Keep normalization,
    // masking and the entire recurrence in f32, then restore the fused op's two output types.
    const auto convert = [](const Output<Node>& value, const element::Type& type) -> Output<Node> {
        if (value.get_element_type() == type)
            return value;
        return std::make_shared<ov::op::v0::Convert>(value, type);
    };
    const auto attention_type = q.get_element_type();
    q = convert(q, element::f32);
    k = convert(k, element::f32);
    v = convert(v, element::f32);
    g = convert(g, element::f32);
    beta = convert(beta, element::f32);
    const auto initial_state = convert(state, element::f32);

    // The q/k L2 normalization when the builder asked the fused op to normalize them.
    if (context.get_attribute<bool>("fuse_qk_l2norm", false)) {
        const float eps = context.get_attribute<float>("qk_l2_norm_eps", 1e-6f);
        const bool under_sqrt = context.get_attribute<bool>("qk_l2_norm_eps_under_sqrt", false);
        q = under_sqrt ? make_l2_norm_eps_under_sqrt(q, eps) : make_l2_norm(q, eps);
        k = under_sqrt ? make_l2_norm_eps_under_sqrt(k, eps) : make_l2_norm(k, eps);
    }

    if (mask_chunk && context.has_input("chunk_valid_len")) {
        FRONT_END_OP_CONVERSION_CHECK(v_shape[1].is_static(),
                                      "GATED_DELTA_NET pad masking requires a static token dimension");
        const int64_t T = v_shape[1].get_length();
        std::vector<int64_t> positions(T);
        std::iota(positions.begin(), positions.end(), 0);
        auto valid = std::make_shared<ov::op::v1::Less>(
            ov::op::v0::Constant::create(ov::element::i64, {static_cast<size_t>(T)}, positions),
            context.get_input("chunk_valid_len"));
        auto mask = std::make_shared<ov::op::v1::Reshape>(
            std::make_shared<ov::op::v0::Convert>(valid, g.get_element_type()),
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, T, 1, 1}),
            false);
        g = std::make_shared<ov::op::v1::Multiply>(g, mask);
        beta = std::make_shared<ov::op::v1::Multiply>(beta, mask);
    }

    auto axis_0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto axis_1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axis_2 = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});

    // [B, T, H, S] -> [B, H, T, S]
    auto perm_0213 = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 1, 3});
    auto q_t = std::make_shared<ov::op::v1::Transpose>(q, perm_0213);
    auto k_t = std::make_shared<ov::op::v1::Transpose>(k, perm_0213);
    auto v_t = std::make_shared<ov::op::v1::Transpose>(v, perm_0213);
    auto g_t = std::make_shared<ov::op::v1::Transpose>(g, perm_0213);
    auto beta_t = std::make_shared<ov::op::v1::Transpose>(beta, perm_0213);

    // Broadcast Q/K heads to V heads (GQA) if needed.
    ov::Output<ov::Node> q_bh = q_t;
    ov::Output<ov::Node> k_bh = k_t;
    if (rq1 > 1) {
        auto q_unsq = std::make_shared<ov::op::v0::Unsqueeze>(q_t, axis_2);
        auto k_unsq = std::make_shared<ov::op::v0::Unsqueeze>(k_t, axis_2);
        auto bcast_shape = ov::op::v0::Constant::create(ov::element::i64, {5}, std::vector<int64_t>{1, 1, rq1, 1, 1});
        auto q_bcast =
            std::make_shared<ov::op::v3::Broadcast>(q_unsq, bcast_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto k_bcast =
            std::make_shared<ov::op::v3::Broadcast>(k_unsq, bcast_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto perm_5d = ov::op::v0::Constant::create(
            ov::element::i64,
            {5},
            gqa_grouped ? std::vector<int64_t>{0, 1, 2, 3, 4} : std::vector<int64_t>{0, 2, 1, 3, 4});
        auto q_transposed = std::make_shared<ov::op::v1::Transpose>(q_bcast, perm_5d);
        auto k_transposed = std::make_shared<ov::op::v1::Transpose>(k_bcast, perm_5d);
        // [B, H_v, T, S_v] with T dynamic (-1).
        auto new_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{B, H_v, -1, S_v});
        q_bh = std::make_shared<ov::op::v1::Reshape>(q_transposed, new_shape, false);
        k_bh = std::make_shared<ov::op::v1::Reshape>(k_transposed, new_shape, false);
    }

    // Merge batch and head: [B*H_v, T, last] with T dynamic (-1).
    auto merge_bh = [&](ov::Output<ov::Node> x, int64_t last_dim) {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{B * H_v, -1, last_dim});
        return std::make_shared<ov::op::v1::Reshape>(x, shape, false);
    };
    auto q_m = merge_bh(q_bh, S_v);
    auto k_m = merge_bh(k_bh, S_v);
    auto v_m = merge_bh(v_t, S_v);
    auto g_m = merge_bh(g_t, kda ? S_v : 1);
    auto beta_m = merge_bh(beta_t, 1);

    auto state_shape = ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{B * H_v, S_v, S_v});
    auto state_m = std::make_shared<ov::op::v1::Reshape>(initial_state, state_shape, false);
    Output<Node> replay_count_m;
    if (replay_count.get_node_shared_ptr()) {
        const auto replay_shape = replay_count.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(
            replay_shape.rank() == 1 && replay_shape[0].is_static() && replay_shape[0].get_length() == B,
            "GATED_DELTA_NET replay count must have one value per sequence");
        auto replay_matrix = std::make_shared<ov::op::v1::Reshape>(
            std::make_shared<ov::op::v0::Convert>(replay_count, ov::element::i64),
            ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{B, 1}),
            false);
        auto replay_by_head = std::make_shared<ov::op::v3::Broadcast>(
            replay_matrix,
            ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{B, H_v}),
            ov::op::BroadcastType::BIDIRECTIONAL);
        replay_count_m = std::make_shared<ov::op::v1::Reshape>(
            replay_by_head,
            ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{B * H_v}),
            false);
    }

    auto scale_const = ov::op::v0::Constant::create(ov::element::f32, {}, std::vector<float>{scale});

    // --- Loop body ---
    auto body_state = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_g = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto body_iter = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    std::shared_ptr<ov::op::v0::Parameter> body_replay_count;
    if (replay_count_m.get_node_shared_ptr()) {
        body_replay_count = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic());
    }

    auto body_cond_out = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, std::vector<bool>{true});

    auto q_t_cur = std::make_shared<ov::op::v8::Gather>(body_q, body_iter, axis_1);
    auto k_t_cur = std::make_shared<ov::op::v8::Gather>(body_k, body_iter, axis_1);
    auto v_t_cur = std::make_shared<ov::op::v8::Gather>(body_v, body_iter, axis_1);
    auto g_t_cur = std::make_shared<ov::op::v8::Gather>(body_g, body_iter, axis_1);
    auto b_t_cur = std::make_shared<ov::op::v8::Gather>(body_beta, body_iter, axis_1);

    auto q_cur = std::make_shared<ov::op::v0::Squeeze>(q_t_cur, axis_1);
    auto k_cur = std::make_shared<ov::op::v0::Squeeze>(k_t_cur, axis_1);
    auto v_cur = std::make_shared<ov::op::v0::Squeeze>(v_t_cur, axis_1);
    auto g_cur = std::make_shared<ov::op::v0::Squeeze>(g_t_cur, axis_1);
    auto b_cur = std::make_shared<ov::op::v0::Squeeze>(b_t_cur, axis_1);

    auto exp_g = std::make_shared<ov::op::v0::Exp>(g_cur);
    auto exp_g_unsq = std::make_shared<ov::op::v0::Unsqueeze>(exp_g, axis_1);
    auto state_decayed = std::make_shared<ov::op::v1::Multiply>(body_state, exp_g_unsq);

    auto k_col = std::make_shared<ov::op::v0::Unsqueeze>(k_cur, axis_2);
    auto sk = std::make_shared<ov::op::v0::MatMul>(state_decayed, k_col, false, false);
    auto sk_sq = std::make_shared<ov::op::v0::Squeeze>(sk, axis_2);
    auto v_minus_sk = std::make_shared<ov::op::v1::Subtract>(v_cur, sk_sq);
    auto delta = std::make_shared<ov::op::v1::Multiply>(v_minus_sk, b_cur);

    auto delta_col = std::make_shared<ov::op::v0::Unsqueeze>(delta, axis_2);
    auto k_row = std::make_shared<ov::op::v0::Unsqueeze>(k_cur, axis_1);
    auto outer_prod = std::make_shared<ov::op::v0::MatMul>(delta_col, k_row, false, false);
    auto state_updated = std::make_shared<ov::op::v1::Add>(state_decayed, outer_prod);
    Output<Node> state_next = state_updated;
    if (replay_count_m.get_node_shared_ptr()) {
        auto active = std::make_shared<ov::op::v1::Less>(body_iter, body_replay_count);
        auto active_2d = std::make_shared<ov::op::v0::Unsqueeze>(active, axis_1);
        auto active_3d = std::make_shared<ov::op::v0::Unsqueeze>(active_2d, axis_2);
        state_next = std::make_shared<ov::op::v1::Select>(active_3d, state_updated, body_state);
    }

    auto q_col = std::make_shared<ov::op::v0::Unsqueeze>(q_cur, axis_2);
    auto sq = std::make_shared<ov::op::v0::MatMul>(state_updated, q_col, false, false);
    auto sq_squeezed = std::make_shared<ov::op::v0::Squeeze>(sq, axis_2);
    auto attn_out = std::make_shared<ov::op::v1::Multiply>(sq_squeezed, scale_const);
    auto attn_out_unsq = std::make_shared<ov::op::v0::Unsqueeze>(attn_out, axis_1);

    ov::ParameterVector body_params{body_iter, body_state, body_q, body_k, body_v, body_g, body_beta};
    if (body_replay_count) {
        body_params.push_back(body_replay_count);
    }
    auto body = std::make_shared<ov::Model>(ov::OutputVector{body_cond_out, state_next, attn_out_unsq}, body_params);

    // Trip count = runtime token count T, read from q_m's dynamic token axis (axis 1) rather than the
    // convert-time constant, so the same compiled Loop runs any token count.
    auto qm_shape = std::make_shared<ov::op::v3::ShapeOf>(q_m, ov::element::i64);
    auto trip_count = std::make_shared<ov::op::v8::Gather>(qm_shape, axis_1, axis_0);
    auto exec_cond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, std::vector<bool>{true});

    auto loop = std::make_shared<ov::op::v5::Loop>(trip_count, exec_cond);
    loop->set_function(body);
    loop->set_special_body_ports(ov::op::v5::Loop::SpecialBodyPorts{0, 0});
    loop->set_merged_input(body_state, state_m, state_next);
    loop->set_invariant_input(body_q, q_m);
    loop->set_invariant_input(body_k, k_m);
    loop->set_invariant_input(body_v, v_m);
    loop->set_invariant_input(body_g, g_m);
    loop->set_invariant_input(body_beta, beta_m);
    if (body_replay_count) {
        loop->set_invariant_input(body_replay_count, replay_count_m);
    }

    auto final_state_out = loop->get_iter_value(state_next, -1);
    auto attn_concat_out = loop->get_concatenated_slices(attn_out_unsq, 0, 1, 1, -1, 1);

    // Restore the batch and head axes while preserving the runtime token count.
    auto attn_4d_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{B, H_v, -1, S_v});
    auto attn_4d = std::make_shared<ov::op::v1::Reshape>(attn_concat_out, attn_4d_shape, false);
    auto attn_perm = std::make_shared<ov::op::v1::Transpose>(attn_4d, perm_0213);

    auto state_4d_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{B, H_v, S_v, S_v});
    auto state_4d = std::make_shared<ov::op::v1::Reshape>(final_state_out, state_4d_shape, false);
    return {convert(attn_perm, attention_type), convert(state_4d, state.get_element_type())};
}

}  // namespace ov::frontend::gguf::op

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "helper_ops/gguf_constant.hpp"
#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "transformations/utils/utils.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

namespace {

std::shared_ptr<ov::op::v0::Constant> const_i64(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// GatherMatmul computes a wrong row when two slots of a token name the same expert, so a skipped (-1)
// slot cannot simply look up expert 0 while another slot of the row keeps it. A row with S skipped
// slots keeps at most K - S experts, so [0, K) holds at least S unused ones: the r-th skipped slot of
// a row looks up the r-th of them. The last axis of ids is the K slot axis.
ov::Output<ov::Node> distinct_ids_for_skipped_slots(const ov::Output<ov::Node>& ids) {
    using namespace ov::op;
    const auto type = ids.get_element_type();
    auto zero = v0::Constant::create(type, ov::Shape{}, {0});
    const auto& ps = ids.get_partial_shape();
    if (ps.rank().is_dynamic() || ps[ps.rank().get_length() - 1].is_dynamic()) {
        return std::make_shared<v1::Maximum>(ids, zero);
    }
    const int64_t n_used = ps[ps.rank().get_length() - 1].get_length();
    std::vector<int64_t> range(n_used);
    std::iota(range.begin(), range.end(), 0);
    auto experts = v0::Constant::create(type, ov::Shape{static_cast<size_t>(n_used)}, range);
    auto one = v0::Constant::create(type, ov::Shape{}, {1});
    auto last_axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});

    // free[.., e]: no slot of the row uses expert e, for e in [0, K)
    auto uses = std::make_shared<v1::Equal>(std::make_shared<v0::Unsqueeze>(ids, const_i64({-1})), experts);
    auto free = std::make_shared<v1::LogicalNot>(std::make_shared<v1::ReduceLogicalOr>(uses, const_i64({-2}), false));
    // 1-based rank of each free expert and of each skipped slot within its row
    auto free_rank = std::make_shared<v0::CumSum>(std::make_shared<v0::Convert>(free, type), last_axis);
    auto skip = std::make_shared<v1::Less>(ids, zero);
    auto skip_rank = std::make_shared<v1::Add>(
        std::make_shared<v0::CumSum>(std::make_shared<v0::Convert>(skip, type), last_axis, true),
        one);
    auto pick = std::make_shared<v1::LogicalAnd>(
        std::make_shared<v1::Equal>(std::make_shared<v0::Unsqueeze>(skip_rank, const_i64({-1})),
                                    std::make_shared<v0::Unsqueeze>(free_rank, const_i64({-2}))),
        std::make_shared<v0::Unsqueeze>(free, const_i64({-2})));
    auto picked = std::make_shared<v1::ReduceSum>(
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(pick, type), experts),
        const_i64({-1}),
        false);
    return std::make_shared<v1::Select>(skip, picked, ids);
}

// Weight scale of ggml_mul_mat_id_ext (src[3]): per-tensor, per-expert [n_expert] or per-channel per
// expert [n_out, n_expert] in GGML order, told apart by element count as the ggml CPU backend does.
// Each slot's scale is picked by its expert id. ids is [.., T, K]; result is [1, T, K, n_out].
ov::Output<ov::Node> apply_weight_scale(const ov::Output<ov::Node>& result,
                                        ov::Output<ov::Node> scale,
                                        const ov::Output<ov::Node>& ids,
                                        int64_t n_expert,
                                        int64_t n_out) {
    const auto& ps = scale.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(ps.is_static(), "Expected a static shape for the MUL_MAT_ID weight scale");
    const auto n_scale = static_cast<int64_t>(ov::shape_size(ps.to_shape()));
    if (scale.get_element_type() != result.get_element_type()) {
        scale = std::make_shared<ov::op::v0::Convert>(scale, result.get_element_type());
    }
    if (n_scale == 1) {
        return std::make_shared<ov::op::v1::Multiply>(
            result,
            std::make_shared<ov::op::v1::Reshape>(scale, const_i64({1}), false));
    }
    std::vector<int64_t> dims;
    if (n_scale == n_expert) {
        dims = {n_expert, 1};
    } else if (n_scale == n_expert * n_out) {
        dims = {n_expert, n_out};
    }
    FRONT_END_OP_CONVERSION_CHECK(!dims.empty(),
                                  "MUL_MAT_ID weight scale shape ",
                                  ps,
                                  " fits neither n_expert=",
                                  n_expert,
                                  " nor n_expert x n_out=",
                                  n_expert,
                                  "x",
                                  n_out);
    auto table = std::make_shared<ov::op::v1::Reshape>(scale, const_i64(dims), false);
    const auto ids_rank = static_cast<int>(ids.get_partial_shape().size());
    auto ids_2d = std::make_shared<ov::op::v1::Reshape>(
        ids,
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{const_i64({-1}), get_dimensions(ids, {ids_rank - 1})}, 0),
        false);
    auto picked = std::make_shared<ov::op::v8::Gather>(table, ids_2d, const_i64({0}));  // [T, K, n_out or 1]
    return std::make_shared<ov::op::v1::Multiply>(result,
                                                  std::make_shared<ov::op::v0::Unsqueeze>(picked, const_i64({0})));
}

ov::Output<ov::Node> slice_axis(const ov::Output<ov::Node>& input, int64_t axis, int64_t begin, int64_t end) {
    return std::make_shared<ov::op::v8::Slice>(input,
                                               const_i64({begin}),
                                               const_i64({end}),
                                               const_i64({1}),
                                               const_i64({axis}));
}

// Lay the 3D activations out as [n_token, n_used, k]: one row per (token, selected expert) pair,
// which is exactly the batch layout of the gathered expert weights, so the MatMul below needs no
// implicit batch broadcasting.
//
// ggml hands us the activations of a MUL_MAT_ID in one of three layouts, all three of which occur in
// a single MoE model:
//   [n_token, 1,       k]  the usual gate/up input -- a singleton expert axis to expand;
//   [n_token, n_used,  k]  the ffn_down input, whose expert axis is already expanded;
//   [1,       n_token, k]  the plain 2D form, with no expert axis at all, so the token count sits one
//                          axis over. It appears in the last layer, where the activations are first
//                          gathered down to the ubatch's output rows.
// Only the second may not be reshaped -- it already holds n_token * n_used * k elements, so folding it
// to one row per token would drop data. For the other two the Reshape below is what puts the token
// count in axis 0, and it is a no-op for the first, so the two need no telling apart. The second is
// recognized by its expert axis matching the ids' n_used, which holds on a static (NPU) graph too,
// where no axis is dynamic to give the layout away.
//
// Driving that Reshape from the *ids'* token count is also what makes an empty ubatch work: the
// output-row count is 0 for every non-final chunk of a chunked prefill (only the final chunk produces
// logits), and 0 tokens must stay 0 rows. Broadcasting an empty axis up to n_used is rejected by
// OpenVINO -- and meaningless, as there is nothing to replicate -- whereas here the empty count simply
// flows into the token axis and yields an empty result.
ov::Output<ov::Node> activations_per_expert(const ov::Output<ov::Node>& activations,
                                            const std::shared_ptr<ov::op::v3::ShapeOf>& activations_shape,
                                            const ov::Output<ov::Node>& ids,
                                            const std::shared_ptr<ov::op::v3::ShapeOf>& ids_shape) {
    const auto& acts_ps = activations.get_partial_shape();  // [n_token, 1 | n_used, k], or [1, n_token, k]
    const auto& ids_ps = ids.get_partial_shape();           // [n_token, n_used]
    // The expert-axis match alone is ambiguous: the plain 2D layout [1, n_token, k] also satisfies it
    // when n_token == n_used (the warmup graph). The token axis (1 vs n_token) disambiguates.
    const bool already_per_expert = acts_ps.rank().is_static() && acts_ps.rank().get_length() == 3 &&
                                    ids_ps.rank().is_static() && ids_ps.rank().get_length() == 2 &&
                                    acts_ps[1].is_static() && ids_ps[1].is_static() && ids_ps[1].get_length() > 1 &&
                                    acts_ps[1] == ids_ps[1] &&
                                    (acts_ps[0].is_dynamic() || ids_ps[0].is_dynamic() || acts_ps[0] == ids_ps[0]);

    ov::Output<ov::Node> rows = activations;
    if (!already_per_expert) {
        rows = std::make_shared<ov::op::v1::Reshape>(
            activations,
            std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{gather_dims(ids_shape, {0}), const_i64({1}), gather_dims(activations_shape, {2})},
                0),
            false);
    }
    auto target = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{gather_dims(ids_shape, {0, 1}), gather_dims(activations_shape, {2})},
        0);
    return std::make_shared<ov::op::v3::Broadcast>(rows, target, ov::op::BroadcastType::BIDIRECTIONAL);
}

// Packed-MXFP4 MoE path: expert weights arrive as raw u8 blocks of shape
// [1, n_expert, m, k_blocks, 17] (1 e8m0 scale byte + 16 nibble-packed f4e2m1 quants per 32-block).
// The dequant (nibble unpack + LUT + scale) is done on-graph, per selected expert.
ov::Output<ov::Node> translate_mul_mat_id_mxfp4_packed(ov::Output<ov::Node> expert_weights,
                                                       ov::Output<ov::Node> activations,
                                                       ov::Output<ov::Node> ids) {
    auto packed_shape = expert_weights.get_partial_shape().to_shape();
    FRONT_END_OP_CONVERSION_CHECK(packed_shape.size() == 5 && packed_shape[4] == 17,
                                  "Expected packed MXFP4 expert weights with shape [1, n_expert, m, k_blocks, 17]");

    const int64_t n_expert = static_cast<int64_t>(packed_shape[1]);
    const int64_t rows = static_cast<int64_t>(packed_shape[2]);
    const int64_t k_blocks = static_cast<int64_t>(packed_shape[3]);
    const int64_t qk = 32;
    const int64_t cols = k_blocks * qk;

    auto packed_shape_4d = const_i64({n_expert, rows, k_blocks, 17});
    expert_weights = std::make_shared<ov::op::v1::Reshape>(expert_weights, packed_shape_4d, false);

    auto activations_shape_4d = std::make_shared<ov::op::v3::ShapeOf>(activations, ov::element::i64);
    auto ids_shape_4d = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i64);
    auto activations_shape_3d = gather_dims(activations_shape_4d, {1, 2, 3});
    auto ids_shape_2d = gather_dims(ids_shape_4d, {2, 3});

    activations = std::make_shared<ov::op::v1::Reshape>(activations, activations_shape_3d, false);
    ids = std::make_shared<ov::op::v1::Reshape>(ids, ids_shape_2d, false);
    if (ids.get_element_type() != ov::element::i32 && ids.get_element_type() != ov::element::i64) {
        ids = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
    }

    auto gather_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});

    static const std::vector<float> f4e2m1_lut =
        {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    // Input-independent e8m0 exponent table; build once (was rebuilt per invocation).
    static const std::vector<float> e8m0_lut = [] {
        std::vector<float> lut(256);
        for (size_t i = 0; i < lut.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(i) << 23;
            memcpy(&lut[i], &bits, sizeof(float));
        }
        lut[0] = std::numeric_limits<float>::min() / 2.0f;
        lut[255] = std::numeric_limits<float>::quiet_NaN();
        return lut;
    }();

    auto f4_lut = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{f4e2m1_lut.size()}, f4e2m1_lut);
    auto scale_lut = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{e8m0_lut.size()}, e8m0_lut);

    auto selected_packed_weights = std::make_shared<ov::op::v8::Gather>(expert_weights, ids, gather_axis);
    auto scale_byte = slice_axis(selected_packed_weights, 4, 0, 1);
    auto qs = slice_axis(selected_packed_weights, 4, 1, 17);
    auto low =
        std::make_shared<ov::op::v13::BitwiseAnd>(qs,
                                                  ov::op::v0::Constant::create(ov::element::u8, ov::Shape{}, {0x0F}),
                                                  ov::op::AutoBroadcastType::NUMPY);
    auto high_shift = std::make_shared<ov::op::v15::BitwiseRightShift>(
        qs,
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{}, {4}),
        ov::op::AutoBroadcastType::NUMPY);
    auto nibbles = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{low, high_shift}, 4);
    auto nibble_indices = std::make_shared<ov::op::v0::Convert>(nibbles, ov::element::i32);
    auto weights_f32 = std::make_shared<ov::op::v8::Gather>(f4_lut, nibble_indices, gather_axis);

    auto scale_indices = std::make_shared<ov::op::v0::Convert>(scale_byte, ov::element::i32);
    auto scales_f32 = std::make_shared<ov::op::v8::Gather>(scale_lut, scale_indices, gather_axis);
    ov::Output<ov::Node> selected_weights =
        std::make_shared<ov::op::v1::Multiply>(weights_f32, scales_f32, ov::op::AutoBroadcastType::NUMPY);

    auto ids_shape = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i64);
    auto selected_weights_target_dims =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather_dims(ids_shape, {0, 1}), const_i64({rows, cols})},
                                             0);
    selected_weights = std::make_shared<ov::op::v1::Reshape>(selected_weights, selected_weights_target_dims, false);

    auto activations_shape = std::make_shared<ov::op::v3::ShapeOf>(activations, ov::element::i64);
    auto acts_broadcasted = activations_per_expert(activations, activations_shape, ids, ids_shape);

    auto activations_expanded = std::make_shared<ov::op::v0::Unsqueeze>(acts_broadcasted, const_i64({2}));
    ov::Output<ov::Node> result =
        std::make_shared<ov::op::v0::MatMul>(activations_expanded, selected_weights, false, true);

    auto batch_dim = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto row_dim = ov::op::v0::Constant::create(ov::element::i64, {1}, {rows});
    auto result_target_dims =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch_dim, gather_dims(ids_shape, {0, 1}), row_dim}, 0);
    result = std::make_shared<ov::op::v1::Reshape>(result, result_target_dims, false);

    return result;
}

// Lower to the internal ov::op::internal::GatherMatmul, which the CPU/GPU plugins execute as one
// optimized batched expert-matmul (and, when the expert weights are a compressed
// Constant->Convert->[Subtract]->Multiply block, fold into GatherMatmulCompressed so the weights
// stay compressed -- no host f32 expansion, which is what keeps MoE compile memory bounded). The
// CPU GatherMatmul node requires CONSTANT-backed weights, so this path is used only when the
// expert weights come from a Constant (the real .gguf builder / cgraph weight leaf). GatherMatmul:
//   A       [n_activated, T, cols]   (n_activated == 1 broadcasts the same input to every
//                                      selected expert; == K gives a per-slot input)
//   B       [n_expert, rows, cols]   (transpose_b=true -> A . Bᵀ)
//   indices [T, K] i32               (the selected expert per (token, slot))
//   out     [K, T, rows]
// which we reshape back to the builder's [1, T, K, rows] convention.
//
// Input layouts (OpenVINO reversed order):
//   expert_weights (as) : [n_expert, rows, cols]  (or reversed rank-4 [1, n_expert, rows, cols])
//   activations (b)     : [.., T, cols] (gate/up, shared input) or [.., T, K, cols] (down)
//   ids                 : [1, 1, T, K]
ov::Output<ov::Node> translate_mul_mat_id_gathermatmul(ov::Output<ov::Node> expert_weights,
                                                       ov::Output<ov::Node> activations,
                                                       ov::Output<ov::Node> ids) {
    // Normalize the expert weights to the rank-3 [n_expert, rows, cols] GatherMatmul expects. The
    // native builder surfaces them rank-3 already; the cgraph path surfaces them as a reversed
    // rank-4 [1, n_expert, rows, cols], so drop the leading unit batch dim.
    ov::Output<ov::Node> as = expert_weights;
    if (as.get_partial_shape().rank().is_static() && as.get_partial_shape().rank().get_length() == 4) {
        auto as_shape = std::make_shared<ov::op::v3::ShapeOf>(as, ov::element::i64);
        as = std::make_shared<ov::op::v1::Reshape>(as, gather_dims(as_shape, {1, 2, 3}), false);
    }
    auto b = activations;

    // Canonicalize ids to 2D [T, K] (the builder carries leading 1-dims).
    const auto ids_rank = static_cast<int>(ids.get_partial_shape().size());
    ov::Output<ov::Node> ids_2d = std::make_shared<ov::op::v1::Reshape>(
        ids,
        std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                             get_dimensions(ids, {ids_rank - 1})},
            0),
        false);  // [T, K]
    const int64_t K = ids.get_partial_shape()[ids_rank - 1].get_length();

    // Build the GatherMatmul activation A = [n_activated, T, cols].
    //   gate/up: b is [.., T, cols] (one shared input fanned out to all experts) -> A = [1, T, cols]
    //   down   : b is [.., T, K, cols] (already per-slot)                         -> A = [K, T, cols]
    const auto& bps = b.get_partial_shape();
    const int64_t cols = bps[bps.size() - 1].get_length();
    // A plain [1, T, cols] input can also have T == K. Count all leading axes,
    // since a decoder can place the dynamic token dimension before a unit axis.
    ov::Dimension id_tokens(1);
    for (int i = 0; i < ids_rank - 1; ++i) {
        id_tokens *= ids.get_partial_shape()[i];
    }
    ov::Dimension activation_tokens(1);
    std::vector<int> activation_batch_dims;
    for (size_t i = 0; i + 2 < bps.size(); ++i) {
        activation_tokens *= bps[i];
        activation_batch_dims.push_back(static_cast<int>(i));
    }
    const bool token_axis_matches = activation_tokens.compatible(id_tokens);
    const bool has_k_axis =
        K > 1 && bps.size() >= 2 && bps[bps.size() - 2].is_static() && bps[bps.size() - 2].get_length() == K;
    const bool has_k = has_k_axis && token_axis_matches;
    ov::Output<ov::Node> a;
    if (has_k_axis && (activation_tokens.is_dynamic() != id_tokens.is_dynamic())) {
        // Resolve mixed static/dynamic layouts at runtime without changing the usual dynamic down path.
        auto ids_shape = std::make_shared<ov::op::v3::ShapeOf>(ids_2d, ov::element::i64);
        auto tokens = gather_dims(ids_shape, {0});
        auto b_shape = std::make_shared<ov::op::v3::ShapeOf>(b, ov::element::i64);
        ov::Output<ov::Node> b_tokens = const_i64({1});
        if (!activation_batch_dims.empty()) {
            b_tokens = std::make_shared<ov::op::v1::ReduceProd>(gather_dims(b_shape, activation_batch_dims),
                                                                const_i64({0}),
                                                                true);
        }
        auto matches = std::make_shared<ov::op::v1::Equal>(tokens, b_tokens);
        auto slots = std::make_shared<ov::op::v1::Select>(matches, const_i64({K}), const_i64({1}));
        auto tkc_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{tokens, slots, const_i64({cols})}, 0);
        auto b_tkc = std::make_shared<ov::op::v1::Reshape>(b, tkc_shape, false);
        auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{tokens, const_i64({K, cols})}, 0);
        auto per_expert = std::make_shared<ov::op::v3::Broadcast>(b_tkc, target);
        a = std::make_shared<ov::op::v1::Transpose>(
            per_expert,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 0, 2}));
    } else if (has_k) {
        auto b_tkc = std::make_shared<ov::op::v1::Reshape>(
            b,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, K, cols}),
            false);
        a = std::make_shared<ov::op::v1::Transpose>(
            b_tkc,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 0, 2}));
    } else {
        a = std::make_shared<ov::op::v1::Reshape>(
            b,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, cols}),
            false);
    }

    if (ids_2d.get_element_type() != ov::element::i32) {
        ids_2d = std::make_shared<ov::op::v0::Convert>(ids_2d, ov::element::i32);
    }

    // B stays in its (possibly compressed) precision so ConvertGatherMatmulToGatherMatmulCompressed
    // can pick up the decompression subgraph and keep the weights compressed.
    auto gmm = std::make_shared<ov::op::internal::GatherMatmul>(a, as, ids_2d);  // [K, T, rows]

    // [K, T, rows] -> [1, T, K, rows] (builder convention).
    const int64_t rows = as.get_partial_shape()[as.get_partial_shape().size() - 2].get_length();
    auto kt2tk = std::make_shared<ov::op::v1::Transpose>(
        gmm,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 0, 2}));  // [T, K, rows]
    return std::make_shared<ov::op::v1::Reshape>(
        kt2tk,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, -1, K, rows}),
        false);
}

// Portable fallback: per-token expert matmul via Gather (select each token's expert rows) + a
// batched MatMul. Handles non-constant expert weights (e.g. the single-op unit tests) that the CPU
// GatherMatmul node does not support. Expects reversed rank-4 inputs
// (weights [1, n_expert, m, k], activations [1, T, 1_or_K, k], ids [1, 1, T, K]).
ov::Output<ov::Node> translate_mul_mat_id_generic(ov::Output<ov::Node> expert_weights,
                                                  ov::Output<ov::Node> activations,
                                                  ov::Output<ov::Node> ids) {
    auto expert_weights_shape_4d = std::make_shared<ov::op::v3::ShapeOf>(expert_weights, ov::element::i64);
    auto activations_shape_4d = std::make_shared<ov::op::v3::ShapeOf>(activations, ov::element::i64);
    auto ids_shape_4d = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i64);

    expert_weights =
        std::make_shared<ov::op::v1::Reshape>(expert_weights, gather_dims(expert_weights_shape_4d, {1, 2, 3}), false);
    activations =
        std::make_shared<ov::op::v1::Reshape>(activations, gather_dims(activations_shape_4d, {1, 2, 3}), false);
    ids = std::make_shared<ov::op::v1::Reshape>(ids, gather_dims(ids_shape_4d, {2, 3}), false);

    if (ids.get_element_type() != ov::element::i32 && ids.get_element_type() != ov::element::i64) {
        ids = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
    }

    auto gather_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    ov::Output<ov::Node> selected_weights = std::make_shared<ov::op::v8::Gather>(expert_weights, ids, gather_axis);

    if (selected_weights.get_element_type() != ov::element::f32) {
        selected_weights = std::make_shared<ov::op::v0::Convert>(selected_weights, ov::element::f32);
    }
    if (activations.get_element_type() != ov::element::f32) {
        activations = std::make_shared<ov::op::v0::Convert>(activations, ov::element::f32);
    }

    auto activations_shape = std::make_shared<ov::op::v3::ShapeOf>(activations, ov::element::i64);
    auto ids_shape = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i64);
    auto acts_broadcasted = activations_per_expert(activations, activations_shape, ids, ids_shape);

    auto unsqueeze_axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto activations_expanded = std::make_shared<ov::op::v0::Unsqueeze>(acts_broadcasted, unsqueeze_axes);

    auto batch_dim = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    const auto weights_shape = selected_weights.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(weights_shape.rank().is_static() && weights_shape.size() >= 2,
                                  "MUL_MAT_ID requires a known weight rank");
    const auto rows = weights_shape[weights_shape.size() - 2];
    FRONT_END_OP_CONVERSION_CHECK(rows.is_static(), "MUL_MAT_ID requires a static row dimension");
    auto row_dim = ov::op::v0::Constant::create(ov::element::i64, {1}, {rows.get_length()});

    ov::Output<ov::Node> result =
        std::make_shared<ov::op::v0::MatMul>(activations_expanded, selected_weights, false, true);
    auto result_target_dims =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch_dim, gather_dims(ids_shape, {0, 1}), row_dim}, 0);
    result = std::make_shared<ov::op::v1::Reshape>(result, result_target_dims, false);
    return result;
}

}  // namespace

// GGML_OP_MUL_MAT_ID: per-token MoE expert matmul. ids select which expert row of the weight
// tensor each token uses; activations are gathered/broadcast accordingly and matmul'd. Dispatch:
//   - packed MXFP4 experts -> on-graph dequant + per-expert matmul;
//   - constant-backed experts -> internal GatherMatmul;
//   - non-constant experts (single-op tests / dynamic) -> portable Gather + MatMul fallback.
OutputVector translate_mul_mat_id(const NodeContext& context) {
    num_inputs_check(context, 3, 4);

    auto expert_weights = context.get_input(0);
    auto activations = context.get_input(1);
    if (activations.get_element_type() != ov::element::f32) {
        activations = std::make_shared<ov::op::v0::Convert>(activations, ov::element::f32);
    }
    auto ids = context.get_input(2);
    if (ids.get_element_type() != ov::element::i32 && ids.get_element_type() != ov::element::i64) {
        ids = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
    }
    const bool has_weight_scale = context.get_input_size() > 3;
    if (context.get_attribute<bool>("expert_major", false)) {
        FRONT_END_OP_CONVERSION_CHECK(!has_weight_scale, "Expert-major MUL_MAT_ID does not take a weight scale");
        // Expert-major layout: experts [E, rows, cols], activations [1 or K, T, cols] and
        // valid expert ids [T, K]; the result stays expert-major [K, T, rows] for elementwise consumers.
        FRONT_END_OP_CONVERSION_CHECK(expert_weights.get_partial_shape().rank() == 3 &&
                                          activations.get_partial_shape().rank() == 3 &&
                                          ids.get_partial_shape().rank() == 2,
                                      "Expert-major MUL_MAT_ID requires rank-3 experts and activations and [T, K] ids");
        if (ids.get_element_type() != ov::element::i32) {
            ids = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
        }
        return rename_outputs_with_suffix(
            {std::make_shared<ov::op::internal::GatherMatmul>(activations, expert_weights, ids)},
            context.get_name());
    }
    ov::Output<ov::Node> safe_ids = ids;
    std::shared_ptr<ov::op::v1::GreaterEqual> valid_ids;
    if (!has_nonnegative_indices(ids)) {
        auto zero_id = ov::op::v0::Constant::create(ids.get_element_type(), ov::Shape{}, {0});
        valid_ids = std::make_shared<ov::op::v1::GreaterEqual>(ids, zero_id);
        safe_ids = std::make_shared<ov::op::v1::Select>(valid_ids, ids, zero_id);
    }

    ov::Output<ov::Node> result;
    if (expert_weights.get_element_type() == ov::element::u8 && expert_weights.get_partial_shape().rank().is_static() &&
        expert_weights.get_partial_shape().rank().get_length() == 5) {
        result = translate_mul_mat_id_mxfp4_packed(expert_weights, activations, safe_ids);
    } else if (ov::op::util::is_on_path<ov::op::v0::Constant, GGUFConstant>(expert_weights)) {
        result = translate_mul_mat_id_gathermatmul(expert_weights,
                                                   activations,
                                                   valid_ids ? distinct_ids_for_skipped_slots(ids) : ids);
    } else {
        result = translate_mul_mat_id_generic(expert_weights, activations, safe_ids);
    }
    if (has_weight_scale) {
        // Expert weights are [n_expert, rows, cols], reversed rank-4 [1, n_expert, rows, cols] or
        // packed MXFP4 [1, n_expert, rows, k_blocks, 17].
        const auto& weights_shape = expert_weights.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(weights_shape.rank().is_static() && weights_shape.size() >= 3,
                                      "Expected ranked expert weights for a scaled MUL_MAT_ID, got ",
                                      weights_shape);
        const size_t expert_axis = weights_shape.size() == 5 ? 1 : weights_shape.size() - 3;
        FRONT_END_OP_CONVERSION_CHECK(
            weights_shape[expert_axis].is_static() && weights_shape[expert_axis + 1].is_static(),
            "Expected static n_expert and n_out for a scaled MUL_MAT_ID, got ",
            weights_shape);
        result = apply_weight_scale(result,
                                    context.get_input(3),
                                    safe_ids,
                                    weights_shape[expert_axis].get_length(),
                                    weights_shape[expert_axis + 1].get_length());
    }
    if (valid_ids) {
        // Select, not Multiply: a skipped slot stays zero even when the weight scale is infinite.
        auto result_shape = std::make_shared<ov::op::v3::ShapeOf>(result, ov::element::i64);
        auto row_dimensions = gather_dims(result_shape, {0, 1, 2});
        auto embedding_dimension = const_i64({1});
        auto mask_shape =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{row_dimensions, embedding_dimension}, 0);
        auto valid_rows = std::make_shared<ov::op::v1::Reshape>(valid_ids, mask_shape, false);
        auto zero_result = ov::op::v0::Constant::create(result.get_element_type(), ov::Shape{}, {0});
        result = std::make_shared<ov::op::v1::Select>(valid_rows, result, zero_result);
    }
    return rename_outputs_with_suffix({std::move(result)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op

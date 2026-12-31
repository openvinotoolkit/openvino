// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/core/node.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/gguf/set_rows_op.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "pass/lower_set_rows_stateless.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// Always emit the internal SetRows placeholder op (never a device-specific ScatterUpdate). A
// normalization-stage lowering replaces it: the built-in LowerSetRows rebuilds the stateless
// ScatterUpdate form; a caller-registered stateful lowering may instead turn the SetRows that
// feeds attention into a stateful KV-cache subgraph. This keeps conversion identical regardless
// of execution mode and needs no KV-vs-non-KV classification at translate time.
OutputVector translate_set_rows(const NodeContext& context) {
    num_inputs_check(context, 3, 3);

    auto data = context.get_input(0);
    auto indices = context.get_input(1);
    auto dst = context.get_input(2);

    data = std::make_shared<ov::op::v0::Convert>(data, dst.get_element_type());

    // Row size = the destination cache's innermost dim. Using the dst input (not the SET_ROWS
    // output shape) matters for the flattened KV-cache write (gpt-oss cache_v is stored as
    // [1,1,ctx,1], row_size 1); the output layout can report a different last dim, which would
    // reshape the update to a width the ScatterUpdate dst cannot match.
    const auto dst_ps = dst.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(dst_ps.rank().is_static() && dst_ps[dst_ps.rank().get_length() - 1].is_static(),
                                  "SET_ROWS requires a static destination row size");
    const int64_t row_size = dst_ps[dst_ps.rank().get_length() - 1].get_length();

    // ggml indices [1, c2, c1, rows] may give each (i3, i2) batch its own rows; such a write is never a cache
    // update, so it scatters directly along the rows axis, with singleton index batches broadcast.
    const auto indices_ps = indices.get_partial_shape();
    const auto batched = [](const ov::Dimension& d) {
        return d.is_static() && d.get_length() > 1;
    };
    if (indices_ps.rank() == 4 && (batched(indices_ps[1]) || batched(indices_ps[2]))) {
        FRONT_END_OP_CONVERSION_CHECK(data.get_partial_shape().rank() == 4 && dst.get_partial_shape().rank() == 4,
                                      "SET_ROWS with batched indices requires rank-4 rows and destination");
        Output<Node> rows_indices = std::make_shared<ov::op::v0::Unsqueeze>(
            std::make_shared<ov::op::v0::Squeeze>(indices, ov::op::v0::Constant::create(ov::element::i64, {1}, {0})),
            ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
        // ggml selects index batch (i3 % c2, i2 % c1), so smaller non-singleton batches repeat.
        const auto data_ps = data.get_partial_shape();
        std::vector<int64_t> repeats{1, 1, 1, 1};
        bool need_tile = false;
        for (size_t i = 0; i < 2; ++i) {
            const auto& m = indices_ps[i + 1];
            const auto& a = data_ps[i];
            if (!batched(m) || (a.is_static() && a.get_length() == m.get_length()))
                continue;
            FRONT_END_OP_CONVERSION_CHECK(a.is_static() && a.get_length() % m.get_length() == 0,
                                          "SET_ROWS index batch dims must divide the row batch dims");
            repeats[i] = a.get_length() / m.get_length();
            need_tile = true;
        }
        if (need_tile) {
            rows_indices =
                std::make_shared<ov::op::v0::Tile>(rows_indices,
                                                   ov::op::v0::Constant::create(ov::element::i64, {4}, repeats));
        }
        auto broadcast_indices =
            std::make_shared<ov::op::v3::Broadcast>(rows_indices, std::make_shared<ov::op::v3::ShapeOf>(data));
        auto res = std::make_shared<ov::op::v3::ScatterElementsUpdate>(
            dst,
            broadcast_indices,
            data,
            ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }

    auto ind_squeezed =
        std::make_shared<ov::op::v0::Squeeze>(indices, ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 1, 2}));
    // Flatten the new rows to [.., 1, tokens, row_size]. The leading dim is copied from the incoming
    // data (special_zero) instead of pinned to 1, so the KV write stays in whichever layout the
    // attention block is running in; the stateful lowering re-splits it against the cache shape.
    auto data_reshaped = std::make_shared<ov::op::v1::Reshape>(
        data,
        ov::op::v0::Constant::create(ov::element::i64, {4}, {(int64_t)0, (int64_t)1, (int64_t)-1, row_size}),
        true);

    auto set_rows = std::make_shared<SetRows>(data_reshaped, ind_squeezed, dst);
    // "whole_token_write": the decoder states that the indices address whole tokens of a
    // [1, ctx, n_heads_kv, head_size] cache (one index per token) rather than its flattened context/head rows.
    // LowerSetRowsStateless needs this to write the tokens in place; without it the rows stay flattened.
    if (context.get_attribute<bool>("whole_token_write", false)) {
        FRONT_END_OP_CONVERSION_CHECK(dst_ps.rank().get_length() == 4 && dst_ps[2].is_static(),
                                      "SET_ROWS whole_token_write requires a [1, ctx, n_heads_kv, head_size] "
                                      "destination, got ",
                                      dst_ps);
        set_rows->get_rt_info()[ov::frontend::gguf::pass::set_rows_whole_token_key()] = true;
    }
    return rename_outputs_with_suffix({std::move(set_rows)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op

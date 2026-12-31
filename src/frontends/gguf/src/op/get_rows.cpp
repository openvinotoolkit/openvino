// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <numeric>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

OutputVector translate_get_rows(const NodeContext& context) {
    const bool relative_shift = context.get_attribute<bool>("relative_shift", false);
    num_inputs_check(context, relative_shift ? 1 : 2, relative_shift ? 1 : 2);

    Output<Node> res;
    auto data = context.get_input(0);
    ov::Output<ov::Node> indices;
    if (!relative_shift)
        indices = context.get_input(1);
    // GGML gathers integer rows as I32 and all floating/quantized rows as F32.
    const auto type = data.get_element_type() == ov::element::i32 ? ov::element::i32 : ov::element::f32;
    const auto convert_rows = [&](ov::Output<Node> rows) {
        if (rows.get_element_type() != type) {
            rows = std::make_shared<ov::op::v0::Convert>(rows, type);
        }
        return rows;
    };

    if (relative_shift) {
        const auto scalar = [](int64_t value) {
            return ov::op::v0::Constant::create(ov::element::i64, {}, {value});
        };
        auto length = std::make_shared<ov::op::v0::Squeeze>(get_dimensions(data, {2}));
        auto range = std::make_shared<ov::op::v4::Range>(scalar(0), length, scalar(1), ov::element::i64);
        auto row =
            std::make_shared<ov::op::v0::Unsqueeze>(range,
                                                    ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 1, 3}));
        auto column =
            std::make_shared<ov::op::v0::Unsqueeze>(range,
                                                    ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 1, 2}));
        indices = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v1::Subtract>(length, scalar(1)), row),
            column);
    }
    // The decoder names the gather when it is not ggml's plain row gather:
    //   "gather_elements":     select a column independently in each row (singleton index batches broadcast);
    //   "gather_rows":         gather rows of the token axis (axis 2) with flat indices;
    //   "gather_batched_rows": gather rows of axis 2 per batch (data [b3,b2,rows,n], indices [1,b3,b2,k]);
    //   "gather_row_elements": per-row gather over the last axis (MoE gating: probs [1,1,T,E] by selected
    //                          experts [1,1,T,K]), reshaped to [1,T,K,1] for the broadcast against the
    //                          experts' outputs; "shared_row" gathers one shared row (per-expert scales);
    //   "shared_table":        plain row gather whose data batch slices are all the same table (a
    //                          ggml_repeat_4d to the captured token count), broadcast to the indices' batch.
    if (context.get_attribute<bool>("gather_elements", false) || relative_shift) {
        auto shape = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{get_dimensions(data, {0, 1, 2}), get_dimensions(indices, {3})},
            0);
        indices = std::make_shared<ov::op::v3::Broadcast>(indices, shape);
        return rename_outputs_with_suffix(
            {convert_rows(std::make_shared<ov::op::v6::GatherElements>(data, indices, 3))},
            context.get_name());
    }
    if (context.get_attribute<bool>("gather_rows", false)) {
        auto flat_indices =
            std::make_shared<ov::op::v0::Squeeze>(indices,
                                                  ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 1, 2}));
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {2});
        res = std::make_shared<ov::op::v8::Gather>(data, flat_indices, axis);
        return rename_outputs_with_suffix({convert_rows(res)}, context.get_name());
    }
    if (context.get_attribute<bool>("gather_batched_rows", false)) {
        // One row list per batch: data [b3, b2, rows, n] and indices [1, b3, b2, k].
        auto batch_indices =
            std::make_shared<ov::op::v0::Squeeze>(indices, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
        res = std::make_shared<ov::op::v8::Gather>(data,
                                                   batch_indices,
                                                   ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {2}),
                                                   2);
        return rename_outputs_with_suffix({convert_rows(res)}, context.get_name());
    }
    if (context.get_attribute<bool>("gather_row_elements", false)) {
        // Use an explicit [1,-1,K,1] reshape (K is static, read via PartialShape to avoid .to_shape()
        // throwing when T is dynamic) instead of Squeeze+Unsqueeze, which the CPU plugin implements as a
        // Reshape internally and mis-infers the static pattern when T=1.
        const auto ids_shape = indices.get_partial_shape();
        const int64_t K = ids_shape[ids_shape.size() - 1].get_length();
        auto idx = std::make_shared<ov::op::v0::Convert>(indices, ov::element::i32);
        ov::Output<Node> ge;
        if (context.get_attribute<bool>("shared_row", false)) {
            auto row = std::make_shared<ov::op::v1::Reshape>(data,
                                                             ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}),
                                                             false);
            ge =
                std::make_shared<ov::op::v8::Gather>(row, idx, ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
        } else {
            ge = std::make_shared<ov::op::v6::GatherElements>(data, idx, -1);  // [1,1,T,K]
        }
        auto col = std::make_shared<ov::op::v1::Reshape>(
            ge,
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, -1, K, 1}),
            false);  // [1,T,K,1]
        return rename_outputs_with_suffix({convert_rows(col)}, context.get_name());
    }

    // data[1,b,x,y] ind[1,1,b,x'] test-backend-ops case
    // data[x,y] ind[1,1,1,x'] normal case
    indices =
        std::make_shared<ov::op::v0::Squeeze>(indices, ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 1}));
    if (data.get_partial_shape().rank() == 4) {
        if (!(data.get_partial_shape()[1].is_dynamic()) && data.get_partial_shape()[1].get_length() == 1) {
            // Work-around for a bug in ov cpu plugin for test-backend-ops
            data = std::make_shared<ov::op::v0::Squeeze>(data,
                                                         ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 1}));
            auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
            res = std::make_shared<ov::op::v8::Gather>(data, indices, axis);
        } else {
            auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
            data =
                std::make_shared<ov::op::v0::Squeeze>(data, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
            // A batched gather needs equal batch extents, but a token-independent table tiled to the
            // captured token count (ggml_repeat_4d of a per-expert scale) has a fixed batch while the
            // indices carry the runtime count. Only when the decoder states that every batch slice is the
            // same table ("shared_table") may one slice be broadcast to the indices' batch; differing
            // extents alone do not prove that, so every other input keeps the ordinary batched Gather.
            // (A single-slice table, batch 1, is handled by the squeezing branch above.)
            const auto data_ps = data.get_partial_shape();
            const auto idx_ps = indices.get_partial_shape();
            const bool same_batch = data_ps.rank().is_static() && idx_ps.rank().is_static() && data_ps[0].is_static() &&
                                    idx_ps[0].is_static() && data_ps[0] == idx_ps[0];
            if (context.get_attribute<bool>("shared_table", false) && data_ps.rank().is_static() &&
                idx_ps.rank().is_static() && !same_batch) {
                auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
                auto first = std::make_shared<ov::op::v8::Slice>(data, zero, one, one, zero);
                std::vector<int> rest(static_cast<size_t>(data_ps.rank().get_length()) - 1);
                std::iota(rest.begin(), rest.end(), 1);
                auto target = std::make_shared<ov::op::v0::Concat>(
                    OutputVector{get_dimensions(indices, {0}), get_dimensions(first, rest)},
                    0);
                data = std::make_shared<ov::op::v3::Broadcast>(first, target);
            }
            res = std::make_shared<ov::op::v8::Gather>(data, indices, axis, 1);
        }
    } else {
        res = std::make_shared<ov::op::v8::Gather>(data,
                                                   indices,
                                                   ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0}));
    }

    // The two Squeezes above dropped the leading axes; restore ggml's rank-4 form.
    res = std::make_shared<ov::op::v0::Unsqueeze>(res, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    res = apply_hadamard(context, res);
    return rename_outputs_with_suffix({convert_rows(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op

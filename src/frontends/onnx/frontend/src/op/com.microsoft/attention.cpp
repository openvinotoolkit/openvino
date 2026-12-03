// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/attention.hpp"

#include <cmath>
#include <limits>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils/common.hpp"
#include "utils/split.hpp"
using namespace ov::op;
using ov::Shape;

namespace ov::frontend::onnx::com_microsoft {
namespace detail {
namespace {
ov::NodeVector split_to_QKV(const std::shared_ptr<ov::Node>& node,
                            int64_t num_heads,
                            const std::vector<int64_t>& qkv_hidden_sizes);

using NodeTuple = std::tuple<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>>;

bool is_past_input_available(const ov::OutputVector& op_inputs);

NodeTuple apply_rotary(const std::shared_ptr<ov::Node>& query,
                       const std::shared_ptr<ov::Node>& key,
                       const ov::OutputVector& op_inputs,
                       int64_t rotary_dim,
                       bool past_present_share_buffer);

NodeTuple get_attention_mask(const ov::OutputVector& op_inputs,
                             bool unidirectional,
                             float mask_filter_value,
                             bool past_present_share_buffer);

std::shared_ptr<ov::Node> attention_softmax(const std::shared_ptr<ov::Node>& Q,
                                            const std::shared_ptr<ov::Node>& K,
                                            const std::shared_ptr<ov::Node>& V,
                                            const std::shared_ptr<ov::Node>& attention_mask,
                                            const std::shared_ptr<ov::Node>& bin_mask,
                                            const ov::OutputVector& op_inputs,
                                            bool unidirectional,
                                            float scale_attr);

struct KvCacheResult {
    std::shared_ptr<ov::Node> K;
    std::shared_ptr<ov::Node> V;
    std::shared_ptr<ov::Node> present;
};

KvCacheResult apply_kv_cache(const std::shared_ptr<ov::Node>& K,
                             const std::shared_ptr<ov::Node>& V,
                             const ov::OutputVector& op_inputs,
                             bool past_present_share_buffer);
}  // namespace
}  // namespace detail

namespace opset_1 {
ov::OutputVector attention(const ov::frontend::onnx::Node& node) {
    auto nodes = node.get_ov_inputs();
    FRONT_END_GENERAL_CHECK(common::is_input_valid(nodes, 0), "'input' is required");
    FRONT_END_GENERAL_CHECK(common::is_input_valid(nodes, 1), "'weights' is required");
    const auto& input = nodes[0];
    const auto& weights = nodes[1];

    bool do_rotary = node.get_attribute_value<int64_t>("do_rotary", 0) == 1;

    // Attention is defined as:
    // Q = input x Wq, K = input x Wk, V = input x Wv
    // attention = softmax((Q x K') * scale + mask) x V, scale = 1/sqrt(head_size) unless overridden
    //
    // In this operator, Wq, Wk and Wv are combined in a single input 'weights' along the second axis.
    // So the approach here is to do a single big matrix multiply
    // and then split the result into Q, K, V matrices

    auto matmul = std::make_shared<v0::MatMul>(input, weights);
    bool has_bias = common::is_input_valid(nodes, 2);
    const std::shared_ptr<ov::Node> projected =
        has_bias ? std::make_shared<v1::Add>(matmul, nodes[2]) : std::static_pointer_cast<ov::Node>(matmul);

    const auto num_heads = node.get_attribute_value<int64_t>("num_heads");
    FRONT_END_GENERAL_CHECK(num_heads > 0, "'num_heads' must be greater than zero");
    const auto qkv_hidden_sizes = node.get_attribute_value<std::vector<int64_t>>("qkv_hidden_sizes", {});
    FRONT_END_GENERAL_CHECK(!detail::is_past_input_available(nodes) || qkv_hidden_sizes.size() != 3 ||
                                qkv_hidden_sizes[1] == qkv_hidden_sizes[2],
                            "'past' input requires 'qkv_hidden_sizes[1]' (K) to equal 'qkv_hidden_sizes[2]' (V)");
    const auto split_result = detail::split_to_QKV(projected, num_heads, qkv_hidden_sizes);

    bool unidirectional = static_cast<bool>(node.get_attribute_value<int64_t>("unidirectional", 0));
    float mask_filter_value = node.get_attribute_value<float>("mask_filter_value", -10000.0f);
    float scale_attr = node.get_attribute_value<float>("scale", 0.0f);
    bool past_present_share_buffer =
        static_cast<bool>(node.get_attribute_value<int64_t>("past_present_share_buffer", 0));

    auto Q = split_result[0];
    auto current_K = split_result[1];
    if (do_rotary) {
        FRONT_END_GENERAL_CHECK(qkv_hidden_sizes.empty() || qkv_hidden_sizes[0] == qkv_hidden_sizes[2],
                                "'do_rotary' requires equal Q, K, and V hidden sizes");
        std::tie(Q, current_K) = detail::apply_rotary(Q,
                                                      current_K,
                                                      nodes,
                                                      node.get_attribute_value<int64_t>("rotary_embedding_dim", 0),
                                                      past_present_share_buffer);
    }

    const auto kv_cache = detail::apply_kv_cache(current_K, split_result[2], nodes, past_present_share_buffer);
    const auto& K = kv_cache.K;
    const auto& V = kv_cache.V;

    // mask has values either 0 or mask_filter_value and its shape must be
    // broadcastable to (batch_size, num_heads, sequence_length, past_sequence_length + sequence_length)
    // so it can be added to Q x K' later
    // past_sequence_length can be 0 if 'past' input is not available
    std::shared_ptr<ov::Node> attention_mask = nullptr, bin_mask = nullptr;
    std::tie(attention_mask, bin_mask) =
        detail::get_attention_mask(nodes, unidirectional, mask_filter_value, past_present_share_buffer);

    const auto output = detail::attention_softmax(Q, K, V, attention_mask, bin_mask, nodes, unidirectional, scale_attr);

    const auto present = kv_cache.present;

    return {output, present};
}
ONNX_OP("Attention", OPSET_SINCE(1), com_microsoft::opset_1::attention, MICROSOFT_DOMAIN);
}  // namespace opset_1

namespace detail {
namespace {

using ov::frontend::onnx::attention::get_dimensions;

std::shared_ptr<ov::Node> get_hidden_size(const std::shared_ptr<v3::ShapeOf>& node_shape) {
    // node has shape (batch_size, sequence_length, 3 * hidden_size)
    const auto hidden_size_x3 = get_dimensions(node_shape, {2});
    const auto three = v0::Constant::create(ov::element::i64, ov::Shape{}, {3});
    const auto hidden_size = std::make_shared<v1::Divide>(hidden_size_x3, three);
    return hidden_size;
}

ov::NodeVector split_to_QKV(const std::shared_ptr<ov::Node>& node,
                            int64_t num_heads,
                            const std::vector<int64_t>& qkv_hidden_sizes) {
    ov::OutputVector split;
    const auto node_shape = std::make_shared<v3::ShapeOf>(node);
    // node has shape (batch_size, sequence_length, 3 * hidden_size)
    // fetch the first two dimensions
    const auto batch_size_seq_len = get_dimensions(node_shape, {0, 1});
    const auto num_heads_node = v0::Constant::create(ov::element::i64, ov::Shape{1}, {num_heads});
    if (qkv_hidden_sizes.size() == 0) {
        const auto hidden_size = get_hidden_size(node_shape);
        // head_size = hidden_size / num_heads
        const auto head_size = std::make_shared<v1::Divide>(hidden_size, num_heads_node);
        // split the node into 3 even parts Q, K, V with shape (batch_size, sequence_len, hidden_size)
        split = ov::op::util::make_split(node, 3, 2);
        // and reshape each part to new shape (batch_size, sequence_len, num_heads, head_size)
        auto new_shape = std::make_shared<v0::Concat>(ov::NodeVector{batch_size_seq_len, num_heads_node, head_size}, 0);
        for (size_t i = 0; i < split.size(); i++) {
            split[i] = std::make_shared<v1::Reshape>(split[i], new_shape, false);
        }
    } else {
        // in this case, weights have shape
        // (input_hidden_size, qkv_hidden_sizes[0] + qkv_hidden_sizes[1] + qkv_hidden_sizes[2])
        // so user specified hidden_sizes for Q, K and V
        FRONT_END_GENERAL_CHECK(qkv_hidden_sizes.size() == 3, "qkv_hidden_sizes attribute needs to have 3 values");
        FRONT_END_GENERAL_CHECK(qkv_hidden_sizes[0] == qkv_hidden_sizes[1],
                                "qkv_hidden_sizes first element should be same as the second");
        for (auto size : qkv_hidden_sizes) {
            FRONT_END_GENERAL_CHECK(size > 0 && size % num_heads == 0,
                                    "each qkv_hidden_sizes value must be positive and divisible by num_heads, got: ",
                                    size,
                                    " with num_heads: ",
                                    num_heads);
        }
        // split the node into 3 parts Q, K, V with shapes
        // Q: (batch_size, sequence_len, qkv_hidden_sizes[0])
        // K: (batch_size, sequence_len, qkv_hidden_sizes[1])
        // V: (batch_size, sequence_len, qkv_hidden_sizes[2])
        split = ov::op::util::make_split(node, qkv_hidden_sizes, 2);
        // and reshape each part to new shape (batch_size, sequence_len, num_heads, head_size)
        for (size_t i = 0; i < split.size(); i++) {
            auto new_shape = std::make_shared<v0::Concat>(
                ov::NodeVector{batch_size_seq_len,
                               num_heads_node,
                               v0::Constant::create(ov::element::i64, ov::Shape{1}, {qkv_hidden_sizes[i] / num_heads})},
                0);
            split[i] = std::make_shared<v1::Reshape>(split[i], new_shape, false);
        }
    }

    // transpose Q, K and V to (batch_size, num_heads, sequence_len, head_size)
    auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    auto Q = std::make_shared<v1::Transpose>(split[0], perm);
    auto K = std::make_shared<v1::Transpose>(split[1], perm);
    auto V = std::make_shared<v1::Transpose>(split[2], perm);

    return {Q, K, V};
}

NodeTuple apply_rotary(const std::shared_ptr<ov::Node>& query,
                       const std::shared_ptr<ov::Node>& key,
                       const ov::OutputVector& op_inputs,
                       int64_t rotary_dim,
                       bool past_present_share_buffer) {
    const auto query_shape = query->get_output_partial_shape(0);
    FRONT_END_GENERAL_CHECK(query_shape.rank().is_static() && query_shape.rank().get_length() == 4,
                            "'do_rotary' requires a rank-4 query");
    const bool head_size_is_static = query_shape[3].is_static();
    const auto head_size = head_size_is_static ? query_shape[3].get_length() : -1;
    if (rotary_dim != 0) {
        FRONT_END_GENERAL_CHECK(rotary_dim == 32 || rotary_dim == 64 || rotary_dim == 128,
                                "'rotary_embedding_dim' must be 32, 64, or 128");
        FRONT_END_GENERAL_CHECK(!head_size_is_static || rotary_dim <= head_size,
                                "'rotary_embedding_dim' must not exceed the head size");
    } else if (head_size_is_static) {
        rotary_dim = head_size;
        FRONT_END_GENERAL_CHECK(rotary_dim == 32 || rotary_dim == 64 || rotary_dim == 128,
                                "'rotary_embedding_dim' must be 32, 64, or 128 and no greater than the head size");
    }
    // rotary_dim == 0 here means the head size is runtime-only; ORT's default is then the full head,
    // so no slicing is needed and the frequency table must come from ShapeOf(query), not a constant.
    const bool rotary_dim_is_dynamic = rotary_dim == 0;
    const bool rotate_full_head = rotary_dim_is_dynamic || rotary_dim == head_size;

    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    const auto one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    const auto seq_len = get_dimensions(std::make_shared<v3::ShapeOf>(query), {2});
    std::shared_ptr<ov::Node> past_len = zero;
    if (is_past_input_available(op_inputs)) {
        if (past_present_share_buffer) {
            FRONT_END_GENERAL_CHECK(common::is_input_valid(op_inputs, 6),
                                    "'past_sequence_length' is required when sharing a past buffer");
            past_len = std::make_shared<v1::Reshape>(std::make_shared<v0::Convert>(op_inputs[6], ov::element::i64),
                                                     one,
                                                     false);
        } else {
            past_len = get_dimensions(std::make_shared<v3::ShapeOf>(op_inputs[4]), {3});
        }
    }
    // Rotary position of each current-step token is its absolute index in the sequence:
    // [past_len, past_len + seq_len). Generated directly by Range (no separate 0-based range
    // plus an elementwise Add over it), and covers past_len == 0 (no cache) for free.
    const auto range_stop = std::make_shared<v1::Add>(past_len, seq_len);
    const auto position_values = std::make_shared<v4::Range>(std::make_shared<v0::Squeeze>(past_len),
                                                             std::make_shared<v0::Squeeze>(range_stop),
                                                             std::make_shared<v0::Squeeze>(one),
                                                             ov::element::i64);
    const auto position_4d =
        std::make_shared<v0::Unsqueeze>(std::make_shared<v0::Convert>(position_values, ov::element::f32),
                                        v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 3}));
    std::shared_ptr<ov::Node> frequencies;
    std::shared_ptr<ov::Node> rotary_end;
    if (rotary_dim_is_dynamic) {
        // rotary_dim is the (runtime) full head size here; build the frequency table with graph ops.
        const auto rotary_dim_node = get_dimensions(std::make_shared<v3::ShapeOf>(query), {3});
        const auto half_count =
            std::make_shared<v1::Divide>(rotary_dim_node, v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}));
        const auto k = std::make_shared<v4::Range>(std::make_shared<v0::Squeeze>(zero),
                                                   std::make_shared<v0::Squeeze>(half_count),
                                                   std::make_shared<v0::Squeeze>(one),
                                                   ov::element::f32);
        std::shared_ptr<ov::Node> exponent =
            std::make_shared<v1::Multiply>(k, v0::Constant::create(ov::element::f32, ov::Shape{}, {-2.0f}));
        exponent = std::make_shared<v1::Divide>(
            exponent,
            std::make_shared<v0::Convert>(std::make_shared<v0::Squeeze>(rotary_dim_node, zero), ov::element::f32));
        std::shared_ptr<ov::Node> freq_1d =
            std::make_shared<v1::Power>(v0::Constant::create(ov::element::f32, ov::Shape{}, {10000.0f}), exponent);
        frequencies =
            std::make_shared<v0::Unsqueeze>(freq_1d, v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 2}));
    } else {
        std::vector<float> inverse_frequencies;
        inverse_frequencies.reserve(static_cast<size_t>(rotary_dim / 2));
        for (int64_t frequency_index = 0; frequency_index < rotary_dim / 2; ++frequency_index) {
            inverse_frequencies.push_back(std::pow(10000.0f, -2.0f * static_cast<float>(frequency_index) / rotary_dim));
        }
        frequencies = v0::Constant::create(ov::element::f32,
                                           ov::Shape{1, 1, 1, static_cast<size_t>(rotary_dim / 2)},
                                           inverse_frequencies);
        if (!rotate_full_head) {
            rotary_end = v0::Constant::create(ov::element::i64, ov::Shape{1}, {rotary_dim});
        }
    }
    const auto angles = std::make_shared<v1::Multiply>(position_4d, frequencies);
    const auto cos = std::make_shared<v0::Cos>(angles);
    const auto sin = std::make_shared<v0::Sin>(angles);
    const auto axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
    const auto rotate = [&](const std::shared_ptr<ov::Node>& input) -> std::shared_ptr<ov::Node> {
        ov::Output<ov::Node> rotary_input = input;
        if (!rotate_full_head) {
            rotary_input = std::make_shared<v8::Slice>(input, zero, rotary_end, one, axis);
        }
        if (input->get_element_type() != ov::element::f32) {
            rotary_input = std::make_shared<v0::Convert>(rotary_input, ov::element::f32);
        }
        const auto split_axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        const auto halves = std::make_shared<v1::Split>(rotary_input, split_axis, 2);
        const auto first = std::make_shared<v1::Subtract>(std::make_shared<v1::Multiply>(halves->output(0), cos),
                                                          std::make_shared<v1::Multiply>(halves->output(1), sin));
        const auto second = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(halves->output(1), cos),
                                                      std::make_shared<v1::Multiply>(halves->output(0), sin));
        ov::Output<ov::Node> rotated = std::make_shared<v0::Concat>(ov::OutputVector{first, second}, -1);
        if (input->get_element_type() != ov::element::f32) {
            rotated = std::make_shared<v0::Convert>(rotated, input->get_element_type());
        }
        if (!rotate_full_head) {
            const auto tail = std::make_shared<v8::Slice>(input,
                                                          rotary_end,
                                                          get_dimensions(std::make_shared<v3::ShapeOf>(input), {3}),
                                                          one,
                                                          axis);
            rotated = std::make_shared<v0::Concat>(ov::OutputVector{rotated, tail}, 3);
        }
        return rotated.get_node_shared_ptr();
    };
    return {rotate(query), rotate(key)};
}

// This function handles the case when mask_index rank is 1 - so its shape is (batch_size) or (2 * batch_size).
// The returned mask consists of 0 and -10000 and has shape (batch_size, 1, 1, all_seq_len). 'mask_index' input contains
// positions from where the -10000 values start appearing in the final mask per batch (if shape is (batch_size)) or if
// shape is (2 * batch_size), user can define two ranges of -10000 values appearing in the final mask. For example:
//
// batch_size = 3, all_seq_len = 5, mask_index = [2, 4, 3]
// the function returns following mask with shape (3, 1, 1, 5):
// 0,  0,  -10000,  -10000,  -10000
// 0,  0,       0,       0,  -10000
// 0,  0,       0,  -10000,  -10000
//
// e.g., for batch = 2, -10000 values appear within range [mask_index[2]:5] (or [3:5])
//
// Another example, but with mask_index shape (2 * batch_size)
// batch_size = 3, all_seq_len = 5, mask_index = [2, 4, 3, 1, 2, 2]
// the function returns following mask with shape (3, 1, 1, 5):
// -10000,       0,  -10000,  -10000,  -10000
// -10000,  -10000,       0,       0,  -10000
// -10000,  -10000,       0,  -10000,  -10000
//
// e.g., for batch = 1, -10000 values appear within two ranges [0, mask_index[4]] and [mask_index[1]:5] (or [0:2],[4:5])
//
//
// This is how it's done with OpenVINO operations:
//
//  First the 'base' is generated by range + broadcast:
//     base = range(0, all_seq_len)
//     base = broadcast(base, shape=(batch_size, all_seq_len))
//
//  With batch_size = 3 and all_seq_len = 5, 'base' looks as follows:
//       [[0, 1, 2, 3, 4],
//        [0, 1, 2, 3, 4],
//        [0, 1, 2, 3, 4]]
//
//  Next step is to reshape mask_index:
//     mask_index = reshape(mask_index, shape=(-1, batch_size))
//
//  With the second example above (mask_index = [2, 4, 3, 1, 2, 2]), now it looks like:
//     mask_index = [[2, 4, 3],
//                 [1, 2, 2]]
//
//  Now we get the first row and reshape it to (batch_size, 1) to have indices laid out in column:
//     tail_range_indices = gather(mask_index, indices=[0], axis=0)  # tail_range_indices = [2, 4, 3]
//     tail_range_indices = reshape(tail_range_indices, shape=(batch_size, 1)
//     # tail_range_indices = [[2],
//     #                       [4],
//     #                       [3]]
//
//  Then the base is compared with the indices
//     tail_range_mask = base >= tail_range_indices
//
//  Thanks to autobroadcast in elementwise operators, the comparison conceptually happens between:
//       [[0, 1, 2, 3, 4],      [[2, 2, 2, 2, 2],
//        [0, 1, 2, 3, 4],  >=   [4, 4, 4, 4, 4],
//        [0, 1, 2, 3, 4]]       [3, 3, 3, 3, 3]]
//
//   and the result is:
//               [[0, 0, 1, 1, 1],
//                [0, 0, 0, 0, 1],
//                [0, 0, 0, 1, 1]]
//
// So we get the final tail range mask by multiplying this by -10000
//
// Similarly we process with head range - we fetch the second row from reshaped mask_index,
// compare it with 'base' (but with 'Less' operator instead of 'GreaterEqual') and combine it
// with tail_range_mask.
//
// Handling both mask_index variants (so (batch_size) and (2 * batch_size)) is tricky since we don't
// know its dimensions upfront. So we compute both variants and use Select operator to select
// the right one in the runtime (unless it gets constantfolded before).
std::shared_ptr<ov::Node> attention_mask_from_indices(const ov::Output<ov::Node>& mask_index,
                                                      const ov::element::Type_t& type,
                                                      const std::shared_ptr<ov::Node>& batch_size,
                                                      const std::shared_ptr<ov::Node>& all_seq_len,
                                                      float mask_filter_value) {
    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    const auto one = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto stop = std::make_shared<v0::Squeeze>(all_seq_len, zero);
    std::shared_ptr<ov::Node> base = std::make_shared<v4::Range>(zero, stop, one, mask_index.get_element_type());
    const auto target_shape = std::make_shared<v0::Concat>(ov::NodeVector{batch_size, all_seq_len}, 0);
    // broadcast 'base' to (batch_size, all_seq_len)
    base = std::make_shared<v3::Broadcast>(base, target_shape);
    const auto indices_shape = std::make_shared<v0::Concat>(
        ov::NodeVector{v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), batch_size},

        0);
    const auto mask_index_first_dim = get_dimensions(std::make_shared<v3::ShapeOf>(mask_index), {0});
    const auto two_batch =
        std::make_shared<v1::Multiply>(batch_size, v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}));
    // ORT CPU ignores the 3B+2 cumulative offsets; CUDA's efficient path uses them.
    const auto has_start = std::make_shared<v1::Equal>(mask_index_first_dim, two_batch);
    const auto end = std::make_shared<v1::Select>(has_start, two_batch, batch_size);
    const auto sliced = std::make_shared<v8::Slice>(mask_index,
                                                    v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                    end,
                                                    v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    std::shared_ptr<ov::Node> indices = std::make_shared<v1::Reshape>(sliced, indices_shape, false);
    // fetch first row from indices
    std::shared_ptr<ov::Node> tail_range_indices = std::make_shared<v8::Gather>(indices, zero, zero);
    tail_range_indices = std::make_shared<v1::Reshape>(tail_range_indices,
                                                       v0::Constant::create(ov::element::i32, ov::Shape{2}, {-1, 1}),
                                                       false);
    const auto greater_eq = std::make_shared<v1::GreaterEqual>(base, tail_range_indices);
    std::shared_ptr<ov::Node> tail_range_mask =
        std::make_shared<v1::Select>(greater_eq,
                                     v0::Constant::create(type, ov::Shape{}, {mask_filter_value}),
                                     v0::Constant::create(type, ov::Shape{}, {0}));
    tail_range_mask =
        std::make_shared<v0::Unsqueeze>(tail_range_mask, v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2}));

    const auto gather_index = std::make_shared<v1::FloorMod>(v0::Constant::create(ov::element::i64, ov::Shape{}, {1}),
                                                             get_dimensions(indices, {0}));
    // fetch indices from the second row (or first if not available)
    std::shared_ptr<ov::Node> head_range_indices = std::make_shared<v8::Gather>(indices, gather_index, zero);
    head_range_indices = std::make_shared<v1::Reshape>(head_range_indices,
                                                       v0::Constant::create(ov::element::i32, ov::Shape{2}, {-1, 1}),
                                                       false);
    const auto less = std::make_shared<v1::Less>(base, head_range_indices);
    std::shared_ptr<ov::Node> mask = std::make_shared<v1::LogicalOr>(less, greater_eq);
    mask = std::make_shared<v1::Select>(mask,
                                        v0::Constant::create(type, ov::Shape{}, {mask_filter_value}),
                                        v0::Constant::create(type, ov::Shape{}, {0}));
    // reshape from (batch_size, all_seq_len) to (batch_size, 1, 1, all_seq_len)
    mask = std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 2}));

    mask = std::make_shared<v1::Select>(has_start, mask, tail_range_mask);

    return mask;
}

// Prepare unidirectional_mask like it's done in
// https://github.com/microsoft/onnxruntime/blob/851554536ca8185b3413ee57449ea5ac93370193/onnxruntime/contrib_ops/cpu/bert/attention_helper.h#L87-L96
//
// Function returns two masks - one attention mask with values 0 or -10000 with shape (seq_len, all_seq_len),
// the second one is a binary mask where it has 0 on positions where attention mask has -10000 values and 1 otherwise.
//
// For example:
// seq_len = 4, all_seq_len = 7, past_seq_len = 3. Returned attention mask has shape (4, 7) and contains:
// 0  0  0  0  -10000  -10000  -10000
// 0  0  0  0       0  -10000  -10000
// 0  0  0  0       0       0  -10000
// 0  0  0  0       0       0       0
//
// Returned binary mask has the shape (4, 7) and following values:
// 1  1  1  1  0  0  0
// 1  1  1  1  1  0  0
// 1  1  1  1  1  1  0
// 1  1  1  1  1  1  1
//
// Binary mask is used later before softmax to achieve
// https://github.com/microsoft/onnxruntime/blob/851554536ca8185b3413ee57449ea5ac93370193/onnxruntime/contrib_ops/cpu/bert/attention_cpu_base.h#L158-L166
//
// The approach used to generate those masks is similar to one from attention_mask_from_indices function (see comments
// there).
NodeTuple unidirectional_mask(const ov::element::Type_t& type,
                              const std::shared_ptr<ov::Node>& seq_len,
                              const std::shared_ptr<ov::Node>& all_seq_len,
                              const std::shared_ptr<ov::Node>& past_seq_len) {
    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    const auto one = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto stop = std::make_shared<v0::Squeeze>(all_seq_len, zero);
    std::shared_ptr<ov::Node> bin_mask = std::make_shared<v4::Range>(zero, stop, one, ov::element::i32);
    auto target_shape = std::make_shared<v0::Concat>(ov::NodeVector{seq_len, all_seq_len}, 0);
    bin_mask = std::make_shared<v3::Broadcast>(bin_mask, target_shape);
    auto start = std::make_shared<v0::Squeeze>(std::make_shared<v1::Add>(past_seq_len, one), zero);
    auto end = std::make_shared<v0::Squeeze>(std::make_shared<v1::Add>(all_seq_len, one), zero);
    auto indices = std::make_shared<v0::Unsqueeze>(std::make_shared<v4::Range>(start, end, one, ov::element::i32),
                                                   v0::Constant::create(ov::element::i32, ov::Shape{1}, {1}));
    bin_mask = std::make_shared<v1::GreaterEqual>(bin_mask, indices);
    std::shared_ptr<ov::Node> attention_mask =
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(bin_mask, type),
                                       v0::Constant::create(type, ov::Shape{}, {-10000}));
    bin_mask = std::make_shared<v0::Convert>(std::make_shared<v1::LogicalNot>(bin_mask), type);
    return NodeTuple{attention_mask, bin_mask};
}

// This is the easiest variant of 'mask_index' input - the input consists of 0 or 1 values
// and we transform them to:
// * -10000 for positions where mask_index == 0
// * 0 for positions where mask_index == 1
//
// It handles mask_index with shapes:
// (batch_size, past_sequence_length + sequence_length) or
// (batch_size, sequence_length, past_sequence_length + sequence_length)
//
// ov::Shape (batch_size, 1, max_sequence_length, max_sequence_length) is not supported in onnxruntime:
// https://github.com/microsoft/onnxruntime/blob/851554536ca8185b3413ee57449ea5ac93370193/onnxruntime/contrib_ops/cpu/bert/attention_helper.h#L78
std::shared_ptr<ov::Node> raw_mask(const ov::Output<ov::Node>& mask_index,
                                   ov::Dimension::value_type mask_rank,
                                   const ov::element::Type_t& type,
                                   float mask_filter_value) {
    const auto valid =
        std::make_shared<v1::Greater>(mask_index,
                                      v0::Constant::create(mask_index.get_element_type(), ov::Shape{}, {0}));
    std::shared_ptr<ov::Node> mask =
        std::make_shared<v1::Select>(valid,
                                     v0::Constant::create(type, ov::Shape{}, {0}),
                                     v0::Constant::create(type, ov::Shape{}, {mask_filter_value}));
    switch (mask_rank) {
    // Handle mask_index with (batch_size, past_sequence_length + sequence_length) shape
    // Reshape it to (batch_size, 1, 1, past_sequence_length + sequence_length)
    case 2:
        mask = std::make_shared<v1::Reshape>(mask,
                                             v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 1, -1}),
                                             true);
        break;
    // Handle mask_index with (batch_size, sequence_length, past_sequence_length + sequence_length) shape
    // Reshape it to (batch_size, 1, sequence_length, past_sequence_length + sequence_length)
    case 3:
        mask = std::make_shared<v1::Reshape>(mask,
                                             v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 0, -1}),
                                             true);
        break;
    }
    return mask;
}

bool is_past_input_available(const ov::OutputVector& op_inputs) {
    return common::is_input_valid(op_inputs, 4);
}

NodeTuple get_attention_mask(const ov::OutputVector& op_inputs,
                             bool unidirectional,
                             float mask_filter_value,
                             bool past_present_share_buffer) {
    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    const auto one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});

    std::shared_ptr<ov::Node> past_seq_len;
    // get the value of past_sequence_length
    if (is_past_input_available(op_inputs)) {
        if (past_present_share_buffer) {
            FRONT_END_GENERAL_CHECK(common::is_input_valid(op_inputs, 6),
                                    "'past_sequence_length' is required when sharing a past buffer");
            past_seq_len = std::make_shared<v1::Reshape>(std::make_shared<v0::Convert>(op_inputs[6], ov::element::i64),
                                                         one,
                                                         false);
        } else {
            past_seq_len = get_dimensions(std::make_shared<v3::ShapeOf>(op_inputs[4]), {3});
        }
    } else {
        past_seq_len = zero;
    }

    // 'input' node has shape (batch_size, sequence_length, input_hidden_size)
    auto input_shape = std::make_shared<v3::ShapeOf>(op_inputs[0]);
    auto seq_len = get_dimensions(input_shape, {1});
    auto all_seq_len = std::make_shared<v1::Add>(seq_len, past_seq_len);
    const auto& type = op_inputs[0].get_element_type();
    std::shared_ptr<ov::Node> attention_mask = nullptr;
    std::shared_ptr<ov::Node> bin_mask = nullptr;
    if (unidirectional) {
        std::tie(attention_mask, bin_mask) = unidirectional_mask(type, seq_len, all_seq_len, past_seq_len);
    }
    if (common::is_input_valid(op_inputs, 3)) {
        const auto& mask_index = op_inputs[3];
        FRONT_END_GENERAL_CHECK(mask_index.get_element_type() == ov::element::i32, "'mask_index' type must be int32");
        auto batch_size = get_dimensions(input_shape, {0});
        const auto mask_rank = mask_index.get_partial_shape().rank();
        FRONT_END_GENERAL_CHECK(mask_rank.is_static(), "'mask_index' rank must be static");
        auto mask_rank_val = mask_rank.get_length();
        std::shared_ptr<ov::Node> mask;
        if (mask_rank_val == 1) {
            const auto input_shape_static = op_inputs[0].get_partial_shape();
            const auto mask_shape = mask_index.get_partial_shape();
            if (input_shape_static.rank().is_static() && input_shape_static.rank().get_length() > 0 &&
                input_shape_static[0].is_static() && mask_shape[0].is_static()) {
                const auto batch = input_shape_static[0].get_length();
                const auto length = mask_shape[0].get_length();
                FRONT_END_GENERAL_CHECK(length == batch || length == 2 * batch || length == 3 * batch + 2,
                                        "'mask_index' length must be B, 2B, or 3B+2");
            }
            // case when mask_index has shape (batch_size) or (2 * batch_size)
            // so it contains positions that specify how mask should be generated
            mask = attention_mask_from_indices(mask_index, type, batch_size, all_seq_len, mask_filter_value);
        } else if (mask_rank_val == 2 || mask_rank_val == 3) {
            mask = raw_mask(mask_index, mask_rank.get_length(), type, mask_filter_value);
            const auto mask_shape = mask_index.get_partial_shape();
            if (mask_rank_val == 2 && (mask_shape[1].is_dynamic() || mask_shape[1].get_length() == 1)) {
                const auto mask_shape_of = std::make_shared<v3::ShapeOf>(mask_index);
                const auto mask_batch = get_dimensions(mask_shape_of, {0});
                const auto mask_width = get_dimensions(mask_shape_of, {1});
                const auto dummy_batch =
                    std::make_shared<v1::LogicalOr>(std::make_shared<v1::Equal>(mask_batch, one),
                                                    std::make_shared<v1::Equal>(mask_batch, batch_size));
                const auto dummy =
                    std::make_shared<v1::LogicalAnd>(std::make_shared<v1::Equal>(mask_width, one), dummy_batch);
                mask = std::make_shared<v1::Select>(dummy, v0::Constant::create(type, ov::Shape{}, {0}), mask);
            }
        } else {
            FRONT_END_GENERAL_CHECK(false,
                                    "mask_index with rank " + std::to_string(mask_rank_val) + " is not supported");
        }
        // add the mask with unidirectional mask if available
        if (attention_mask) {
            attention_mask = std::make_shared<v1::Add>(attention_mask, mask);
        } else {
            attention_mask = mask;
        }
    }
    return NodeTuple{attention_mask, bin_mask};
}

// Compute softmax(Q x K' / sqrt(head_size)) x V
std::shared_ptr<ov::Node> attention_softmax(const std::shared_ptr<ov::Node>& Q,
                                            const std::shared_ptr<ov::Node>& K,
                                            const std::shared_ptr<ov::Node>& V,
                                            const std::shared_ptr<ov::Node>& attention_mask,
                                            const std::shared_ptr<ov::Node>& bin_mask,
                                            const ov::OutputVector& op_inputs,
                                            bool unidirectional,
                                            float scale_attr) {
    ov::Output<ov::Node> mask;
    if (attention_mask) {
        mask = attention_mask;
    }
    if (unidirectional) {
        const auto type = Q->get_element_type();
        const auto zero = v0::Constant::create(type, ov::Shape{}, {0});
        const auto masked = std::make_shared<v1::Equal>(bin_mask, zero);
        const float lowest = type == ov::element::f16 ? -65504.0f
                             : type == ov::element::bf16
                                 ? static_cast<float>(std::numeric_limits<ov::bfloat16>::lowest())
                                 : std::numeric_limits<float>::lowest();
        mask = std::make_shared<v1::Select>(masked, v0::Constant::create(type, ov::Shape{}, {lowest}), mask);
    }
    if (common::is_input_valid(op_inputs, 5)) {
        FRONT_END_GENERAL_CHECK(!is_past_input_available(op_inputs),
                                "Cannot use both 'past' and 'extra_add' inputs in the same node");
        mask = mask.get_node() ? std::make_shared<v1::Add>(mask, op_inputs[5])->output(0) : op_inputs[5];
    }
    ov::OutputVector attention_inputs{Q, K, V};
    if (mask.get_node() || scale_attr != 0.0f) {
        attention_inputs.push_back(
            mask.get_node() ? mask : v0::Constant::create(Q->get_element_type(), ov::Shape{}, {0})->output(0));
    }
    if (scale_attr != 0.0f) {
        attention_inputs.push_back(v0::Constant::create(Q->get_element_type(), ov::Shape{}, {scale_attr}));
    }
    std::shared_ptr<ov::Node> output = std::make_shared<v13::ScaledDotProductAttention>(attention_inputs, false);
    // transpose the result from (batch_size, num_heads, sequence_length, head_size)
    // to (batch_size, sequence_length, num_heads, head_size)
    const auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    output = std::make_shared<v1::Transpose>(output, perm);
    auto new_shape = v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, -1});
    // reshape the result from (batch_size, sequence_length, num_heads, head_size) to (batch_size, sequence_length,
    // num_heads * head_size)
    output = std::make_shared<v1::Reshape>(output, new_shape, true);

    return output;
}

// Make present state from K and V matrices by reshaping them from:
// (batch_size, num_heads, sequence_length, head_size) to (1, batch_size, num_heads, sequence_length, head_size)
// and concatenating them along first axis to make 'present' output.
// If fifth input ('past') is available, it gets concatenated with 'present' output along fourth axis.
KvCacheResult apply_kv_cache(const std::shared_ptr<ov::Node>& K,
                             const std::shared_ptr<ov::Node>& V,
                             const ov::OutputVector& op_inputs,
                             bool past_present_share_buffer) {
    auto zero = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    // expand K shape (batch_size, num_heads, sequence_length, head_size) to
    // (1, batch_size, num_heads, sequence_length, head_size)
    auto K_unsqueezed = std::make_shared<v0::Unsqueeze>(K, zero);
    // similarly expand V shape
    auto V_unsqueezed = std::make_shared<v0::Unsqueeze>(V, zero);

    // add padding in case K and V have different shapes (it happens when used provided uneven qkv_hidden_sizes)
    // if the shapes are equal (so padding will be zero), Pad gets eliminated in NopElimination pass
    const auto K_shape = std::make_shared<v3::ShapeOf>(K_unsqueezed);
    const auto V_shape = std::make_shared<v3::ShapeOf>(V_unsqueezed);
    const auto K_pads_end = std::make_shared<v1::Maximum>(std::make_shared<v1::Subtract>(V_shape, K_shape), zero);
    const auto V_pads_end = std::make_shared<v1::Maximum>(std::make_shared<v1::Subtract>(K_shape, V_shape), zero);
    const auto pads_begin = std::make_shared<v3::Broadcast>(zero, std::make_shared<v3::ShapeOf>(K_shape));
    const auto K_padded = std::make_shared<v12::Pad>(K_unsqueezed, pads_begin, K_pads_end, ov::op::PadMode::CONSTANT);
    const auto V_padded = std::make_shared<v12::Pad>(V_unsqueezed, pads_begin, V_pads_end, ov::op::PadMode::CONSTANT);

    // concat key and value tensors along first axis to make 'present' state
    // after that operation, 'present' has shape (2, batch_size, num_heads, sequence_length, head_size)
    std::shared_ptr<ov::Node> present = std::make_shared<v0::Concat>(ov::NodeVector{K_padded, V_padded}, 0);
    std::shared_ptr<ov::Node> merged_K = K;
    std::shared_ptr<ov::Node> merged_V = V;
    if (is_past_input_available(op_inputs)) {
        ov::Output<ov::Node> past = op_inputs[4];
        if (past_present_share_buffer) {
            FRONT_END_GENERAL_CHECK(common::is_input_valid(op_inputs, 6),
                                    "'past_sequence_length' is required when sharing a past buffer");
            const auto one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
            const auto past_len =
                std::make_shared<v1::Reshape>(std::make_shared<v0::Convert>(op_inputs[6], ov::element::i64),
                                              one,
                                              false);
            const auto seq_len = get_dimensions(std::make_shared<v3::ShapeOf>(K), {2});
            const auto zero_scalar = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
            const auto step = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
            const auto axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
            const auto rows = std::make_shared<v4::Range>(zero_scalar,
                                                          std::make_shared<v0::Squeeze>(seq_len),
                                                          step,
                                                          ov::element::i64);
            const auto indices = std::make_shared<v1::Add>(rows, past_len);
            present = std::make_shared<v3::ScatterUpdate>(past, indices, present, axis);
            past = std::make_shared<v8::Slice>(past, zero, past_len, one, axis);
        } else {
            present = std::make_shared<v0::Concat>(ov::OutputVector{past, present}, 3);
        }
        const auto split = ov::op::util::make_split(past, 2, 0);
        merged_K = std::make_shared<v0::Concat>(ov::NodeVector{std::make_shared<v0::Squeeze>(split[0], zero), K}, 2);
        merged_V = std::make_shared<v0::Concat>(ov::NodeVector{std::make_shared<v0::Squeeze>(split[1], zero), V}, 2);
    }
    return {merged_K, merged_V, present};
}
}  // namespace
}  // namespace detail
}  // namespace ov::frontend::onnx::com_microsoft

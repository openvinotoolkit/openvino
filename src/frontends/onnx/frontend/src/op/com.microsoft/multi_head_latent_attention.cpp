// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "utils/common.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::com_microsoft {
namespace opset_1 {
ov::OutputVector multi_head_latent_attention(const ov::frontend::onnx::Node& node) {
    // query, key, past_kv (optional), seqlens_k, total_sequence_length
    common::default_op_checks(node, 5, 5);
    auto inputs = node.get_ov_inputs();
    using Inputs = ov::op::internal::MultiHeadLatentAttentionInputs;
    const auto past_idx = static_cast<size_t>(Inputs::PAST_KV);
    for (const auto idx : {Inputs::QUERY, Inputs::KEY, Inputs::SEQLENS_K, Inputs::TOTAL_SEQUENCE_LENGTH}) {
        CHECK_VALID_NODE(node,
                         common::is_input_valid(inputs, static_cast<size_t>(idx)),
                         "MultiHeadLatentAttention input ",
                         static_cast<size_t>(idx),
                         " is required");
    }
    if (!common::is_input_valid(inputs, past_idx)) {
        // Typed empty Constant marks an absent cache (first prompt).
        inputs[past_idx] = v0::Constant::create(inputs[0].get_element_type(), ov::Shape{0}, {});
    }

    // ORT accepts singleton axes around the batch axis, e.g. [1, B, 1]; the internal op takes [B].
    auto& seqlens = inputs[static_cast<size_t>(Inputs::SEQLENS_K)];
    const auto& seqlens_shape = seqlens.get_partial_shape();
    const auto& seqlens_rank = seqlens_shape.rank();
    CHECK_VALID_NODE(node,
                     seqlens_rank.is_dynamic() || seqlens_rank.get_length() > 0,
                     "MultiHeadLatentAttention seqlens_k must not be a scalar");
    if (seqlens_rank.is_dynamic() || seqlens_rank.get_length() > 1) {
        if (seqlens_rank.is_static()) {
            ov::Dimension batch;
            for (const auto idx : {Inputs::QUERY, Inputs::KEY}) {
                const auto& ps = inputs[static_cast<size_t>(idx)].get_partial_shape();
                if (ps.rank().is_static() && ps.rank().get_length() > 0 && batch.compatible(ps[0])) {
                    ov::Dimension::merge(batch, batch, ps[0]);
                }
            }
            bool has_valid_batch_axis = false;
            const auto rank = static_cast<size_t>(seqlens_rank.get_length());
            for (size_t axis = 0; axis < rank; ++axis) {
                if (!seqlens_shape[axis].compatible(batch)) {
                    continue;
                }
                bool other_axes_singleton = true;
                for (size_t other = 0; other < rank; ++other) {
                    if (other != axis && !seqlens_shape[other].compatible(1)) {
                        other_axes_singleton = false;
                        break;
                    }
                }
                if (other_axes_singleton) {
                    has_valid_batch_axis = true;
                    break;
                }
            }
            CHECK_VALID_NODE(node,
                             has_valid_batch_axis,
                             "MultiHeadLatentAttention seqlens_k must contain only one batch axis");
        }
        seqlens =
            std::make_shared<v1::Reshape>(seqlens, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), false);
    }

    // ORT has no defaults for num_heads, v_head_size and scale; the scale is not 1/sqrt(head_size) for MLA.
    for (const auto* name : {"num_heads", "v_head_size", "scale"}) {
        CHECK_VALID_NODE(node,
                         node.has_attribute(name),
                         "MultiHeadLatentAttention requires the '",
                         name,
                         "' attribute");
    }
    ov::op::internal::MultiHeadLatentAttention::Config config;
    config.num_heads = node.get_attribute_value<int64_t>("num_heads");
    config.v_head_size = node.get_attribute_value<int64_t>("v_head_size");
    config.v_offset = node.get_attribute_value<int64_t>("v_offset", 0);
    config.scale = node.get_attribute_value<float>("scale");
    CHECK_VALID_NODE(node,
                     config.num_heads > 0 && config.v_head_size > 0 && config.v_offset >= 0 && config.scale > 0.0f,
                     "MultiHeadLatentAttention requires positive num_heads, v_head_size and scale and a "
                     "non-negative v_offset");

    return std::make_shared<ov::op::internal::MultiHeadLatentAttention>(inputs, config)->outputs();
}

ONNX_OP("MultiHeadLatentAttention",
        OPSET_SINCE(1),
        com_microsoft::opset_1::multi_head_latent_attention,
        MICROSOFT_DOMAIN);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::com_microsoft

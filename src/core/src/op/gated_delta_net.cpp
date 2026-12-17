// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gated_delta_net.hpp"

#include <array>

#include "dimension_util.hpp"
#include "gated_delta_net_shape_inference.hpp"
#include "itt.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/op.hpp"
#include "openvino/util/common_util.hpp"

namespace {

// Validates input rank and type for a node input.
inline void gdn_input_check(const ov::Node* node,
                            size_t idx,
                            const std::string_view input_name,
                            std::initializer_list<ov::Rank>&& allowed_ranks,
                            const std::vector<ov::element::Type>& allowed_types) {
    using namespace ov;
    using namespace ov::util;
    using namespace ov::element;

    const auto& rank = node->get_input_partial_shape(idx).rank();
    const auto& tp = node->get_input_element_type(idx);

    auto rank_check = [&](const Rank& rank) {
        return !rank.is_dynamic() && is_rank_compatible_any_of(rank.get_length(), allowed_ranks);
    };

    auto type_check = [&](const Type& type) {
        auto it = std::find(allowed_types.begin(), allowed_types.end(), tp);
        return !type.is_dynamic() && (allowed_types.empty() || it != allowed_types.end());
    };

    NODE_VALIDATION_CHECK(node,
                          rank_check(rank),
                          "Rank of `",
                          input_name,
                          "` input should be in [",
                          join(allowed_ranks),
                          "] list, but it is ",
                          rank,
                          ".");

    NODE_VALIDATION_CHECK(node,
                          type_check(tp),
                          "Element type of `",
                          input_name,
                          "` input should be in [",
                          join(allowed_types),
                          "] list, but it is ",
                          tp,
                          ".");
}
}  // namespace

namespace ov::op::internal {

GatedDeltaNet::GatedDeltaNet(const Output<Node>& query,
                             const Output<Node>& key,
                             const Output<Node>& value,
                             const Output<Node>& recurrent_state,
                             const Output<Node>& gate,
                             const Output<Node>& beta,
                             bool fuse_qk_l2norm,
                             float q_l2_norm_eps,
                             float k_l2_norm_eps)
    : Op({query, key, value, recurrent_state, gate, beta}),
      m_fuse_qk_l2norm(fuse_qk_l2norm),
      m_q_l2_norm_eps(q_l2_norm_eps),
      m_k_l2_norm_eps(k_l2_norm_eps) {
    constructor_validate_and_infer_types();
}

GatedDeltaNet::GatedDeltaNet(const ov::OutputVector& args,
                             bool fuse_qk_l2norm,
                             float q_l2_norm_eps,
                             float k_l2_norm_eps)
    : ov::op::Op(args),
      m_fuse_qk_l2norm(fuse_qk_l2norm),
      m_q_l2_norm_eps(q_l2_norm_eps),
      m_k_l2_norm_eps(k_l2_norm_eps) {
    NODE_VALIDATION_CHECK(this, get_input_size() == 6, "GatedDeltaNet without a head mapping expects 6 inputs.");
    constructor_validate_and_infer_types();
}

GatedDeltaNet::GatedDeltaNet(const ov::OutputVector& replay_args, HeadMapping head_mapping)
    : Op(replay_args),
      m_grouped_heads(head_mapping == HeadMapping::GROUPED) {
    NODE_VALIDATION_CHECK(this, has_replay(), "GatedDeltaNet replay expects 12 inputs.");
    constructor_validate_and_infer_types();
}

void GatedDeltaNet::validate_and_infer_types() {
    OV_OP_SCOPE(GatedDeltaNet_validate_and_infer_types);

    NODE_VALIDATION_CHECK(this,
                          get_input_size() == 6 || has_replay(),
                          "GatedDeltaNet expects 6 or 12 inputs, but it has ",
                          get_input_size());
    if (has_replay()) {
        NODE_VALIDATION_CHECK(this, !m_fuse_qk_l2norm, "GatedDeltaNet replay requires normalized Q and K.");
        const std::vector<element::Type> data_types{element::f16, element::f32};
        const std::array<std::string_view, 10> names{"query",
                                                     "key",
                                                     "value",
                                                     "recurrent_state",
                                                     "gate",
                                                     "beta",
                                                     "pending_key",
                                                     "pending_value",
                                                     "pending_gate",
                                                     "pending_beta"};
        for (size_t i = 0; i < names.size(); ++i) {
            gdn_input_check(this, i, names[i], {4}, data_types);
        }
        gdn_input_check(this, 10, "replay_counts", {1}, {element::i32, element::i64});
        // The GPU plugin lowers boolean tensors to u8.
        gdn_input_check(this, 11, "commit_live", {0}, {element::boolean, element::u8});
        const auto shapes = shape_infer_replay(this, ov::util::get_node_input_partial_shapes(*this));
        set_output_type(0, get_input_element_type(0), shapes[0]);
        set_output_type(1, get_input_element_type(3), shapes[1]);
        return;
    }

    // format: Node*, input_idx, name, {rank_list}, {type_list}
    gdn_input_check(this, 0, "query", {4}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    gdn_input_check(this, 1, "key", {4}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    gdn_input_check(this, 2, "value", {4}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    gdn_input_check(this, 3, "recurrent_state", {4}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    gdn_input_check(this, 4, "gate", {3}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    gdn_input_check(this, 5, "beta", {3}, {ov::element::f32, ov::element::f16, ov::element::bf16});
    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, get_input_element_type(0), output_shapes[0]);
    set_output_type(1, get_input_element_type(3), output_shapes[1]);
}

bool GatedDeltaNet::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(GatedDeltaNet_visit_attributes);
    visitor.on_attribute("fuse_qk_l2norm", m_fuse_qk_l2norm);
    visitor.on_attribute("q_l2_norm_eps", m_q_l2_norm_eps);
    visitor.on_attribute("k_l2_norm_eps", m_k_l2_norm_eps);
    if (has_replay()) {
        visitor.on_attribute("grouped_heads", m_grouped_heads);
    }
    return true;
}

std::shared_ptr<ov::Node> GatedDeltaNet::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    if (has_replay()) {
        return std::make_shared<GatedDeltaNet>(new_args,
                                               m_grouped_heads ? HeadMapping::GROUPED : HeadMapping::INTERLEAVED);
    }
    auto cloned = std::make_shared<GatedDeltaNet>(new_args, m_fuse_qk_l2norm, m_q_l2_norm_eps, m_k_l2_norm_eps);
    return cloned;
}

}  // namespace ov::op::internal

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gqa.hpp"

#include "../../logging.hpp"
#include "../online/group.hpp"     // online::Group
#include "../online/snapshot.hpp"  // online::Snapshot
#include "openvino/op/broadcast.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov {
namespace npuw {
namespace patterns {
namespace attn {

namespace opp = ov::pass::pattern;

// The NPU plugin is not linked with openvino::conditional_compilation, so openvino/cc/pass/itt.hpp is not
// available here. Same definition as its default (non-selective build) branch; see insert_vocab_sub128.cpp.
#ifndef MATCHER_SCOPE
#    define MATCHER_SCOPE(region) const std::string matcher_name(#region)
#endif

GQA::GQA(const std::shared_ptr<ov::npuw::online::Snapshot>& snapshot, const std::string& isol_tag) {
    // Match any GroupQueryAttention node regardless of input count (7 base + optional rotary inputs)
    auto gqa = opp::wrap_type<ov::op::internal::GroupQueryAttention>();

    auto node_to_gptr = snapshot->getNodeToGroupMap();

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_gqa = node_to_output.at(gqa).get_node_shared_ptr();

        LOG_DEBUG("GQA pattern matched: " << matched_gqa->get_friendly_name());

        auto isolate = [&](const std::shared_ptr<ov::Node>& node) {
            auto it = node_to_gptr->find(node);
            if (it != node_to_gptr->end()) {
                it->second->isolate(isol_tag);
            }
        };

        // Isolate a Slice node and its Broadcast+ShapeOf step-param harness (input[3]).
        auto isolate_slice_with_harness = [&](const std::shared_ptr<ov::Node>& slice) {
            isolate(slice);
            if (slice->get_input_size() > 3) {
                auto bcast = slice->input(3).get_source_output().get_node_shared_ptr();
                if (ov::is_type<ov::op::v3::Broadcast>(bcast)) {
                    isolate(bcast);
                    // ShapeOf feeds input[1] of Broadcast
                    if (bcast->get_input_size() > 1) {
                        auto shapeof = bcast->input(1).get_source_output().get_node_shared_ptr();
                        if (ov::is_type<ov::op::v3::ShapeOf>(shapeof)) {
                            isolate(shapeof);
                        }
                    }
                }
            }
        };

        // Isolate the GQA node itself
        isolate(matched_gqa);

        // input[4] (past_value) may pass through a Transpose before entering GQA.
        // Pull that Transpose into the same isolated block.
        if (matched_gqa->get_input_size() > 4) {
            auto src4 = matched_gqa->input(4).get_source_output().get_node_shared_ptr();
            if (ov::is_type<ov::op::v1::Transpose>(src4)) {
                isolate(src4);
            }
        }

        // output[1] (present_key): Slice -> Result (with Broadcast+ShapeOf harness).
        if (matched_gqa->get_output_size() > 1) {
            for (auto& target : matched_gqa->output(1).get_target_inputs()) {
                auto node = target.get_node()->shared_from_this();
                if (ov::is_type<ov::op::v8::Slice>(node)) {
                    isolate_slice_with_harness(node);
                }
            }
        }

        // output[2] (present_value): Slice -> Transpose -> Result (with Broadcast+ShapeOf harness).
        // Also handles bare Transpose -> Result when no Slice is present (no slice_kv).
        if (matched_gqa->get_output_size() > 2) {
            for (auto& target : matched_gqa->output(2).get_target_inputs()) {
                auto node = target.get_node()->shared_from_this();
                if (ov::is_type<ov::op::v8::Slice>(node)) {
                    isolate_slice_with_harness(node);
                    for (auto& t2 : node->output(0).get_target_inputs()) {
                        auto trans = t2.get_node()->shared_from_this();
                        if (ov::is_type<ov::op::v1::Transpose>(trans)) {
                            isolate(trans);
                        }
                    }
                } else if (ov::is_type<ov::op::v1::Transpose>(node)) {
                    // No Slice (slice_kv not used): bare Transpose on present_value.
                    isolate(node);
                }
            }
        }

        return false;
    };

    register_matcher(std::make_shared<opp::Matcher>(gqa, "TagGQA"), std::move(callback));
}

MLA::MLA(const std::shared_ptr<ov::npuw::online::Snapshot>& snapshot, const std::string& isol_tag) {
    MATCHER_SCOPE(MLA);
    // The value shares the latent key, either directly or through a channel slice.
    auto q_reshape = opp::wrap_type<ov::op::v1::Reshape>({opp::any_input(), opp::any_input()});
    auto q_trans = opp::wrap_type<ov::op::v1::Transpose>({q_reshape, opp::any_input()});
    auto q_cvt = opp::optional<ov::op::v0::Convert>({q_trans});

    auto present = opp::any_input();
    auto sdpa_kv = opp::wrap_type<ov::op::v1::Select>({opp::any_input(), present, opp::any_input()});
    auto k_cvt = opp::optional<ov::op::v0::Convert>({sdpa_kv});

    auto v_slice = opp::optional<ov::op::v8::Slice>(
        {sdpa_kv, opp::any_input(), opp::any_input(), opp::any_input(), opp::any_input()});
    auto v_cvt = opp::optional<ov::op::v0::Convert>({v_slice});

    auto sdpa = opp::wrap_type<ov::op::v13::ScaledDotProductAttention>(
        {q_cvt, k_cvt, v_cvt, opp::any_input(), opp::any_input()});
    auto out_cvt = opp::optional<ov::op::v0::Convert>({sdpa});
    auto out_trans = opp::wrap_type<ov::op::v1::Transpose>({out_cvt, opp::any_input()});
    auto out_reshape = opp::wrap_type<ov::op::v1::Reshape>({out_trans, opp::any_input()});

    auto node_to_gptr = snapshot->getNodeToGroupMap();

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        const auto& node_to_output = m.get_pattern_value_map();
        auto isolate = [&](const std::shared_ptr<ov::Node>& node) {
            if (!node || ov::op::util::is_parameter(node) || ov::op::util::is_constant(node)) {
                return;
            }
            if (auto it = node_to_gptr->find(node); it != node_to_gptr->end()) {
                it->second->isolate(isol_tag);
            }
        };

        const std::vector<std::shared_ptr<ov::Node>> pattern_nodes{q_reshape,
                                                                   q_trans,
                                                                   q_cvt,
                                                                   sdpa_kv,
                                                                   k_cvt,
                                                                   v_slice,
                                                                   v_cvt,
                                                                   sdpa,
                                                                   out_cvt,
                                                                   out_trans,
                                                                   out_reshape};
        for (const auto& pat : pattern_nodes) {
            if (auto match_it = node_to_output.find(pat); match_it != node_to_output.end()) {
                isolate(match_it->second.get_node_shared_ptr());
            }
        }
        // Pull per-layer ScatterUpdate/ScatterNDUpdate cache write into the same attn group.
        if (auto pres_it = node_to_output.find(present); pres_it != node_to_output.end()) {
            const auto pres_node = pres_it->second.get_node_shared_ptr();
            if (ov::is_type_any_of<ov::op::v3::ScatterUpdate,
                                   ov::op::v3::ScatterNDUpdate,
                                   ov::op::v15::ScatterNDUpdate>(pres_node)) {
                isolate(pres_node);
            }
        }
        LOG_DEBUG("Lowered MLA pattern matched: " << node_to_output.at(sdpa).get_node()->get_friendly_name());
        return false;
    };

    register_matcher(std::make_shared<opp::Matcher>(out_reshape, matcher_name), std::move(callback));
}

MLAOp::MLAOp(const std::shared_ptr<ov::npuw::online::Snapshot>& snapshot, const std::string& isol_tag) {
    MATCHER_SCOPE(MLAOp);
    auto mla = opp::wrap_type<ov::op::internal::MultiHeadLatentAttention>();

    auto node_to_gptr = snapshot->getNodeToGroupMap();

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_mla = node_to_output.at(mla).get_node_shared_ptr();

        LOG_DEBUG("MLA op pattern matched: " << matched_mla->get_friendly_name());

        auto it = node_to_gptr->find(matched_mla);
        if (it != node_to_gptr->end()) {
            it->second->isolate(isol_tag);
        }
        return false;
    };

    register_matcher(std::make_shared<opp::Matcher>(mla, matcher_name), std::move(callback));
}

}  // namespace attn
}  // namespace patterns
}  // namespace npuw
}  // namespace ov

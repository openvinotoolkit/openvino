// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_paged_gdn_norm.hpp"

#include <memory>

#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"

namespace ov::intel_gpu {

FusePagedGatedDeltaNetNorm::FusePagedGatedDeltaNetNorm() {
    using namespace ov::pass::pattern;
    using ov::pass::pattern::op::Predicate;

    // A subgroup of the norm stage takes a row of one head.
    const auto head_fits_subgroup = Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_partial_shape()[2].get_length() % 16 == 0;
        },
        "head_size_multiple_of_16");
    const auto norm_over_last_axis = Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto axis = ov::as_type<ov::op::internal::RMS>(out.get_node())->get_axis();
            return axis == -1 || axis == static_cast<int64_t>(out.get_partial_shape().size()) - 1;
        },
        "norm_over_last_axis");
    // One token per row: [tokens, width] or [tokens, 1, width].
    const auto token_rows = Predicate(
        [](const ov::Output<ov::Node>& out) {
            const auto& ps = out.get_partial_shape();
            return ps.rank().is_static() && (ps.size() == 2 || (ps.size() == 3 && ps[1] == 1)) && ps[ps.size() - 1].is_static();
        },
        "token_rows");

    // [tokens, heads, head size]
    auto gdn = wrap_type<op::PagedGatedDeltaNetGated>(consumers_count(1) && rank_equals(3) && has_static_dims({1, 2}) && head_fits_subgroup &&
                                                      attrs_match({{"fused_norm", false}}));
    auto gdn_reshape = optional<ov::op::v1::Reshape>({gdn, any_input()}, consumers_count(1));
    auto gamma = wrap_type<ov::op::v0::Constant>();
    auto rms = wrap_type<ov::op::internal::RMS>({gdn_reshape, gamma},
                                                consumers_count(1) && rank_more_than(1) && attrs_match({{"elementwise_affine", true}}) && norm_over_last_axis);

    auto z = any_input(token_rows);
    auto z_reshape_1 = optional<ov::op::v1::Reshape>({z, any_input()}, consumers_count(1));
    auto z_reshape_2 = optional<ov::op::v1::Reshape>({z_reshape_1, any_input()}, consumers_count(1));
    auto sigmoid = wrap_type<ov::op::v0::Sigmoid>({z_reshape_2}, consumers_count(1));
    // the Reshapes to rows of one head are before or after the Sigmoid (the eltwise may have been moved up through them)
    auto sigmoid_reshape_1 = optional<ov::op::v1::Reshape>({sigmoid, any_input()}, consumers_count(1));
    auto sigmoid_reshape_2 = optional<ov::op::v1::Reshape>({sigmoid_reshape_1, any_input()}, consumers_count(1));

    auto mul = wrap_type<ov::op::v1::Multiply>({rms, sigmoid_reshape_2}, {{"auto_broadcast", "numpy"}});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto gdn_node = ov::as_type_ptr<op::PagedGatedDeltaNetGated>(pm.at(gdn).get_node_shared_ptr());
        const auto rms_node = ov::as_type_ptr<ov::op::internal::RMS>(pm.at(rms).get_node_shared_ptr());
        OPENVINO_ASSERT(gdn_node && rms_node, "FusePagedGatedDeltaNetNorm: matched nodes are expected to be PagedGatedDeltaNetGated and RMS");
        if (transformation_callback(gdn_node)) {
            return false;
        }
        const auto root = m.get_match_root();

        const auto& out_ps = gdn_node->get_output_partial_shape(0);
        const auto heads = out_ps[1].get_length();
        const auto head_size = out_ps[2].get_length();
        // the norm runs over the head: the RMS input is the op's output as rows of one head, with one gamma value per element
        const auto& rms_ps = rms_node->get_output_partial_shape(0);
        const auto& gamma_shape = pm.at(gamma).get_shape();
        if (rms_ps[rms_ps.size() - 1] != head_size || ov::shape_size(gamma_shape) != static_cast<size_t>(head_size) || gamma_shape.empty() ||
            gamma_shape.back() != static_cast<size_t>(head_size)) {
            return false;
        }
        // z holds the gates of all heads of a token
        const auto& z_ps = pm.at(z).get_partial_shape();
        if (z_ps[z_ps.size() - 1] != heads * head_size) {
            return false;
        }
        // row r of the norm output is gated by row r of z: the Multiply must not broadcast either operand
        const auto gate_input = root->input_value(root->input_value(0).get_node() == rms_node.get() ? 1 : 0);
        if (!gate_input.get_partial_shape().same_scheme(rms_ps) || !root->get_output_partial_shape(0).same_scheme(rms_ps)) {
            return false;
        }
        const auto float_type = gdn_node->get_input_element_type(0);
        if (pm.at(z).get_element_type() != float_type || pm.at(gamma).get_element_type() != float_type || root->get_output_element_type(0) != float_type ||
            rms_node->get_output_element_type(0) != float_type) {
            return false;
        }

        auto args = gdn_node->input_values();
        args.push_back(pm.at(gamma));
        args.push_back(pm.at(z));
        auto fused = std::make_shared<op::PagedGatedDeltaNetGated>(args,
                                                                   gdn_node->get_use_qk_l2norm(),
                                                                   gdn_node->get_q_l2_norm_eps(),
                                                                   gdn_node->get_k_l2_norm_eps(),
                                                                   true,
                                                                   static_cast<float>(rms_node->get_epsilon()));
        fused->set_friendly_name(gdn_node->get_friendly_name());

        // the Multiply had the rows the norm saw: keep them
        std::shared_ptr<ov::Node> result = fused;
        ov::NodeVector replaced{gdn_node, rms_node, root, pm.at(sigmoid).get_node_shared_ptr()};
        if (const auto it = pm.find(gdn_reshape); it != pm.end()) {
            const auto reshape = it->second.get_node_shared_ptr();
            result = reshape->clone_with_new_inputs({fused, reshape->input_value(1)});
            replaced.push_back(reshape);
        }
        ov::copy_runtime_info(replaced, fused);
        if (result != fused) {
            ov::copy_runtime_info(replaced, result);
        }
        result->set_friendly_name(root->get_friendly_name());
        ov::replace_node(root, result);
        return true;
    };

    auto m = std::make_shared<Matcher>(mul, "FusePagedGatedDeltaNetNorm");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

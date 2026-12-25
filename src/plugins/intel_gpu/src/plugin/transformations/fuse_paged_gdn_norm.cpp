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

    auto gdn = wrap_type<op::PagedGatedDeltaNetGated>(consumers_count(1));
    auto gdn_reshape = optional<ov::op::v1::Reshape>({gdn, any_input()}, consumers_count(1));
    auto gamma = wrap_type<ov::op::v0::Constant>();
    auto rms = wrap_type<ov::op::internal::RMS>({gdn_reshape, gamma}, consumers_count(1));

    auto z = any_input();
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
        const auto root = m.get_match_root();
        if (!gdn_node || !rms_node || gdn_node->get_fused_norm() || transformation_callback(gdn_node)) {
            return false;
        }

        // the norm runs over the head: rows of the output viewed as [rows, head size], one value head each
        const auto& out_ps = gdn_node->get_output_partial_shape(0);
        if (out_ps.rank().is_dynamic() || out_ps.size() != 3 || out_ps[1].is_dynamic() || out_ps[2].is_dynamic()) {
            return false;
        }
        const auto heads = out_ps[1].get_length();
        const auto head_size = out_ps[2].get_length();
        if (head_size % 16 != 0) {
            return false;
        }
        const auto& rms_in_ps = rms_node->get_input_partial_shape(0);
        const auto rms_rank = rms_in_ps.rank();
        if (rms_rank.is_dynamic() || rms_in_ps[rms_in_ps.size() - 1].is_dynamic() || rms_in_ps[rms_in_ps.size() - 1].get_length() != head_size) {
            return false;
        }
        const auto axis = rms_node->get_axis();
        if (axis != -1 && axis != static_cast<int64_t>(rms_in_ps.size()) - 1) {
            return false;
        }
        const auto& gamma_shape = pm.at(gamma).get_shape();
        if (!rms_node->get_elementwise_affine() || ov::shape_size(gamma_shape) != static_cast<size_t>(head_size) || gamma_shape.empty() ||
            gamma_shape.back() != static_cast<size_t>(head_size)) {
            return false;
        }

        // z, seen by the Sigmoid as rows of one head, holds heads * head size values per token
        const auto& z_ps = pm.at(z).get_partial_shape();
        // the gate operand of the Multiply is rows of one head, whichever side of the Sigmoid the Reshapes are
        const auto gate_input = root->input_value(root->input_value(0).get_node() == rms_node.get() ? 1 : 0);
        const auto& sigmoid_ps = gate_input.get_partial_shape();
        if (z_ps.rank().is_dynamic() || z_ps.size() < 2 || z_ps.size() > 3 || z_ps[z_ps.size() - 1].is_dynamic() ||
            z_ps[z_ps.size() - 1].get_length() != heads * head_size || (z_ps.size() == 3 && (z_ps[1].is_dynamic() || z_ps[1].get_length() != 1))) {
            return false;
        }
        if (sigmoid_ps.rank().is_dynamic() || sigmoid_ps[sigmoid_ps.size() - 1].is_dynamic() || sigmoid_ps[sigmoid_ps.size() - 1].get_length() != head_size) {
            return false;
        }
        // row r of the norm output is gated by row r of z: the Multiply must not broadcast either operand
        const auto& rms_out_ps = rms_node->get_output_partial_shape(0);
        if (!sigmoid_ps.same_scheme(rms_out_ps) || !root->get_output_partial_shape(0).same_scheme(rms_out_ps)) {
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
            result->set_friendly_name(reshape->get_friendly_name());
            replaced.push_back(reshape);
        }
        ov::copy_runtime_info(replaced, fused);
        if (result != fused) {
            ov::copy_runtime_info(replaced, result);
        }
        ov::replace_node(root, result);
        return true;
    };

    auto m = std::make_shared<Matcher>(mul, "FusePagedGatedDeltaNetNorm");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

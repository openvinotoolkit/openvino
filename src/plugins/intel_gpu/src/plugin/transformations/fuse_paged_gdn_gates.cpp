// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_paged_gdn_gates.hpp"

#include <memory>

#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {

FusePagedGatedDeltaNetGates::FusePagedGatedDeltaNetGates() {
    using namespace ov::pass::pattern;

    auto a = any_input();
    auto gate_bias = wrap_type<ov::op::v0::Constant>();
    // the callback reads the constants as NumPy-broadcast along the last axis
    auto add = wrap_type<ov::op::v1::Add>({a, gate_bias}, consumers_count(1), {{"auto_broadcast", "numpy"}});
    auto softplus = wrap_type<ov::op::v4::SoftPlus>({add}, consumers_count(1));
    auto gate_scale = wrap_type<ov::op::v0::Constant>();
    auto mul = wrap_type<ov::op::v1::Multiply>({softplus, gate_scale}, consumers_count(1), {{"auto_broadcast", "numpy"}});
    auto gate_reshape = optional<ov::op::v1::Reshape>({mul, any_input()}, consumers_count(1));

    auto b = any_input();
    auto sigmoid = wrap_type<ov::op::v0::Sigmoid>({b}, consumers_count(1));
    auto beta_reshape = optional<ov::op::v1::Reshape>({sigmoid, any_input()}, consumers_count(1));

    // the value input [tokens, value heads, head size] has a static head count
    const auto static_value_heads = [](const ov::Output<ov::Node>& output) {
        const auto& ps = output.get_node()->get_input_partial_shape(2);
        return ps.rank().is_static() && ps.size() >= 2 && ps[1].is_static();
    };
    auto gdn = wrap_type<ov::op::internal::PagedGatedDeltaNet>(
        {any_input(), any_input(), any_input(), any_input(), gate_reshape, beta_reshape, any_input(), any_input(), any_input(), any_input(), any_input()},
        static_value_heads);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto gdn_node = ov::as_type_ptr<ov::op::internal::PagedGatedDeltaNet>(m.get_match_root());
        OPENVINO_ASSERT(gdn_node, "FusePagedGatedDeltaNetGates: the match root is not a PagedGatedDeltaNet");
        // Per-key gates already contain the activation. The fused kernels apply it only to per-head gates.
        if (gdn_node->get_input_partial_shape(4).rank() != 2 || transformation_callback(gdn_node)) {
            return false;
        }
        // The kernels index gate_bias / gate_scale by value head, and a, b are [.., heads] in the heads axis. So the constants
        // must be one value per head along the last axis (the others 1), and must not broadcast a (which has the head count last).
        const auto heads = static_cast<size_t>(gdn_node->get_input_partial_shape(2)[1].get_length());
        const auto per_head_on_last_axis = [&](const std::shared_ptr<ov::Node>& constant, const std::shared_ptr<ov::Node>& activation) {
            const auto& cs = pm.at(constant).get_shape();
            const auto& ps = pm.at(activation).get_partial_shape();
            return !cs.empty() && cs.back() == heads && ov::shape_size(cs) == heads && ps.rank().is_static() && cs.size() <= ps.size() &&
                   ps[ps.size() - 1].is_static() && ps[ps.size() - 1].get_length() == static_cast<int64_t>(heads);
        };
        if (!per_head_on_last_axis(gate_bias, a)) {
            return false;
        }
        // the Multiply takes SoftPlus(Add(a, bias)), which has the shape of a, as the bias does not broadcast it
        if (!per_head_on_last_axis(gate_scale, a)) {
            return false;
        }
        // a and b take the place of the gate / beta inputs, which have the query's type
        const auto float_type = gdn_node->get_input_element_type(0);
        if (pm.at(a).get_element_type() != float_type || pm.at(b).get_element_type() != float_type) {
            return false;
        }

        // The raw projections take the place of the activations, through the same reshapes
        const auto raw_input = [&](const std::shared_ptr<ov::Node>& reshape_pattern, const std::shared_ptr<ov::Node>& raw) -> ov::Output<ov::Node> {
            const auto it = pm.find(reshape_pattern);
            if (it == pm.end()) {
                return pm.at(raw);
            }
            const auto reshape = it->second.get_node_shared_ptr();
            auto new_reshape = reshape->clone_with_new_inputs({pm.at(raw), reshape->input_value(1)});
            new_reshape->set_friendly_name(reshape->get_friendly_name());
            ov::copy_runtime_info(reshape, new_reshape);
            return new_reshape;
        };

        auto args = gdn_node->input_values();
        args[4] = raw_input(gate_reshape, a);
        args[5] = raw_input(beta_reshape, b);
        args.push_back(pm.at(gate_bias));
        args.push_back(pm.at(gate_scale));
        auto fused =
            std::make_shared<op::PagedGatedDeltaNetGated>(args, gdn_node->get_use_qk_l2norm(), gdn_node->get_q_l2_norm_eps(), gdn_node->get_k_l2_norm_eps());
        fused->set_friendly_name(gdn_node->get_friendly_name());
        ov::copy_runtime_info(
            {
                gdn_node,
                pm.at(add).get_node_shared_ptr(),
                pm.at(softplus).get_node_shared_ptr(),
                pm.at(mul).get_node_shared_ptr(),
                pm.at(sigmoid).get_node_shared_ptr(),
            },
            fused);
        ov::replace_node(gdn_node, fused);
        return true;
    };

    auto m = std::make_shared<Matcher>(gdn, "FusePagedGatedDeltaNetGates");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "move_paged_causal_conv1d_activation.hpp"

#include <memory>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {

namespace {

// The output is the input with unit dimensions inserted, so the elements keep their order.
bool inserts_unit_dims(const ov::PartialShape& in_ps, const ov::PartialShape& out_ps) {
    if (in_ps.rank().is_dynamic() || out_ps.rank().is_dynamic() || out_ps.size() <= in_ps.size()) {
        return false;
    }
    size_t in_idx = 0;
    for (const auto& dim : out_ps) {
        if (in_idx < in_ps.size() && dim.same_scheme(in_ps[in_idx])) {
            in_idx++;
        } else if (dim != 1) {
            return false;
        }
    }
    return in_idx == in_ps.size();
}

}  // namespace

MovePagedCausalConv1DActivationUp::MovePagedCausalConv1DActivationUp() {
    using namespace ov::pass::pattern;

    const auto inserts_unit_dims_only = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            return inserts_unit_dims(out.get_node()->get_input_partial_shape(0), out.get_partial_shape());
        },
        "inserts_unit_dims");

    auto conv = wrap_type<ov::op::internal::PagedCausalConv1D>(consumers_count(1));
    auto data_mov = wrap_type<ov::op::v0::Unsqueeze, ov::op::v1::Reshape>({conv, any_input()}, consumers_count(1) && inserts_unit_dims_only);
    auto activation = wrap_type<ov::op::v4::Swish, ov::op::v0::Sigmoid, ov::op::v0::Relu, ov::op::v0::Tanh>({data_mov});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto act = pm.at(activation).get_node_shared_ptr();
        const auto mov = pm.at(data_mov).get_node_shared_ptr();
        if (transformation_callback(act)) {
            return false;
        }

        const auto act_low = act->clone_with_new_inputs({pm.at(conv)});
        const auto mov_up = mov->clone_with_new_inputs({act_low, mov->input_value(1)});
        ov::copy_runtime_info(act, act_low);
        ov::copy_runtime_info(mov, mov_up);
        mov_up->set_friendly_name(act->get_friendly_name());
        ov::replace_node(act, mov_up);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(activation, "MovePagedCausalConv1DActivationUp"), callback);
}

}  // namespace ov::intel_gpu

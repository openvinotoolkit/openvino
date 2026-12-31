// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/paged_gated_delta_net.hpp"

#include <intel_gpu/primitives/paged_gated_delta_net.hpp>
#include <intel_gpu/primitives/mutable_data.hpp>

#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "plugin/transformations/fuse_recurrent_gated_delta_net.hpp"

namespace ov {
namespace op {
namespace internal {
using PagedGatedDeltaNet = ov::op::internal::PagedGatedDeltaNet;
using PagedGatedDeltaNetGated = ov::intel_gpu::op::PagedGatedDeltaNetGated;
}  // namespace internal
}  // namespace op
}  // namespace ov

namespace ov::intel_gpu {

template <typename Op>
static void create_paged_gated_delta_net(ProgramBuilder& p, const std::shared_ptr<Op>& op, bool fused_gate) {
    validate_inputs_count(op, {fused_gate ? size_t{13} : size_t{11}});

    auto inputs = p.GetInputInfo(op);
    const std::string layer_name = layer_type_name_ID(op);
    if (op->get_rt_info().count(recurrent_gdn_stateless) && !p.is_query_mode()) {
        OPENVINO_ASSERT(p.use_new_shape_infer(), "Stateless recurrent GDN requires new shape inference");
        const auto state_shape = op->get_input_shape(3);
        OPENVINO_ASSERT(state_shape.size() == 4 && state_shape[0] == 2,
                        "Stateless recurrent GDN requires separate initial and final state slots");
        const cldnn::layout state_layout(op->get_input_partial_shape(3),
                                        cldnn::element_type_to_data_type(op->get_input_element_type(3)),
                                        cldnn::format::bfyx);
        auto memory = p.get_engine().allocate_memory(state_layout);
        memory->fill(p.get_engine().get_service_stream());
        const auto state_id = layer_name + "_stateless_table";
        // Slot 0 remains zero; the kernel only writes the unused final snapshot in slot 1.
        p.add_primitive(*op, cldnn::mutable_data(state_id, memory));
        inputs[3] = cldnn::input_info(state_id);
    }
    cldnn::paged_gated_delta_net prim(layer_name, inputs, op->get_use_qk_l2norm(), op->get_q_l2_norm_eps(), op->get_k_l2_norm_eps());
    prim.fused_gate = fused_gate;

    const auto query_ps = op->get_input_partial_shape(0);
    const auto key_ps = op->get_input_partial_shape(1);
    const auto value_ps = op->get_input_partial_shape(2);

    if (query_ps.rank().is_static() && key_ps.rank().is_static() && value_ps.rank().is_static()) {
        const auto query_rank = query_ps.rank().get_length();
        const auto key_rank = key_ps.rank().get_length();
        const auto value_rank = value_ps.rank().get_length();

        if (query_rank >= 2 && key_rank >= 2 && value_rank >= 2) {
            const auto k_head_size_dim = key_ps[key_rank - 1];
            const auto v_head_size_dim = value_ps[value_rank - 1];
            const auto k_heads_num_dim = query_ps[query_rank - 2];
            const auto v_heads_num_dim = value_ps[value_rank - 2];

            if (k_head_size_dim.is_static()) {
                prim.k_head_size = k_head_size_dim.get_length();
            }
            if (v_head_size_dim.is_static()) {
                prim.v_head_size = v_head_size_dim.get_length();
            }
            if (k_heads_num_dim.is_static()) {
                prim.k_heads_num = k_heads_num_dim.get_length();
            }
            if (v_heads_num_dim.is_static()) {
                prim.v_heads_num = v_heads_num_dim.get_length();
            }
        }
        OPENVINO_ASSERT(prim.k_head_size > 0, "PagedGatedDeltaNet must have k_head_size > 0");
        OPENVINO_ASSERT(prim.v_head_size > 0, "PagedGatedDeltaNet must have v_head_size > 0");
        OPENVINO_ASSERT(prim.k_heads_num > 0, "PagedGatedDeltaNet must have k_heads_num > 0");
        OPENVINO_ASSERT(prim.v_heads_num > 0, "PagedGatedDeltaNet must have v_heads_num > 0");
    }

    prim.num_outputs = 1;
    p.add_primitive(*op, prim);
}

static void CreatePagedGatedDeltaNetOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::PagedGatedDeltaNet>& op) {
    create_paged_gated_delta_net(p, op, false);
}

static void CreatePagedGatedDeltaNetGatedOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::PagedGatedDeltaNetGated>& op) {
    create_paged_gated_delta_net(p, op, true);
}

REGISTER_FACTORY_IMPL(internal, PagedGatedDeltaNet);
REGISTER_FACTORY_IMPL(internal, PagedGatedDeltaNetGated);

}  // namespace ov::intel_gpu

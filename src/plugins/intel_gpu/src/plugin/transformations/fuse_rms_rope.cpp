// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_rms_rope.hpp"

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace ov::intel_gpu {

bool FuseRMSRoPE::run_on_model(const std::shared_ptr<ov::Model>& model) {
    size_t fused = 0;

    for (const auto& node : model->get_ordered_ops()) {
        auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(node);
        if (!rope || transformation_callback(rope)) {
            continue;
        }

        const auto& config = rope->get_config();

        if (rope->get_input_size() != 3 || config.gather_position_arg_id != 0 || config.is_qwen || config.is_chatglm || config.is_ltx_video ||
            config.is_interleaved || config.input_interleaved || config.output_trans0213 || config.support_2d_rope || config.support_3d_rope ||
            config.slice_start != 0 || config.slice_stop != 0 || rope->get_input_element_type(0) != ov::element::f16) {
            continue;
        }

        // Full- or partial-head RotateHalf: rope_opt reduces the head only on its 16-wide f16 path
        // (f16 cos/sin and rotary_ndims % 32 == 0).
        const auto& rope_shape = rope->get_input_partial_shape(0);
        if (rope_shape.rank().is_dynamic() || rope_shape.rank().get_length() != 4 || !rope_shape[3].is_static()) {
            continue;
        }
        const auto head_size = static_cast<size_t>(rope_shape[3].get_length());
        if (config.rotary_ndims == 0 || config.rotary_ndims > head_size || config.rotary_ndims % 32 != 0 ||
            rope->get_input_element_type(1) != ov::element::f16 || rope->get_input_element_type(2) != ov::element::f16) {
            continue;
        }

        // The RMSNorm either feeds RoPE directly (transpose already absorbed) or through a chain of
        // single-consumer Reshape/Transpose views that preserve the normalized last dimension (head_size).
        std::shared_ptr<ov::Node> cur = rope->get_input_node_shared_ptr(0);
        ov::NodeVector views;
        while (cur && !ov::is_type<ov::op::internal::RMS>(cur)) {
            if (cur->output(0).get_target_inputs().size() != 1) {
                cur.reset();
                break;
            }
            if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(cur)) {
                const auto& in_ps = reshape->get_input_partial_shape(0);
                const auto& out_ps = reshape->get_output_partial_shape(0);
                if (in_ps.rank().is_dynamic() || in_ps.rank().get_length() == 0 ||
                    !in_ps[in_ps.rank().get_length() - 1].is_static() ||
                    static_cast<size_t>(in_ps[in_ps.rank().get_length() - 1].get_length()) != head_size ||
                    out_ps.rank().is_dynamic() || out_ps.rank().get_length() == 0 ||
                    !out_ps[out_ps.rank().get_length() - 1].is_static() ||
                    static_cast<size_t>(out_ps[out_ps.rank().get_length() - 1].get_length()) != head_size) {
                    cur.reset();
                    break;
                }
            } else if (auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(cur)) {
                const auto& in_ps = transpose->get_input_partial_shape(0);
                const auto perm_const = ov::util::get_constant_from_source(transpose->input_value(1));
                if (!perm_const || in_ps.rank().is_dynamic()) {
                    cur.reset();
                    break;
                }
                const auto perm = perm_const->cast_vector<int64_t>();
                if (perm.empty() || perm.size() != static_cast<size_t>(in_ps.rank().get_length()) ||
                    perm.back() != static_cast<int64_t>(perm.size() - 1)) {
                    cur.reset();
                    break;
                }
            } else {
                cur.reset();
                break;
            }
            views.push_back(cur);
            cur = cur->get_input_node_shared_ptr(0);
        }
        auto rms = ov::as_type_ptr<ov::op::internal::RMS>(cur);

        if (!rms || !rms->get_elementwise_affine() || rms->get_input_size() != 2 || rms->output(0).get_target_inputs().size() != 1 ||
            rms->get_input_element_type(0) != ov::element::f16 || rms->get_output_element_type(0) != ov::element::f16 ||
            rms->get_input_element_type(1) != ov::element::f16) {
            continue;
        }

        const auto& rms_in_shape = rms->get_input_partial_shape(0);
        if (rms_in_shape.rank().is_dynamic() || rms_in_shape.rank().get_length() == 0) {
            continue;
        }
        const int64_t rms_rank = rms_in_shape.rank().get_length();
        if (!rms_in_shape[rms_rank - 1].is_static() || static_cast<size_t>(rms_in_shape[rms_rank - 1].get_length()) != head_size) {
            continue;
        }
        const int64_t rms_axis = rms->get_axis();
        if (rms_axis != -1 && rms_axis != rms_rank - 1) {
            continue;
        }

        const auto& gamma_shape = rms->get_input_partial_shape(1);
        if (!gamma_shape.is_static() || gamma_shape.size() == 0 || gamma_shape.size() > 4 ||
            gamma_shape.size() > static_cast<size_t>(rms_rank) ||
            static_cast<size_t>(gamma_shape[gamma_shape.size() - 1].get_length()) != head_size ||
            ov::shape_size(gamma_shape.to_shape()) != head_size) {
            continue;
        }

        const ov::Output<ov::Node> rope_data = !views.empty() ? views.front()->output(0) : rms->input_value(0);
        ov::OutputVector inputs{rope_data, rope->input_value(1), rope->input_value(2), rms->input_value(1)};
        auto fused_config = config;
        fused_config.head_size = head_size;
        auto fused_rope = std::make_shared<ov::op::internal::RoPE>(inputs, fused_config);
        fused_rope->set_friendly_name(rope->get_friendly_name());
        ov::copy_runtime_info({rms, rope}, fused_rope);
        if (!views.empty()) {
            views.back()->input(0).replace_source_output(rms->input_value(0));
        }
        fused_rope->get_rt_info()[fuse_rms_rope_epsilon_key] = static_cast<float>(rms->get_epsilon());

        ov::replace_node(rope, fused_rope);
        ++fused;
        GPU_DEBUG_TRACE_DETAIL << "[rms_rope] fused into " << fused_rope->get_friendly_name() << std::endl;
    }

    GPU_DEBUG_TRACE << "[rms_rope] fused " << fused << " RMSNorm + RoPE pairs" << std::endl;
    return fused > 0;
}

}  // namespace ov::intel_gpu

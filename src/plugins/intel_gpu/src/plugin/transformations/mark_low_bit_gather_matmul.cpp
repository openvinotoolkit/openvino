// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mark_low_bit_gather_matmul.hpp"

#include <cstdint>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"

namespace ov::intel_gpu {

bool MarkLowBitGatherMatmul::supports(const ov::op::internal::GatherMatmulCompressed& op, bool convert_to_f16) {
    using ov::op::v0::Constant;
    if (op.get_input_size() != 6) {
        return false;
    }
    const auto type = op.get_input_element_type(1);
    if (type != element::u1 && type != element::u2) {
        return false;
    }
    const auto weights = ov::as_type_ptr<Constant>(op.get_input_node_shared_ptr(1));
    const auto zp = ov::as_type_ptr<Constant>(op.get_input_node_shared_ptr(5));
    const auto scales = op.input_value(4);
    if (!weights || !zp || shape_size(zp->get_shape()) != 1 || op.get_input_partial_shape(3).is_dynamic() || shape_size(op.get_input_shape(3)) > 1 ||
        scales.get_partial_shape().is_dynamic()) {
        return false;
    }

    // Each expert and output row needs its own scale for each whole group of 64-value blocks.
    // Broadcast scales can have the right total size but imply a different group size.
    const auto& w = weights->get_shape();
    const auto shape = scales.get_shape();
    if (w.size() != 3 || shape.size() != 3 || shape[0] != w[0] || shape[1] != w[1] || shape[2] == 0 || w[2] % shape[2] != 0 || (w[2] / shape[2]) % 64 != 0) {
        return false;
    }

    // The kernels read either raw FP8 constant bytes or half-precision scales.
    const auto st = scales.get_element_type();
    const bool fp8 = st == element::f8e4m3 && ov::is_type<Constant>(scales.get_node());
    const bool becomes_f16 = st == element::f16 || (convert_to_f16 && (st == element::f32 || st == element::bf16));
    if (!fp8 && !becomes_f16) {
        return false;
    }
    if (type == element::u1) {
        return zp->get_element_type().is_real();
    }

    // Ternary kernels subtract exactly one. An integer cast would also accept 1.5.
    if (zp->cast_vector<double>()[0] != 1.0) {
        return false;
    }
    const auto* raw = static_cast<const uint8_t*>(weights->get_data_ptr());
    const size_t bytes = weights->get_byte_size();
    for (size_t i = 0; i < bytes; ++i) {
        if ((raw[i] & (raw[i] >> 1) & 0x55) != 0) {  // A two-bit code is 3.
            return false;
        }
    }
    return true;
}

bool MarkLowBitGatherMatmul::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(MarkLowBitGatherMatmul);
    for (const auto& node : model->get_ordered_ops()) {
        // The conversion matchers visit If / Loop bodies, so experts there need the marker as well.
        if (const auto sub_graph_node = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            if (sub_graph_node->get_transformations_allowed()) {
                for (size_t i = 0; i < sub_graph_node->get_internal_subgraphs_size(); ++i) {
                    run_on_model(sub_graph_node->get_function(i));
                }
            }
            continue;
        }
        const auto gm = ov::as_type_ptr<ov::op::internal::GatherMatmulCompressed>(node);
        if (!gm) {
            continue;
        }
        // A cloned or previously marked graph can carry the choice from a different precision policy.
        auto& info = gm->get_rt_info();
        info.erase("gpu_gathermatmul_u1");
        info.erase("gpu_gathermatmul_t1");
        if (supports(*gm, m_convert_to_f16)) {
            info[gm->get_input_element_type(1) == element::u1 ? "gpu_gathermatmul_u1" : "gpu_gathermatmul_t1"] = true;
        }
    }
    return false;
}

}  // namespace ov::intel_gpu

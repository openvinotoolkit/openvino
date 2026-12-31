// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "intel_gpu/op/swiglu_with_clamp.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/swiglu.hpp"

namespace ov::op::internal {
using GLUClamp = ov::intel_gpu::op::SwiGluWithClamp;
}

namespace ov::intel_gpu {

static void CreateGLUClampOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::GLUClamp>& op) {
    validate_inputs_count(op, {1});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    if (p.use_new_shape_infer()) {
        auto prim = cldnn::swiglu(primitive_name,
                                  inputs[0],
                                  (op->get_axis() < 0 ? op->get_input_partial_shape(0).size() + op->get_axis() : op->get_axis()),
                                  op->get_glu_stride(),
                                  op->get_glu_type(),
                                  op->get_gate_idx(),
                                  op->get_clamp_min(),
                                  op->get_clamp_max(),
                                  op->get_swiglu_beta(),
                                  op->get_up_add_val(),
                                  cldnn::tensor(),
                                  op->get_scale_factor());
        prim.output_data_types = get_output_data_types(op);
        p.add_primitive(*op, prim);
    } else {
        auto prim = cldnn::swiglu(primitive_name,
                                  inputs[0],
                                  (op->get_axis() < 0 ? op->get_input_partial_shape(0).size() + op->get_axis() : op->get_axis()),
                                  op->get_glu_stride(),
                                  op->get_glu_type(),
                                  op->get_gate_idx(),
                                  op->get_clamp_min(),
                                  op->get_clamp_max(),
                                  op->get_swiglu_beta(),
                                  op->get_up_add_val(),
                                  tensor_from_dims(op->get_output_shape(0)),
                                  op->get_scale_factor());
        prim.output_data_types = get_output_data_types(op);
        p.add_primitive(*op, prim);
    }
}

REGISTER_FACTORY_IMPL(internal, GLUClamp);

}  // namespace ov::intel_gpu

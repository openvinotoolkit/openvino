// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/grid_sample.hpp"

#include "intel_gpu/plugin/program_builder.hpp"
#include "openvino/op/grid_sample.hpp"

namespace ov::intel_gpu {

namespace {

void CreateGridSampleOp(ProgramBuilder& p, const std::shared_ptr<ov::op::v9::GridSample>& op) {
    validate_inputs_count(op, {2});
    OPENVINO_ASSERT(op->get_input_partial_shape(0).rank().compatible(4), "[GPU] GridSample supports only 4D input, got ", op->get_input_partial_shape(0));

    const cldnn::grid_sample grid_sample_prim(layer_type_name_ID(op), p.GetInputInfo(op), op->get_attributes());

    p.add_primitive(*op, grid_sample_prim);
}

}  // namespace

REGISTER_FACTORY_IMPL(v9, GridSample);

}  // namespace ov::intel_gpu

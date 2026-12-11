// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/recurrent_cache_replay.hpp"
#include "openvino/op/replay.hpp"

namespace ov::intel_gpu {
static void CreateGatedDeltaNetReplayOp(ProgramBuilder& builder, const std::shared_ptr<ov::op::internal::GatedDeltaNetReplay>& op) {
    validate_inputs_count(op, {12});
    builder.add_primitive(*op,
                          cldnn::recurrent_cache_replay(layer_type_name_ID(op),
                                                        builder.GetInputInfo(op),
                                                        0,
                                                        op->get_grouped_heads()));
}
static void CreateCausalConv1DReplayOp(ProgramBuilder& builder, const std::shared_ptr<ov::op::internal::CausalConv1DReplay>& op) {
    validate_inputs_count(op, {5});
    const auto history = op->get_input_partial_shape(1)[3].get_length() - 1;
    builder.add_primitive(*op, cldnn::recurrent_cache_replay(layer_type_name_ID(op), builder.GetInputInfo(op), history));
}
REGISTER_FACTORY_IMPL(internal, GatedDeltaNetReplay);
REGISTER_FACTORY_IMPL(internal, CausalConv1DReplay);
}  // namespace ov::intel_gpu

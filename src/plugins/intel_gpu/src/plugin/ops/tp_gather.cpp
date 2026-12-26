// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/tp_gather.hpp"

#include "openvino/core/validation_util.hpp"
#include "openvino/op/collective_gather.hpp"

namespace ov::intel_gpu {

static void CreateCollectiveGatherOp(ProgramBuilder& p,
                                     const std::shared_ptr<ov::op::internal::CollectiveGather>& op) {
    validate_inputs_count(op, {1});
    OPENVINO_ASSERT(op->get_group_id() == 0,
                    "[GPU][TP] CollectiveGather ", op->get_friendly_name(), ": only collective group 0 is supported, got ", op->get_group_id());
    auto inputs = p.GetInputInfo(op);
    std::string layerName = layer_type_name_ID(op);

    // Counted from the front: static layouts are padded to 4D at the back, where -1 would land on a padding axis.
    const auto input_rank = op->get_input_partial_shape(0).rank();
    OPENVINO_ASSERT(input_rank.is_static(), "[GPU][TP] CollectiveGather ", op->get_friendly_name(), ": the input rank must be static");
    const auto axis = static_cast<int64_t>(ov::util::try_normalize_axis(op->get_axis(), input_rank, *op));

    auto prim = cldnn::tp_gather(layerName,
                                 inputs[0],
                                 op->get_collective_id(),
                                 op->get_group_rank(),
                                 op->get_group_size(),
                                 axis);

    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, CollectiveGather);

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/tp_allreduce.hpp"

#include "openvino/op/collective_all_reduce.hpp"

namespace ov::intel_gpu {

static void CreateCollectiveAllReduceOp(ProgramBuilder& p,
                                        const std::shared_ptr<ov::op::internal::CollectiveAllReduce>& op) {
    validate_inputs_count(op, {1});
    OPENVINO_ASSERT(op->get_group_id() == 0,
                    "[GPU][TP] CollectiveAllReduce ", op->get_friendly_name(), ": only collective group 0 is supported, got ", op->get_group_id());
    auto inputs = p.GetInputInfo(op);
    std::string layerName = layer_type_name_ID(op);

    auto prim = cldnn::tp_allreduce(layerName,
                                    inputs[0],
                                    op->get_collective_id(),
                                    op->get_group_rank(),
                                    op->get_group_size());

    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, CollectiveAllReduce);

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry/predicates.hpp"
#include "registry.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "concatenation_inst.h"
#include "primitive_inst.h"

#if OV_GPU_WITH_ONEDNN
    #include "impls/onednn/concatenation_onednn.hpp"
#endif

namespace ov::intel_gpu {

using namespace cldnn;

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<concatenation>::get_implementations() {
    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::ConcatenationImplementationManager, shape_types::static_shape, not_in_shape_flow())
        OV_GPU_GET_INSTANCE_OCL(concatenation, shape_types::static_shape,
            [](const program_node& node) {
                if (!not_in_shape_flow()(node))
                    return false;
                // concatenation_gpu_channels_last is the only OCL concat kernel for bzyxf; it handles the
                // feature axis of unpadded bzyxf tensors with matching input/output types only.
                const auto& out = node.get_output_layout();
                if (out.format != format::bzyxf)
                    return true;
                const auto rank = static_cast<int64_t>(out.get_rank());
                const auto axis = node.as<concatenation>().get_primitive()->axis;
                if ((axis < 0 ? axis + rank : axis) != 1 || out.data_padding)
                    return false;
                for (const auto& dep : node.get_dependencies()) {
                    const auto& in = dep.first->get_output_layout(false, dep.second);
                    if (in.format != out.format || in.data_padding || in.data_type != out.data_type)
                        return false;
                }
                // The kernel has no fused-op support; only a single activation is applied through legacy activations.
                const auto& fused = node.get_fused_primitives();
                return fused.empty() || (fused.size() == 1 && fused[0].is_type<activation>() && fused[0].deps.empty());
        })
        OV_GPU_GET_INSTANCE_OCL(concatenation, shape_types::dynamic_shape, not_in_shape_flow())
        OV_GPU_GET_INSTANCE_CPU(concatenation, shape_types::static_shape, in_shape_flow())
        OV_GPU_GET_INSTANCE_CPU(concatenation, shape_types::dynamic_shape, in_shape_flow())
    };

    return impls;
}

}  // namespace ov::intel_gpu

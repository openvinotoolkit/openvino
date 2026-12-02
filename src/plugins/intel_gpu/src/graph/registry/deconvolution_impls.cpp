// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry.hpp"
#include "intel_gpu/primitives/deconvolution.hpp"
#include "deconvolution_inst.h"
#include "primitive_inst.h"

#if OV_GPU_WITH_ONEDNN
    #include "impls/onednn/deconvolution_onednn.hpp"
#endif

namespace ov::intel_gpu {

using namespace cldnn;

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<deconvolution>::get_implementations() {
    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::DeconvolutionImplementationManager, shape_types::static_shape)
        OV_GPU_GET_INSTANCE_OCL(deconvolution, shape_types::static_shape)
        OV_GPU_GET_INSTANCE_OCL(deconvolution, shape_types::dynamic_shape,
            [](const program_node& node) {
                if (node.can_use(impl_types::onednn))
                    return false;
                const auto& deconv_node = node.as<deconvolution>();
                // SAME_UPPER/SAME_LOWER pads depend on the runtime shapes, but the shape-agnostic kernels have them in the JIT.
                const auto auto_pad = deconv_node.get_primitive()->auto_pad;
                if (auto_pad == ov::op::PadType::SAME_UPPER || auto_pad == ov::op::PadType::SAME_LOWER)
                    return false;
                // The filter dims are in the JIT as well, so runtime weights must have a static shape.
                if (deconv_node.weights().get_output_layout().is_dynamic())
                    return false;
                // Grouped deconvolutions use the shape-agnostic reference kernel.
                if (deconv_node.get_primitive()->groups > 1)
                    return true;
                // Non-grouped ones only take the shape-agnostic path when the blocked fsv16 kernel accepts them
                // (static X and fused inputs); the reference kernel would be far slower than the static kernels.
                const auto& in = node.get_input_layout(0);
                const auto& out = node.get_output_layout(0);
                if (in.format != format::b_fs_yx_fsv16 || out.format != format::b_fs_yx_fsv16)
                    return false;
                const auto& in_shape = in.get_partial_shape();
                const auto& out_shape = out.get_partial_shape();
                const bool static_x = in_shape.size() == 3 ||
                                      (in_shape.size() == 4 && in_shape[3].is_static() && out_shape[3].is_static());
                if (!static_x)
                    return false;
                for (size_t i = 1; i < node.get_dependencies().size(); i++) {
                    if (node.get_input_layout(i).is_dynamic())
                        return false;
                }
                return true;
        })
    };

    return impls;
}

}  // namespace ov::intel_gpu

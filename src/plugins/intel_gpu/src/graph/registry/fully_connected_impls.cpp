// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_inst.h"
#include "registry.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/runtime/device.hpp"

#if OV_GPU_WITH_OCL && defined(OV_GPU_WITH_OCL_RT)
#    include "impls/ocl_v2/gguf/fc_gguf_opt.hpp"
#endif

#if OV_GPU_WITH_ONEDNN
    #include "impls/onednn/fully_connected_onednn.hpp"
#endif
#if OV_GPU_WITH_OCL
    #include "impls/ocl_v2/ternocl_int2/fully_connected_ternocl_int2.hpp"
#endif

#if OV_GPU_WITH_CM
    #include "impls/cm/fully_connected_woq_u2.hpp"
#endif

namespace ov::intel_gpu {

using namespace cldnn;

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<fully_connected>::get_implementations() {
    // The OpenCL kernels subtract the zero point before scaling only (see prepare_quantization)
    static const auto ocl_supports_weights_layout = [](const program_node& node) {
        const auto& prim = node.as<fully_connected>().get_primitive();
        return prim->weights_transposed && prim->weights_layout != ov::intel_gpu::op::FcWeightsLayout::GNK &&
               !prim->decompression_zero_point_after_scale;
    };
    // A fused Hadamard input transform is applied only by the TernOCL impl.
    static const auto no_hadamard_input = [](const program_node& node) {
        return node.as<fully_connected>().get_primitive()->hadamard_block == 0;
    };
    static const auto gguf_supports_weights = [](const program_node& node) {
        const auto& weights = node.get_input_layout(1);
        if (!ocl_supports_weights_layout(node) || !no_hadamard_input(node) ||
            !node.get_dependency(1).is_constant() || weights.is_dynamic())
            return false;
        const auto shape = weights.get_shape();
        return shape.size() == 2 && shape[0] != 0 && shape[1] != 0;
    };

    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
#if OV_GPU_WITH_OCL && defined(OV_GPU_WITH_OCL_RT)
        OV_GPU_CREATE_INSTANCE_OCL(ocl::FCGGUFOpt, shape_types::static_shape, gguf_supports_weights)
        OV_GPU_CREATE_INSTANCE_OCL(ocl::FCGGUFOpt, shape_types::dynamic_shape, gguf_supports_weights)
#endif
        OV_GPU_CREATE_INSTANCE_OCL(cldnn::ocl::TernoclInt2FCImplementationManager, shape_types::dynamic_shape)
        OV_GPU_CREATE_INSTANCE_OCL(cldnn::ocl::TernoclInt2FCImplementationManager, shape_types::static_shape)
        OV_GPU_CREATE_INSTANCE_CM(cm::FullyConnectedWoqU2ImplementationManager, shape_types::any)
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::FullyConnectedImplementationManager, shape_types::static_shape)
        // On Intel GPUs oneDNN implements a matmul with runtime dims only with a reference kernel, so the
        // shape-agnostic impl gives no benefit over the per-shape static impls there.
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::FullyConnectedImplementationManager, shape_types::dynamic_shape,
            [](const program_node& node) {
                return node.get_program().get_engine().get_device_info().vendor_id != INTEL_VENDOR_ID;
        })
        OV_GPU_GET_INSTANCE_OCL(fully_connected, shape_types::static_shape,
            [](const program_node& node) {
                return !element::is_gguf_block(node.get_input_layout(1).data_type) &&
                       ocl_supports_weights_layout(node) && no_hadamard_input(node);
        })
        OV_GPU_GET_INSTANCE_OCL(fully_connected, shape_types::dynamic_shape,
            [](const program_node& node) {
                if (node.can_use(impl_types::onednn))
                    return false;
                if (element::is_gguf_block(node.get_input_layout(1).data_type))
                    return false;
                if (!ocl_supports_weights_layout(node) || !no_hadamard_input(node))
                    return false;
                return node.get_output_pshape().size() <= 3;
        })
    };

    return impls;
}

}  // namespace ov::intel_gpu

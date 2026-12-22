// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry.hpp"
#include "intel_gpu/primitives/gemm.hpp"
#include "intel_gpu/runtime/device.hpp"
#include "primitive_inst.h"

#if OV_GPU_WITH_ONEDNN
    #include "impls/onednn/gemm_onednn.hpp"
#endif

namespace ov::intel_gpu {

using namespace cldnn;

namespace {

struct DynamicGemmOclImplementationManager : ImplementationManager {
    explicit DynamicGemmOclImplementationManager(std::shared_ptr<ImplementationManager> manager)
        : ImplementationManager(impl_types::ocl, shape_types::dynamic_shape),
          m_manager(std::move(manager)) {}

    static const ov::DiscreteTypeInfo& get_type_info_static() {
        static ov::DiscreteTypeInfo type_info_static{"ocl::gemm_dynamic"};
        type_info_static.hash();
        return type_info_static;
    }

    const ov::DiscreteTypeInfo& get_type_info() const override {
        return get_type_info_static();
    }

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override {
        return m_manager->create_impl(node, params);
    }

    bool validate_impl(const program_node& node) const override {
        return m_manager->validate(node);
    }

    bool support_shapes(const kernel_impl_params& params) const override {
        const auto& node = params.get_program().get_node(params.desc->id);
        for (size_t i = 0; i < params.input_layouts.size(); ++i) {
            const auto& declared_padding = node.get_input_layout(i).data_padding;
            if (!declared_padding.is_dynamic() && declared_padding != params.get_input_layout(i).data_padding) {
                return false;
            }
        }
        return true;
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        return m_manager->query_formats(node);
    }

private:
    std::shared_ptr<ImplementationManager> m_manager;
};

}  // namespace

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<gemm>::get_implementations() {
    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::GemmImplementationManager, shape_types::static_shape)
        // Intel GPUs use a reference kernel for oneDNN matmul with runtime dimensions.
        OV_GPU_CREATE_INSTANCE_ONEDNN(onednn::GemmImplementationManager, shape_types::dynamic_shape,
            [](const program_node& node) {
                return node.get_program().get_engine().get_device_info().vendor_id != INTEL_VENDOR_ID;
        })
        OV_GPU_GET_INSTANCE_OCL(gemm, shape_types::static_shape)
        std::make_shared<DynamicGemmOclImplementationManager>(
            implementation_map<gemm>::get(impl_types::ocl, shape_types::dynamic_shape))
    };

    return impls;
}

}  // namespace ov::intel_gpu

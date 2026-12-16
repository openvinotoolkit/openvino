// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "registry/implementation_manager.hpp"

namespace ov::intel_gpu::ocl {

class FCGGUFOpt : public cldnn::ImplementationManager {
public:
    OV_GPU_PRIMITIVE_IMPL("ocl::fc_gguf::opt")
    explicit FCGGUFOpt(cldnn::shape_types shape_type, cldnn::ValidateFunc validate = nullptr)
        : ImplementationManager(cldnn::impl_types::ocl, shape_type, std::move(validate)) {}

    [[nodiscard]] bool validate_impl(const cldnn::program_node& node) const override;
    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> create_impl(const cldnn::program_node& node,
                                                                     const RuntimeParams& params) const override;
};

}  // namespace ov::intel_gpu::ocl
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "registry/implementation_manager.hpp"

namespace cldnn {
class engine;
}

namespace ov::intel_gpu::ocl {

bool can_execute_gguf_prefill(const cldnn::engine& engine,
                              size_t rows,
                              size_t channels,
                              size_t width,
                              element::Type weight_type = element::ggufq4k);

class FCGGUFOpt : public cldnn::ImplementationManager {
public:
    OV_GPU_PRIMITIVE_IMPL("ocl::fc_gguf::opt")
    explicit FCGGUFOpt(cldnn::shape_types shape_type, cldnn::ValidateFunc validate = nullptr)
        : ImplementationManager(cldnn::impl_types::ocl, shape_type, std::move(validate)) {}

    [[nodiscard]] static bool supports_binary_epilogue(const cldnn::program_node& node);
    [[nodiscard]] bool validate_impl(const cldnn::program_node& node) const override;
    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> create_impl(const cldnn::program_node& node,
                                                                     const RuntimeParams& params) const override;
};

}  // namespace ov::intel_gpu::ocl
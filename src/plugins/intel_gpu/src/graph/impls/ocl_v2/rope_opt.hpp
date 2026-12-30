// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct RopeOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::rope::opt")
    // Its kernels use sub-group built-ins only for the fused RMSNorm of small heads, and only on a device with
    // sub-groups (use_rms_sub_group() in rope_opt.cpp), so it also runs on a device without sub-groups.
    bool requires_sub_groups() const override {
        return false;
    }
    explicit RopeOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::bf16,
        };

        const auto& in0_layout = node.get_input_layout(0);
        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        return one_of(in0_layout.data_type, supported_types) && one_of(out_layout.data_type, supported_types);
    }
};

}  // namespace ov::intel_gpu::ocl

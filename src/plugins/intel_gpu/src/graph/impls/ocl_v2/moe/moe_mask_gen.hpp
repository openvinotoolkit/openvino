// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <utility>

#include "intel_gpu/primitives/moe_mask_gen.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct MoeMaskGenRef : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::moe_mask_gen::ref")
    explicit MoeMaskGenRef(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_types = {
            ov::element::f32,
            ov::element::i32,
            ov::element::i64,
        };

        static constexpr int32_t max_supported_experts = 1024;

        if (node.has_fused_primitives()) {
            return false;
        }

        const auto desc = node.get_kernel_impl_params()->typed_desc<moe_mask_gen>();
        if (desc->num_total_experts <= 0 || desc->num_total_experts > max_supported_experts || desc->num_experts_per_token <= 0) {
            return false;
        }

        const auto& info = node.get_kernel_impl_params()->get_device_info();
        if (info.max_work_group_size < 16) {
            return false;
        }

        const auto num_experts = static_cast<size_t>(desc->num_total_experts);
        const size_t min_scatter_slm = (16 + 2 * num_experts) * sizeof(int32_t);
        const size_t hist_slm = 4 * num_experts * sizeof(int32_t);
        const size_t single_slm = (512 + 2 * num_experts) * sizeof(int32_t);
        if (std::max({min_scatter_slm, hist_slm, single_slm}) > info.max_local_mem_size) {
            return false;
        }

        const auto& in0_layout = node.get_input_layout(0);
        const auto& out_layout = node.get_output_layout(0);
        const auto& in_pshape = in0_layout.get_partial_shape();

        if (in_pshape.rank().is_dynamic() || in_pshape.size() < 2) {
            return false;
        }

        if (in0_layout.data_padding || out_layout.data_padding) {
            return false;
        }

        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        return one_of(in0_layout.data_type, supported_types) && one_of(out_layout.data_type, supported_types);
    }
};

}  // namespace ov::intel_gpu::ocl

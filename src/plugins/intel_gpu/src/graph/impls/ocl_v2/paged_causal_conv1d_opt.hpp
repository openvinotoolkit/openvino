// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "intel_gpu/primitives/activation.hpp"
#include "paged_causal_conv1d_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct PagedCausalConv1DOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_causal_conv1d::opt")
    // Its kernels use no sub-group built-ins, so it also runs on a device without sub-groups.
    bool requires_sub_groups() const override {
        return false;
    }
    explicit PagedCausalConv1DOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<paged_causal_conv1d>());
        // Only element-wise activations can be fused into the kernels.
        for (const auto& fused : node.get_fused_primitives()) {
            if (!fused.is_type<activation>()) {
                return false;
            }
        }
        // The opt kernel uses the state window as the tap count; dilated convolutions fall back to the ref kernel.
        if (node.as<paged_causal_conv1d>().get_primitive()->dilation != 1) {
            return false;
        }

        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_real_types = {
            ov::element::f16,
            ov::element::f32,
        };

        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            const auto& in_layout = node.get_input_layout(i);
            if (!one_of(in_layout.format, supported_fmts)) {
                return false;
            }

            if (i <= paged_causal_conv1d::CONV_BIAS) {
                if (!one_of(in_layout.data_type, supported_real_types)) {
                    return false;
                }
            } else if (in_layout.data_type != ov::element::i32) {
                return false;
            }
        }

        const auto& out_layout = node.get_output_layout(0);
        return one_of(out_layout.format, supported_fmts) && one_of(out_layout.data_type, supported_real_types);
    }
};

}  // namespace ov::intel_gpu::ocl

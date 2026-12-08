// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "utils/kernel_generator.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

struct SliceScatter : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::slice_scatter")
    explicit SliceScatter(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        // The opt kernel is compiled with SIMD_SIZE 16 (slice_scatter.cpp), and the manager picks between the opt and
        // ref kernels internally, so the whole manager is rejected on devices that cannot run it.
        if (!supports_sub_group_size(node, 16)) {
            return false;
        }
        static constexpr std::array supported_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::i32,
            ov::element::i64,
            ov::element::i8,
            ov::element::u8,
        };

        static constexpr std::array supported_fmts = {
            format::bfyx,
            format::bfzyx,
        };

        const auto& in0_layout = node.get_input_layout(0);
        const auto& out_layout = node.get_output_layout(0);

        if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        if (out_layout.get_rank() > 5) {
            return false;
        }

        return !node.has_fused_primitives();
    }
};

}  // namespace ov::intel_gpu::ocl

// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "group_normalization_base.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

struct GroupNormalizationBfyxOpt : public GroupNormalizationBase {
    OV_GPU_PRIMITIVE_IMPL("ocl::group_norm::bfyx_opt")
    // Its kernels use no sub-group built-ins, so it also runs on a device without sub-groups.
    bool requires_sub_groups() const override {
        return false;
    }
    explicit GroupNormalizationBfyxOpt(shape_types shape_type, ValidateFunc vf = nullptr) : GroupNormalizationBase(shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_input_fmts = {
            format::bfyx,
            format::bfzyx,
        };

        static constexpr std::array supported_output_fmts = {
            format::bfyx,
            format::bfzyx,
            format::b_fs_yx_fsv16,
        };

        static constexpr std::array supported_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::u8,
            ov::element::i8,
        };

        const auto& in0_layout = node.get_input_layout(0);
        const auto& out_layout = node.get_output_layout(0);
        if (!supports_group_normalization_work_group_collectives(node.get_program().get_engine().get_device_info())) {
            return false;
        }

        if (!one_of(in0_layout.format, supported_input_fmts) || !one_of(out_layout.format, supported_output_fmts)) {
            return false;
        }

        if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        return fused_ops_are_one_of<eltwise, activation, reorder>(node.get_fused_primitives());
    }
};

}  // namespace ov::intel_gpu::ocl

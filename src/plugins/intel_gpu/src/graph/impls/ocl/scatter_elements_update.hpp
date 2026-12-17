// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "scatter_elements_update_inst.h"
namespace cldnn {
namespace ocl {

struct ScatterElementsUpdateImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::scatter_elements_update")
    ScatterElementsUpdateImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    bool validate_impl(const program_node& node) const override {
        static const std::vector<format> supported_fmts = {format::bfyx,
                                                           format::b_fs_yx_fsv16,
                                                           format::b_fs_yx_fsv32,
                                                           format::bs_fs_yx_bsv16_fsv16,
                                                           format::bs_fs_yx_bsv32_fsv16,
                                                           format::bs_fs_yx_bsv16_fsv32,
                                                           format::bs_fs_yx_bsv32_fsv32,
                                                           format::bfzyx,
                                                           format::b_fs_zyx_fsv16,
                                                           format::b_fs_zyx_fsv32,
                                                           format::bs_fs_zyx_bsv16_fsv32,
                                                           format::bs_fs_zyx_bsv16_fsv16,
                                                           format::bs_fs_zyx_bsv32_fsv32,
                                                           format::bs_fs_zyx_bsv32_fsv16,
                                                           format::bfwzyx};

        static const std::vector<ov::element::Type_t> supported_in_types = {ov::element::f32, ov::element::f16, ov::element::i32};

        static const std::vector<ov::element::Type_t> supported_out_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::i32,
            ov::element::i8,
            ov::element::u8,
        };

        const auto& in0_layout = node.get_input_layout(0);
        const auto& in1_layout = node.get_input_layout(1);
        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        const auto& in2_layout = node.get_input_layout(2);
        const auto mode = node.as<scatter_elements_update>().get_primitive()->mode;
        const bool bf16_reduction = in0_layout.data_type == ov::element::bf16 && in2_layout.data_type == ov::element::bf16;
        const bool bf16_allowed = mode == ov::op::v12::ScatterElementsUpdate::Reduction::NONE || (bf16_reduction && in1_layout.data_type == ov::element::i32);
        auto is_supported_type = [&](ov::element::Type_t type, const std::vector<ov::element::Type_t>& types) {
            return one_of(type, types) || (bf16_allowed && type == ov::element::bf16);
        };

        if (!is_supported_type(in0_layout.data_type, supported_in_types) || !one_of(in1_layout.data_type, supported_in_types) ||
            (in2_layout.data_type == ov::element::bf16 && !bf16_allowed)) {
            return false;
        }

        return is_supported_type(out_layout.data_type, supported_out_types);
    }
};

}  // namespace ocl
}  // namespace cldnn

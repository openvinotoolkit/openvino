// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "impls/onednn/utils.hpp"
#include "reorder_inst.h"
#include "registry/implementation_manager.hpp"

#include <memory>
namespace cldnn {
namespace onednn {

struct ReorderImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("onednn::reorder")
    ReorderImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::onednn, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    std::unique_ptr<primitive_impl> create_impl(const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<reorder>());

        static const std::vector<format::type> intel_supported_formats = {
            format::bfyx,
            format::bfzyx,
            format::byxf,
            format::b_fs_zyx_fsv16,
            format::b_fs_yx_fsv16,
            format::b_fs_yx_fsv32,
            format::bs_fs_zyx_bsv8_fsv4,
            format::bs_fs_yx_bsv8_fsv4,
            format::bs_fs_yx_bsv16_fsv4,
            format::bs_fs_zyx_bsv16_fsv4,
            format::bs_fs_yx_bsv16_fsv2,
            format::bs_fs_zyx_bsv16_fsv2,
            format::bs_fs_zyx_bsv8_fsv2,
            format::bs_fs_yx_bsv8_fsv2,
            format::bs_fs_zyx_bsv16_fsv16,
            format::bs_fs_yx_bsv16_fsv16,
            format::bs_fs_yx_bsv16_fsv32,
            format::bs_fs_zyx_bsv32_fsv16,
            format::bs_fs_yx_bsv32_fsv16,
            format::bs_fs_zyx_bsv32_fsv32,
            format::bs_fs_yx_bsv32_fsv32,
        };
        static const std::vector<format::type> nvidia_supported_formats = {
            format::bfyx,
            format::bfzyx,
            format::byxf,
        };

        const auto& input_layout = node.get_input_layout(0);
        const auto& output_layout = node.get_output_layout(0);

        auto input_fmt = input_layout.format;
        auto output_fmt = output_layout.format;

        auto in_dt = input_layout.data_type;
        auto out_dt = output_layout.data_type;

        const auto& config = node.get_program().get_config();
        const auto& info = node.get_program().get_engine().get_device_info();
        const bool is_nvidia = info.vendor_id == NVIDIA_VENDOR_ID;
        if (!config.get_use_onednn()) {
            return false;
        }

        // custom layout is requested by onednn only, so we ignore other checks
        if (output_fmt == format::custom) {
            return true;
        }

        if (!is_nvidia && (!info.supports_immad || info.arch == gpu_arch::unknown)) {
            return false;
        }

        const auto& reorder_node = node.as<reorder>();
        // oneDNN reorder has no mean / per-feature subtract support
        if (reorder_node.has_mean() || !reorder_node.get_primitive()->subtract_per_feature.empty()) {
            return false;
        }

        const auto& supported_formats = is_nvidia ? nvidia_supported_formats : intel_supported_formats;
        if (!one_of(input_fmt.value, supported_formats) || !one_of(output_fmt.value, supported_formats)) {
            return false;
        }

        // onednn doesn't support paddings
        if (!is_supported_pad_for_reorder(input_layout) || !is_supported_pad_for_reorder(output_layout)) {
            return false;
        }

        // Native impl works faster for this type of reorder
        if (!is_nvidia && input_fmt == format::bfyx && output_fmt == format::bfyx) {
            return false;
        }

        // onednn reorder doesn't support different number of dimensions in input and output layouts
        if (input_fmt.dimension() != output_fmt.dimension()) {
            return false;
        }

        if (in_dt == data_types::u16 || in_dt == data_types::u32 || in_dt == data_types::i16 || in_dt == data_types::i64 || out_dt == data_types::u16
            || out_dt == data_types::u32 || out_dt == data_types::i16 || out_dt == data_types::i64) {
            return false;
        }

        if (is_nvidia) {
            if (!one_of(in_dt, {data_types::f32, data_types::f16, data_types::bf16, data_types::i8, data_types::u8}) ||
                !one_of(out_dt, {data_types::f32, data_types::f16, data_types::bf16, data_types::i8, data_types::u8})) {
                return false;
            }

            const bool has_lower_batch_padding = input_layout.data_padding._lower_size[0] != 0 ||
                                                 output_layout.data_padding._lower_size[0] != 0;
            if (has_lower_batch_padding && !node.get_program().get_engine().use_unified_shared_memory()) {
                return false;
            }

            if ((in_dt == data_types::i8 && out_dt == data_types::u8) ||
                (in_dt == data_types::u8 && out_dt == data_types::i8)) {
                return false;
            }

            if (data_type_traits::is_floating_point(in_dt) && !data_type_traits::is_floating_point(out_dt)) {
                return false;
            }

            return true;
        }

        // For mixed precision case, oneDNN is slower than clDNN
        if (input_fmt == format::b_fs_yx_fsv16 && data_type_traits::is_i8_u8(in_dt)) {
            return false;
        }
        if (output_fmt == format::b_fs_yx_fsv16 && data_type_traits::is_i8_u8(in_dt)) {
            return false;
        }
        return output_fmt != format::bfyx || out_dt != data_types::f32;
    }

    static bool is_supported_pad_for_reorder(const layout& layout) {
        // check to support the batch/spatial pad for onednn.
        if (!is_supported_pad(layout)) {
            return false;
        }

        // Check feature pad
        const auto& pad = layout.data_padding;
        bool no_feature_padding = true;
        no_feature_padding &= (pad._lower_size[1] == 0);
        no_feature_padding &= (pad._upper_size[1] == 0);

        return no_feature_padding;
    }
};

}  // namespace onednn
}  // namespace cldnn

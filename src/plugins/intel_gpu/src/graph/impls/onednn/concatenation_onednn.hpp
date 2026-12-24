// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "concatenation_inst.h"
#include "impls/onednn/utils.hpp"
#include "registry/implementation_manager.hpp"

#include <memory>
namespace cldnn {
namespace onednn {

struct ConcatenationImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("onednn::concat")
    ConcatenationImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::onednn, shape_type, vf) {}

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<concatenation>());
        const auto& config = node.get_program().get_config();
        const auto& info = node.get_program().get_engine().get_device_info();
        if (!info.supports_immad || info.arch == gpu_arch::unknown || !config.get_use_onednn()) {
            return false;
        }

        // oneDNN classifies DNNL_ARG_MULTIPLE_SRC + i as an attribute argument once i sets the
        // DNNL_ARG_ATTR_PRECOMPUTED_REDUCTIONS bit, so a concat with more sources than that bit's
        // value fails oneDNN's argument count check at execution time.
        constexpr size_t max_onednn_inputs = DNNL_ARG_ATTR_PRECOMPUTED_REDUCTIONS;
        static_assert(DNNL_ARG_MULTIPLE_SRC % (2 * max_onednn_inputs) == 0,
                      "the first colliding source index equals the flag value only while the "
                      "DNNL_ARG_MULTIPLE_SRC base leaves that bit and all lower bits clear");
        if (node.get_inputs_count() > max_onednn_inputs) {
            return false;
        }

        static const std::vector<ov::element::Type_t> supported_types = { ov::element::f16, ov::element::bf16, ov::element::u8, ov::element::i8 };
        static const std::vector<format::type> supported_in_fmts = {
            format::any,
            format::bfyx,
            format::byxf,
            format::bfzyx,
            format::bzyxf,
            format::b_fs_yx_fsv16,
            format::b_fs_yx_fsv32,
            format::bs_fs_yx_bsv16_fsv16,
            format::bs_fs_yx_bsv16_fsv32,
            format::bs_fs_yx_bsv32_fsv16,
            format::bs_fs_yx_bsv32_fsv32,
            format::b_fs_zyx_fsv16,
            format::b_fs_zyx_fsv32,
            format::bs_fs_zyx_bsv16_fsv16,
            format::bs_fs_zyx_bsv16_fsv32,
            format::bs_fs_zyx_bsv32_fsv16,
            format::bs_fs_zyx_bsv32_fsv32,
            format::bs_fs_yx_bsv4_fsv4,
            format::bs_fs_yx_bsv8_fsv4,
        };

        const auto& out_layout = node.get_output_layout();

        if (!one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        if (out_layout.data_padding) {
            return false;
        }

        // Leave 5D channels-last concat to the faster OCL concatenation_gpu_channels_last kernel, but only for
        // configurations that kernel accepts; no other OCL concat kernel supports bzyxf.
        auto ocl_channels_last_eligible = [&]() {
            if (out_layout.format != format::bzyxf || out_layout.is_dynamic() || node.has_fused_primitives() ||
                !one_of(out_layout.data_type, {data_types::f16, data_types::f32})) {
                return false;
            }
            const int64_t rank = static_cast<int64_t>(out_layout.get_rank());
            int64_t axis = node.as<concatenation>().get_primitive()->axis;
            if ((axis < 0 ? axis + rank : axis) != 1) {
                return false;
            }
            for (const auto& dep : node.get_dependencies()) {
                const auto& in_layout = dep.first->get_output_layout(false, dep.second);
                if (in_layout.format != format::bzyxf || in_layout.data_type != out_layout.data_type ||
                    in_layout.is_dynamic() || in_layout.data_padding) {
                    return false;
                }
            }
            return true;
        };
        if (ocl_channels_last_eligible()) {
            return false;
        }

        auto is_feature_aligned = [](const layout& l) {
            if (!format::is_blocked(l.format)) {
                return true;
            }

            const auto& order = format::internal_order(l.format);
            const size_t feature_dim_idx = order.find('f');
            if (feature_dim_idx == std::string::npos) {
                return true;
            }

            auto feature_dim = l.get_partial_shape()[feature_dim_idx];
            if (feature_dim.is_dynamic()) {
                return false;
            }

            const auto& block_sizes = format::block_sizes(l.format);
            auto block_it = std::find_if(block_sizes.begin(), block_sizes.end(), [&](const auto& block) {
                return block.first == feature_dim_idx;
            });

            if (block_it == block_sizes.end()) {
                return true;
            }

            const int feature_block_size = block_it->second;
            return feature_dim.get_length() % feature_block_size == 0;
        };

        // oneDNN blocked format contract requires zero-filled fsv padding lanes for unaligned feature blocks.
        // Apply the same feature alignment requirement to both input and output layouts.
        if (!is_feature_aligned(out_layout)) {
            return false;
        }

        for (const auto& dep : node.get_dependencies()) {
            const auto& in_layout = dep.first->get_output_layout(false, dep.second);

            if (!one_of(in_layout.data_type, supported_types)) {
                return false;
            }

            if (!is_supported_pad(in_layout)) {
                return false;
            }

            if (!one_of(in_layout.format.value, supported_in_fmts)) {
                return false;
            }

            if (!is_feature_aligned(in_layout)) {
                return false;
            }
        }

        return true;
    }
};

}  // namespace onednn
}  // namespace cldnn

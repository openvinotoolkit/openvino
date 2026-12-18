// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gemm_inst.h"
#include "intel_gpu/runtime/utils.hpp"
#include "registry/implementation_manager.hpp"

#include "utils.hpp"

#include <memory>

namespace cldnn {
namespace onednn {

struct GemmImplementationManager : public ImplementationManager {
    _OPENVINO_HIDDEN_METHOD static const ov::DiscreteTypeInfo& get_type_info_static() {
        static ov::DiscreteTypeInfo type_info_static{"onednn::gemm"};
        type_info_static.hash();
        return type_info_static;
    }

    _OPENVINO_HIDDEN_METHOD static const ov::DiscreteTypeInfo& get_dynamic_type_info_static() {
        static ov::DiscreteTypeInfo type_info_static{"onednn::gemm_dynamic"};
        type_info_static.hash();
        return type_info_static;
    }

    const ov::DiscreteTypeInfo& get_type_info() const override {
        return get_shape_type() == shape_types::dynamic_shape ? get_dynamic_type_info_static() : get_type_info_static();
    }

    GemmImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr)
        : ImplementationManager(impl_types::onednn, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<gemm>());
        const auto& config = node.get_program().get_config();
        const auto& info = node.get_program().get_engine().get_device_info();
        if (!info.supports_immad || info.arch == gpu_arch::unknown || !config.get_use_onednn()) {
            return false;
        }

        const auto& gemm_node = node.as<gemm>();
        const auto& gemm_prim = gemm_node.get_primitive();
        const auto& in0_layout = node.get_input_layout(0);
        const auto& in1_layout = node.get_input_layout(1);
        const auto& out_layout = node.get_output_layout(0);

        auto in0_dt = in0_layout.data_type;
        auto in1_dt = in1_layout.data_type;
        auto out_dt = out_layout.data_type;

        static const std::vector<format::type> supported_formats = {
            format::any,
            format::bfyx,
            format::bfxy,
            format::byxf,
            format::byfx,
            format::bxfy,
            format::fybx,  //format used for gemm fusion
            format::fyxb,  //format used for gemm fusion
            format::xbfy, // format used for gemm fusion
            format::ybfx, // format used for gemm fusion
            format::bfzyx,
            format::bfwzyx,
        };

        const bool has_bias = gemm_prim->dependencies().size() == 3;
        if (has_bias) {
            const auto& bias_padding = node.get_input_layout(2).data_padding;
            if (bias_padding || bias_padding.is_dynamic()) {
                return false;
            }
        }
        if (gemm_prim->alpha != 1.0f ||
            (gemm_prim->beta != 0.0f && !(gemm_prim->beta == 1.0f && has_bias))) {
            return false;
        }

        if (has_bias && gemm_prim->beta != 0.0f) {
            std::vector<layout> input_layouts{node.get_input_layout(0), node.get_input_layout(1), node.get_input_layout(2)};
            input_layouts = gemm_inst::transform_input_layouts(gemm_prim, input_layouts, node.get_program().is_new_shape_infer());
            const auto& input0_shape = input_layouts[0].get_partial_shape();
            const auto& input1_shape = input_layouts[1].get_partial_shape();
            if (!input0_shape.rank().is_static() || !input1_shape.rank().is_static() || input0_shape.size() < 2 || input1_shape.size() < 2 ||
                input0_shape[input0_shape.size() - 1].get_min_length() == 0 || input1_shape[input1_shape.size() - 2].get_min_length() == 0) {
                return false;
            }
        }

        if (get_shape_type() == shape_types::dynamic_shape && !node.get_fused_primitives().empty()) {
            return false;
        }

        if (out_layout.data_padding) {
            return false;
        }

        const bool is_dynamic = get_shape_type() == shape_types::dynamic_shape;
        if (is_dynamic && (in0_layout.data_padding || in1_layout.data_padding ||
                           in0_layout.data_padding.is_dynamic() || in1_layout.data_padding.is_dynamic())) {
            return false;
        }

        const auto is_supported_static_input_padding = [](const layout& input_layout) {
            if (!input_layout.data_padding) {
                return true;
            }

            auto input_layout_without_upper_spatial_padding = input_layout;
            auto& input_padding = input_layout_without_upper_spatial_padding.data_padding;
            // Static oneDNN descriptors can represent upper-only spatial padding through their strides.
            bool has_upper_spatial_padding = false;
            for (size_t i = 0; i < input_layout.get_spatial_rank(); ++i) {
                if (input_padding._lower_size[2 + i] != 0) {
                    return false;
                }
                has_upper_spatial_padding |= input_padding._upper_size[2 + i] != 0;
                input_padding._upper_size[2 + i] = 0;
            }

            // onednn::get_offset() calculates feature offsets using unpadded spatial sizes.
            if (has_upper_spatial_padding && input_padding._lower_size[1] != 0) {
                return false;
            }

            return is_supported_pad(input_layout_without_upper_spatial_padding);
        };
        if (!is_dynamic && (!is_supported_static_input_padding(in0_layout) ||
                            !is_supported_static_input_padding(in1_layout))) {
            return false;
        }

        if (one_of(in0_dt, {data_types::f32, data_types::i64}) || one_of(in1_dt, {data_types::f32, data_types::i64})) {
            return false;
        }

        if (!one_of(in0_layout.format.value, supported_formats) ||
            !one_of(in1_layout.format.value, supported_formats) ||
            !one_of(out_layout.format.value, supported_formats)) {
            return false;
        }

        //format bxfy not on whitelist for fusable_output_order_onednn in gemm_inst.h what makes assert error later
        //skipped onednn implementation as ocl is faster
        std::vector<size_t> out_transpose_order(std::begin(gemm_prim->output_transpose_order), std::end(gemm_prim->output_transpose_order));
        if (out_transpose_order == format::traits(format::bxfy)._order) {
            return false;
        }

        bool f16f16_case = everyone_is(data_types::f16, in0_dt, in1_dt) && one_of(out_dt, {data_types::f16, data_types::f32, data_types::i8});
        bool bf16bf16_case = everyone_is(data_types::bf16, in0_dt, in1_dt) &&
                            one_of(out_dt, {data_types::bf16, data_types::f16, data_types::f32, data_types::i8});
        bool u8s8_case = one_of(in0_dt, {data_types::i8, data_types::u8}) &&
                         one_of(in1_dt, {data_types::i8, data_types::u8}) &&
                         one_of(out_dt, {data_types::f16, data_types::bf16, data_types::f32, data_types::i32, data_types::i8, data_types::u8});

        if (!f16f16_case && !bf16bf16_case && !u8s8_case) {
            return false;
        }

        if (gemm_prim->indirect_a || gemm_prim->indirect_b) {
            return false;
        }

        return is_supported_post_ops(node);
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        assert(node.is_type<gemm>());
        std::vector<format::type> in_fmts(node.get_dependencies().size(), format::any);
        std::vector<format::type> out_fmts(node.get_outputs_count(), format::any);

        for (size_t idx = 0 ; idx < node.get_dependencies().size() ; idx++) {
            if (node.get_dependency(idx).is_constant()) {
                continue;
            }

            size_t out_rank = node.get_output_layout().get_rank();
            auto target_format = format::get_default_format(out_rank);

            in_fmts[idx] = target_format;

            if (out_fmts[0] == format::any) {
                out_fmts[0] = target_format;
            }
        }

        return {in_fmts, out_fmts};
    }
};

}  // namespace onednn
}  // namespace cldnn

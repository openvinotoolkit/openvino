// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_inst.h"
#include "impls/onednn/utils.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/quantize.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "registry/implementation_manager.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/device.hpp"
#include <memory>
#include <cmath>
#include <numeric>
#include <algorithm>

#define LOG_AND_RETURN_FALSE(node) do {                                         \
    GPU_DEBUG_TRACE << (node).id() << " :  Do not select onednn" << std::endl;  \
    return false;                                                               \
} while (0)

namespace cldnn {
namespace onednn {

struct FullyConnectedImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("onednn::fc")
    FullyConnectedImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::onednn, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<fully_connected>());
        const auto& config = node.get_program().get_config();
        const auto& info = node.get_program().get_engine().get_device_info();
        const bool is_nvidia = info.vendor_id == NVIDIA_VENDOR_ID;
        if (!config.get_use_onednn() || (!is_nvidia && (!info.supports_immad || info.arch == gpu_arch::unknown))) {
            LOG_AND_RETURN_FALSE(node);
        }

        const auto& fc_node = node.as<fully_connected>();
        const auto& in_layout = fc_node.get_input_layout(0);
        const auto& out_layout = fc_node.get_output_layout(0);
        auto in0_dt = in_layout.data_type;
        auto wei_dt = fc_node.weights().get_output_layout(false).data_type;
        auto out_dt = out_layout.data_type;
        auto fc_prim = fc_node.get_primitive();


        if (fc_prim->weights_layout == ov::intel_gpu::op::FcWeightsLayout::GNK || fc_prim->hadamard_block != 0) {
            LOG_AND_RETURN_FALSE(node);
        }

        if (one_of(data_types::i64, {in0_dt, wei_dt})) {
            LOG_AND_RETURN_FALSE(node);
        }

        if (!everyone_is(format::bfyx, in_layout.format, out_layout.format) &&
            !everyone_is(format::bfzyx, in_layout.format, out_layout.format) &&
            !everyone_is(format::bfwzyx, in_layout.format, out_layout.format) &&
            !everyone_is(format::any, in_layout.format, out_layout.format)) {
            LOG_AND_RETURN_FALSE(node);
        }

        if (!is_supported_pad(in_layout) || !is_supported_pad(out_layout)) {
            LOG_AND_RETURN_FALSE(node);
        }

        bool f16f16_case = everyone_is(data_types::f16, in0_dt, wei_dt) && one_of(out_dt, {data_types::f16, data_types::f32, data_types::i8});
        bool bf16bf16_case = everyone_is(data_types::bf16, in0_dt, wei_dt) &&
                             one_of(out_dt, {data_types::bf16, data_types::f16, data_types::f32, data_types::i8});
        bool f32f32_case = everyone_is(data_types::f32, in0_dt, wei_dt);
        bool u8s8_case = one_of(in0_dt, {data_types::i8, data_types::u8}) &&
                         one_of(wei_dt, {data_types::i8, data_types::u8}) &&
                         one_of(out_dt, {data_types::f16, data_types::bf16, data_types::f32, data_types::i32, data_types::i8, data_types::u8});
        bool compressed_case = fc_prim->compressed_weights &&
                               one_of(in0_dt, {data_types::f16, data_types::bf16, data_types::f32, data_types::i8, data_types::u8}) &&
                               one_of(wei_dt, {data_types::u8, data_types::i8, data_types::u4, data_types::i4, data_types::u3, data_types::u2}) &&
                               one_of(out_dt, {data_types::f16, data_types::bf16, data_types::f32, data_types::u8, data_types::i8}) &&
                               (wei_dt != data_types::u2 || in0_dt == data_types::f16);  // u2 oneDNN kernel requires f16 activations
        const bool fp_compressed_case = fc_prim->compressed_weights && one_of(in0_dt, {data_types::f8e4m3, data_types::f4e2m1, data_types::f8e5m2}) &&
                                        one_of(wei_dt, {data_types::f8e4m3, data_types::f4e2m1, data_types::f8e5m2}) && one_of(out_dt, {data_types::f16, data_types::f32});
        if (!f16f16_case && !bf16bf16_case && !f32f32_case && !u8s8_case && !compressed_case && !fp_compressed_case) {
            LOG_AND_RETURN_FALSE(node);
        }

        if (fc_prim->compressed_weights) {
            if (fc_prim->decompression_zero_point.is_valid()) {
                const auto decompression_zp_idx = fc_prim->bias.is_valid() ? 4 : 3;
                const auto decompression_zp_dt = fc_node.get_input_layout(decompression_zp_idx).data_type;
                const bool is_wei_compressed = one_of(wei_dt, {ov::element::Type_t::i4, ov::element::Type_t::u4, ov::element::Type_t::u3, ov::element::Type_t::u8,
                                                               ov::element::Type_t::u2});
                // u2 zero-point excluded: oneDNN's u2 kernel cannot unpack a packed-u2 zero-point tensor
                const bool is_zp_compressed = one_of(decompression_zp_dt, {ov::element::Type_t::i4, ov::element::Type_t::u4,
                                                    ov::element::Type_t::u8, ov::element::Type_t::i8});
                // A floating-point zero point that prepare_quantization replaced by zp * scale for the static_sbzp mode
                const bool is_zp_after_scale = fc_prim->decompression_zero_point_after_scale && decompression_zp_dt == in0_dt;
                if (!is_wei_compressed || (!is_zp_compressed && !is_zp_after_scale)) {
                    LOG_AND_RETURN_FALSE(node);
                }
                const auto& zero_point_layout = fc_node.get_input_layout(decompression_zp_idx);
                const auto params = get_fc_decompression_params(*fc_prim, fc_node.weights().get_output_layout(false), zero_point_layout,
                                                                fc_prim->transpose_b_zp, node.get_program().is_new_shape_infer());
                if (!is_supported_scale_group(params.group_count, params.group_size)) {
                    LOG_AND_RETURN_FALSE(node);
                }
            }

            // oneDNN requires every non-unit stride of a sub-byte weights descriptor to hold a whole number of bytes.
            // The row stride equals the innermost (padded) dimension, so reject weights whose innermost dimension
            // doesn't fill whole bytes and let another FC implementation handle them.
            // Constant u4/i4 weights are padded later by prepare_padding (only when oneDNN is preferred), so keep them here.
            const auto& wei_node = fc_node.weights();
            const bool padded_later = one_of(wei_dt, {data_types::u4, data_types::i4}) && wei_node.is_constant() && wei_node.is_type<data>();
            if (const auto wei_bits = ov::element::Type(wei_dt).bitwidth(); wei_bits < 8 && !padded_later) {
                const auto wei_layout = fc_node.weights().get_output_layout(false);
                if (wei_layout.is_static()) {
                    const auto elems_per_byte = std::lcm<size_t>(wei_bits, 8) / wei_bits;
                    const auto last = fc_prim->weights_rank - 1;
                    const auto& padding = wei_layout.data_padding;
                    const size_t innermost = wei_layout.get_dim(last) + padding._lower_size[last] + padding._upper_size[last];
                    if (innermost > 1 && innermost % elems_per_byte != 0) {
                        LOG_AND_RETURN_FALSE(node);
                    }
                }
            }

            // Reject scale grouping oneDNN can't handle here, so another FC impl is selected instead.
            if (fc_prim->decompression_scale.is_valid()) {
                const auto& scale_layout = fc_node.get_input_layout(fc_prim->bias.is_valid() ? 3 : 2);
                const auto params = get_fc_decompression_params(*fc_prim, fc_node.weights().get_output_layout(false), scale_layout,
                                                                fc_prim->transpose_b_scale, node.get_program().is_new_shape_infer());
                if (!is_supported_scale_group(params.group_count, params.group_size)) {
                    LOG_AND_RETURN_FALSE(node);
                }
            }
        }

        if (fp_compressed_case && fc_prim->decompression_scale.is_valid() && fc_prim->activation_scale.is_valid()) {
            auto decompression_scale_idx = fc_prim->bias.is_valid() ? 3 : 2;
            auto weight_scale_dt = fc_node.get_input_layout(decompression_scale_idx).data_type;
            auto activation_scale_dt = fc_node.get_input_layout(decompression_scale_idx + 1).data_type;
            if (activation_scale_dt != weight_scale_dt) {
                LOG_AND_RETURN_FALSE(node);
            }
            if (!one_of(activation_scale_dt, {ov::element::Type_t::f8e8m0, ov::element::Type_t::f16})) {
                LOG_AND_RETURN_FALSE(node);
            }
        }

        if (is_nvidia && !is_supported_on_nvidia(node)) {
            LOG_AND_RETURN_FALSE(node);
        }

        if (get_shape_type() == shape_types::dynamic_shape && !supports_shape_agnostic_impl(node)) {
            LOG_AND_RETURN_FALSE(node);
        }

        return is_supported_post_ops(node);
    }

    // Additional restrictions of the oneDNN NVIDIA (cuDNN/cuBLAS) matmul backend. Cases it cannot run
    // either abort inside oneDNN or fall back to the slow generic SYCL reference matmul.
    static bool is_supported_on_nvidia(const program_node& node) {
        const auto& fc_node = node.as<fully_connected>();
        const auto fc_prim = fc_node.get_primitive();
        const auto& in_layout = fc_node.get_input_layout(0);
        const auto& out_layout = fc_node.get_output_layout(0);
        const auto wei_layout = fc_node.weights().get_output_layout(false);

        // 5D/6D format tags (abcde/abcdef) are not supported and make oneDNN abort.
        if (in_layout.get_rank() > 4 || out_layout.get_rank() > 4) {
            return false;
        }

        // The matmul is always built as 2D on NVIDIA, which drops padding of the input/output.
        if (in_layout.data_padding || in_layout.data_padding.is_dynamic() || out_layout.data_padding || out_layout.data_padding.is_dynamic()) {
            return false;
        }

        // Weights decompression scales/zero-points are not supported.
        if (fc_prim->compressed_weights) {
            return false;
        }

        // Weights are flattened to 2D as well, so padding is not preserved and the leading (batch) weights dims
        // must be static 1.
        if (wei_layout.is_dynamic() || wei_layout.data_padding || wei_layout.data_padding.is_dynamic()) {
            return false;
        }
        const auto& wei_pshape = wei_layout.get_partial_shape();
        for (size_t i = 0; i + 2 < fc_prim->weights_rank && i < wei_pshape.size(); ++i) {
            if (wei_pshape[i].get_length() != 1) {
                return false;
            }
        }

        // cuDNN/cuBLAS matmul currently requires matching src/weights/dst types.
        const auto in0_dt = in_layout.data_type;
        const auto wei_dt = wei_layout.data_type;
        const auto out_dt = out_layout.data_type;
        const bool f16_case = everyone_is(data_types::f16, in0_dt, wei_dt, out_dt);
        const bool f32_case = everyone_is(data_types::f32, in0_dt, wei_dt, out_dt);
        const bool s8_case = one_of(in0_dt, {data_types::i8, data_types::u8}) && one_of(wei_dt, {data_types::i8, data_types::u8});
        if (!f16_case && !f32_case && !s8_case) {
            return false;
        }

        // Supported post-ops: a single relu/tanh/elu/logistic activation with zero alpha. Binary eltwise (sum/prod)
        // and quantize are not supported. Other binary eltwise post-ops are created with the FC input rank, so they
        // don't match the dst flattened to 2D.
        int activation_count = 0;
        for (const auto& fo : node.get_fused_primitives()) {
            if (fo.is_type<quantize>()) {
                return false;
            }
            if (fo.is_type<eltwise>()) {
                const auto mode = fo.typed_desc<eltwise>()->mode;
                if (mode == eltwise_mode::sum || mode == eltwise_mode::prod || fc_prim->input_size > 2) {
                    return false;
                }
                if (mode == eltwise_mode::div && std::any_of(fo.inputs.begin(), fo.inputs.end(), [out_dt](const auto& input) {
                        return input.m_element_type != out_dt;
                    })) {
                    return false;
                }
            }
            if (fo.is_type<activation>()) {
                const auto act_prim = fo.typed_desc<activation>();
                const auto func = act_prim->activation_function;
                if (func == activation_func::none) {
                    continue;
                }
                if (++activation_count > 1) {
                    return false;
                }
                if (!one_of(func, {activation_func::relu, activation_func::hyperbolic_tan, activation_func::elu, activation_func::logistic})) {
                    return false;
                }
                if (act_prim->additional_params.a != 0.0F) {
                    return false;
                }
            }
        }

        return true;
    }

    // The shape-agnostic matmul is built once with runtime dims. oneDNN post-op attributes are not created for
    // dynamic nodes, so fused ops would be dropped; compressed / >2D weights and padded tensors are not handled.
    static bool supports_shape_agnostic_impl(const program_node& node) {
        const auto& fc_node = node.as<fully_connected>();
        const auto fc_prim = fc_node.get_primitive();
        if (fc_prim->compressed_weights || fc_prim->weights_rank != 2 || !node.get_fused_primitives().empty()) {
            return false;
        }
        // Dynamic padding (e.g. from runtime buffer fusing) is resolved only at execution time, so check it explicitly.
        const auto& input_padding = fc_node.get_input_layout(0).data_padding;
        const auto& output_padding = fc_node.get_output_layout(0).data_padding;
        return !input_padding && !input_padding.is_dynamic() && !output_padding && !output_padding.is_dynamic();
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        assert(node.is_type<fully_connected>());
        const auto& fc_node = node.as<fully_connected>();
        const auto& fc_prim = fc_node.get_primitive();
        std::vector<format::type> in_fmts(node.get_dependencies().size(), format::any);
        std::vector<format::type> out_fmts(node.get_outputs_count(), format::any);

        size_t out_rank = node.get_output_layout().get_rank();
        for (size_t idx = 0; idx < node.get_dependencies().size(); idx++) {
            if (node.get_dependency(idx).is_constant()) {
                continue;
            }
            const size_t scale_idx = fc_prim->bias.is_valid() ? 3 : 2;
            const size_t zp_idx = scale_idx + 1;
            const bool is_decompression_parameter =
                ((fc_prim->decompression_scale.is_valid() && idx == scale_idx) || (fc_prim->decompression_zero_point.is_valid() && idx == zp_idx));
            if (is_decompression_parameter) {
                const auto& in_layout = node.get_input_layout(idx);
                const bool is_blocked = format::is_blocked(in_layout.format);
                // oneDNN binds scale/zp as a flat format_tag::a buffer, so only plain layouts can be passed through.
                // Keep plain permutations (e.g. fbyx from prepare_quantization); reorder blocked layouts to plain.
                in_fmts[idx] = is_blocked ? format::get_default_format(in_layout.get_rank()).value : in_layout.format.value;
                GPU_DEBUG_LOG << node.id() << " : " << (is_blocked ? "Reorder blocked" : "Keep plain") << " scale/zp format at index " << idx << std::endl;
                continue;
            }

            auto target_format = format::get_default_format(out_rank);

            in_fmts[idx] = target_format;
        }
        out_fmts[0] = format::get_default_format(out_rank);

        return {in_fmts, out_fmts};
    }
};

}  // namespace onednn
}  // namespace cldnn

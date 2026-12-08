// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_inst.h"
#include "impls/onednn/utils.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "registry/implementation_manager.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/device.hpp"
#include <algorithm>
#include <memory>
#include <cmath>
#include <numeric>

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

    // On Intel GPUs oneDNN runs f32 activations with 8-bit integer weights through its f32 gemm kernel, which takes about the
    // same time for any small M and is several times slower than OCL bf_tiled for GEMV-like shapes. bf_tiled time grows with
    // M, so oneDNN wins from about 24 rows (4096x4096 FC on Xe3, per call: 0.97 vs 0.19 ms at M=1, 1.02 vs 0.72 ms at M=16,
    // 1.02 vs 1.35 ms at M=32). Rows up to this count go to OCL.
    static constexpr size_t max_ocl_rows_f32_int8 = 16;

    // Whether an FC with f32 activations and compressed weights should run on OCL instead of oneDNN on Intel GPUs: always for
    // 4-bit weights, for which oneDNN has only its reference implementation, and for up to max_ocl_rows_f32_int8 rows with
    // 8-bit weights. Only FCs that OCL computes as oneDNN does qualify: 2D weights in the transposed layout (OCL flattens 3D
    // weights but not their scales), an f16 or f32 bias and scales and a scalar or 8-bit zero point (OCL reads them as plain
    // numbers, without bf16 decoding or sub-byte unpacking), a bias of one unpadded vector (oneDNN also takes one per row, OCL
    // adds the same vector to every row and reads it from its first element), a scale and zero point that suit the optimized OCL
    // kernels (fc_decompression_params_fit_optimized_ocl_kernels) and that OCL and oneDNN read the same way, no more than four
    // input dims with the legacy shape inference (OCL takes the feature size from the fourth dim), and an f32 or f16 output (an
    // integer output may be rounded and saturated differently). input_layout(i) returns the layout of input i.
    template <typename InputLayout>
    static bool prefer_ocl_for_f32_compressed(const fully_connected& prim, bool new_shape_infer, const layout& out_layout, const InputLayout& input_layout) {
        const auto& in_layout = input_layout(0);
        if (!prim.compressed_weights || !prim.weights_transposed || prim.weights_rank > 2 || in_layout.data_type != data_types::f32 ||
            (!new_shape_infer && prim.input_size > 4) || !one_of(out_layout.data_type, {data_types::f32, data_types::f16}) ||
            !fc_decompression_params_fit_optimized_ocl_kernels(prim, input_layout)) {
            return false;
        }
        const auto& weights_shape = input_layout(1).get_partial_shape();
        if (weights_shape.rank().is_dynamic() || weights_shape.size() < 2 || weights_shape[0].is_dynamic() || weights_shape[1].is_dynamic()) {
            return false;
        }
        const auto channels = weights_shape[0].get_length();
        const auto k_size = weights_shape[1].get_length();
        // OCL reads a non-scalar scale or zero point of rank 2 to 4 from its first two dims, as [N, groups] when transpose_b_scale
        // or transpose_b_zp is set and as [groups, N] otherwise, so any other dims must be 1 and the dim of the channels must be N.
        // oneDNN reads the last two dims when the dims before them are all 1, e.g. [1, N, 1] as N channels where OCL reads N
        // groups shared by all channels, and takes a layout that contradicts the flag, e.g. [1, N] with the flag set, as the
        // flag says. A rank-1 parameter is per-channel on oneDNN, but a group axis on OCL when the flag is not set, and OCL swaps
        // the dims of such a [groups, N] layout only up to rank 4.
        const auto read_like_onednn = [&](const layout& param, bool transposed) {
            if (param.count() == 1) {
                return true;
            }
            const auto& shape = param.get_partial_shape();
            const size_t rank = shape.size();
            if (rank < 2 || rank > 4) {
                return false;
            }
            const auto unit = [](const ov::Dimension& dim) {
                return dim == 1;
            };
            if (rank > 2 && (!std::all_of(shape.begin() + 2, shape.end(), unit) || std::all_of(shape.begin(), shape.end() - 2, unit))) {
                return false;
            }
            const auto groups = shape[transposed ? 1 : 0].get_length();
            return shape[transposed ? 0 : 1] == channels && groups > 0 && k_size % groups == 0;
        };
        // A bias of one vector per output channel: oneDNN takes dim 0 of a bias with more than one dim as a batch of rows, e.g. [M, N].
        const auto is_bias_vector = [&](const layout& bias) {
            const auto& bias_shape = bias.get_partial_shape();
            return bias.is_static() && !bias.data_padding && !bias.data_padding.is_dynamic() && bias.count() == static_cast<size_t>(channels) &&
                   (bias_shape.size() < 2 || bias_shape[0] == 1);
        };
        size_t idx = 2;
        if (prim.bias.is_valid()) {
            const auto& bias_layout = input_layout(idx++);
            if (!one_of(bias_layout.data_type, {data_types::f16, data_types::f32}) || !is_bias_vector(bias_layout)) {
                return false;
            }
        }
        if (prim.decompression_scale.is_valid()) {
            const auto& scale_layout = input_layout(idx++);
            if (!one_of(scale_layout.data_type, {data_types::f16, data_types::f32}) || !read_like_onednn(scale_layout, prim.transpose_b_scale)) {
                return false;
            }
        }
        if (prim.decompression_zero_point.is_valid()) {
            const auto& zp_layout = input_layout(idx);
            if (!fc_has_scalar_zero_point(prim, zp_layout) &&
                (!one_of(zp_layout.data_type, {data_types::u8, data_types::i8}) || !read_like_onednn(zp_layout, prim.transpose_b_zp))) {
                return false;
            }
        }
        const auto wei_dt = input_layout(1).data_type;
        if (one_of(wei_dt, {data_types::u4, data_types::i4})) {
            return true;
        }
        if (!one_of(wei_dt, {data_types::u8, data_types::i8})) {
            return false;
        }
        const auto& shape = in_layout.get_partial_shape();
        const size_t rank = std::min(shape.size(), prim.input_size);
        if (shape.is_dynamic() || rank < 2) {
            return false;
        }
        size_t rows = 1;
        for (size_t i = 0; i + 1 < rank; i++) {
            rows *= static_cast<size_t>(shape[i].get_length());
        }
        return rows <= max_ocl_rows_f32_int8;
    }

    // Dynamic shapes have only per-shape static oneDNN impls on Intel GPUs, so the rows check is applied per runtime shape here.
    bool support_shapes(const kernel_impl_params& params) const override {
        if (params.get_device_info().vendor_id != INTEL_VENDOR_ID) {
            return true;
        }
        const auto& prim = params.typed_desc<fully_connected>();
        // A node forced to oneDNN has no other impl to fall back to
        const auto& forcing = params.get_program().get_config().get_force_implementations();
        const auto forced = forcing.find(prim->id);
        if (forced != forcing.end() && forced->second.impl_type == impl_types::onednn) {
            return true;
        }
        return !prefer_ocl_for_f32_compressed(*prim, params.get_program().is_new_shape_infer(), params.get_output_layout(0), [&](size_t idx) -> const layout& {
            return params.get_input_layout(idx);
        });
    }

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<fully_connected>());
        const auto& config = node.get_program().get_config();
        const auto& info = node.get_program().get_engine().get_device_info();
        if (!info.supports_immad || info.arch == gpu_arch::unknown || !config.get_use_onednn()) {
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
        if (info.vendor_id == INTEL_VENDOR_ID &&
            prefer_ocl_for_f32_compressed(*fc_prim, node.get_program().is_new_shape_infer(), out_layout, [&](size_t idx) -> const layout& {
                return idx == 1 ? fc_node.weights().get_output_layout(false) : fc_node.get_input_layout(idx);
            })) {
            LOG_AND_RETURN_FALSE(node);
        }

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

        if (get_shape_type() == shape_types::dynamic_shape && !supports_shape_agnostic_impl(node)) {
            LOG_AND_RETURN_FALSE(node);
        }

        return is_supported_post_ops(node);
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

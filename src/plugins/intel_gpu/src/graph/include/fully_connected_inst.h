// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/fully_connected.hpp"
#include "primitive_inst.h"
#include "data_inst.h"

#include <string>
#include <memory>

namespace cldnn {
template <>
struct typed_program_node<fully_connected> : public typed_program_node_base<fully_connected> {
    using parent = typed_program_node_base<fully_connected>;

public:
    typed_program_node(std::shared_ptr<primitive> prim, program& prog)
        : parent(prim, prog) {}

    program_node& input() const { return get_dependency(0); }
    program_node& weights() const { return get_dependency(1); }
    program_node& bias() const { return get_dependency(2); }
    bool bias_term() const { return get_primitive()->bias.is_valid(); }

    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }

    using parent::get_kernel_impl_params;
    std::unique_ptr<kernel_impl_params> get_kernel_impl_params(const std::vector<layout>& in_layouts, const std::vector<layout>& out_layouts) const override {
        auto params = parent::get_kernel_impl_params(in_layouts, out_layouts);
        params->weights_layout = optional_layout(weights().get_output_layout());
        if (bias_term()) {
            params->bias_layout = optional_layout(bias().get_output_layout());
        }
        return params;
    }
};

using fully_connected_node = typed_program_node<fully_connected>;

template <>
class typed_primitive_inst<fully_connected> : public typed_primitive_inst_base<fully_connected> {
    using parent = typed_primitive_inst_base<fully_connected>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(fully_connected_node const& /*node*/, const kernel_impl_params& impl_param);
    static layout calc_output_layout(fully_connected_node const& node, kernel_impl_params const& impl_param);
    static kernel_impl_params get_fake_aligned_params(kernel_impl_params const& orig_impl_param);
    static bool has_fake_alignment() { return true; }
    static std::string to_string(fully_connected_node const& node);
    static bool can_apply_single_batch_optimization(const kernel_impl_params& impl_param);

    typed_primitive_inst(network& network, fully_connected_node const& node);

    bool has_prepared_weights() const {
        return !is_dynamic() || (_impl_params->weights_layout && _reordered_weights_cache.has(*_impl_params->weights_layout));
    }

    memory::ptr weights_memory() const {
        if (is_dynamic()) {
            auto weights_mem = _reordered_weights_cache.get(*_impl_params->weights_layout);
            OPENVINO_ASSERT(weights_mem != nullptr, "[GPU] Can't find proper weights memory buffer in cache");
            return weights_mem;
        }
        return dep_memory_ptr(1);
    }
    memory::ptr bias_memory() const { return dep_memory_ptr(2); }

    bool bias_term() const { return _impl_params->bias_layout.has_value(); }
};

using fully_connected_inst = typed_primitive_inst<fully_connected>;

// Whether the OCL FC kernels take the zero point as decompression_zero_point_scalar, which needs a buffer of only that value.
inline bool fc_has_scalar_zero_point(const fully_connected& prim, const layout& zero_point) {
    return prim.decompression_zero_point_scalar.has_value() && zero_point.is_static() && zero_point.get_linear_size() == 1;
}

// Whether an FC with f32 activations and compressed 8-bit weights computes the same on the optimized OCL FC kernels (all but
// fully_connected_gpu_bfyx_ref, mainly bf_tiled) as on oneDNN and on the reference OCL kernel, so that it may run on them. Only
// FCs that all three read alike qualify: 2D weights without padding in the transposed layout and in bfyx or a weights format
// (OCL flattens 3D weights but not their scales, its weights reorder cannot read padded ones, see below), an f16 or f32 bias and
// scales and a scalar or 8-bit zero point (OCL reads them as plain numbers, without bf16 decoding or sub-byte unpacking), a bias of
// one unpadded vector (oneDNN also takes one per row, OCL adds the same vector to every row), a scale and zero point without
// padding (the optimized kernels and oneDNN read them from their first element, only the reference kernel honors the padding) that
// OCL and oneDNN read the same way, no more than three input dims (OCL flattens more dims to [rows, K] but keeps their padding, and
// takes the feature size from the fourth dim with the legacy shape inference), and an f32 output (a narrower or an integer output
// is converted, rounded and saturated by the kernels each in its own way).
// 4-bit weights are left to oneDNN on purpose: with f32 activations the OCL kernels compute wrong values for scale groups that
// cut the 64-value blocks they work in (e.g. 96 values, with one row), the weights reorder reads past the end of the weights when
// the number of output channels is not a multiple of 32 (a GPU page fault at worst) and finds no kernel for some dynamic shapes.
// The weights, bias, scale and zero point must be constants: the padding of an input that is not a constant is dropped when the
// impl type is chosen (see test_no_input_pad), so the checks of the padding above can't see it. input_layout(i) returns the
// layout of input i and is_constant(i) tells whether it is a constant: the activations, the weights, then the optional bias,
// decompression scale and zero point.
template <typename InputLayout, typename IsConstant>
bool fc_f32_compressed_fits_ocl(const fully_connected& prim, data_types output_type, const InputLayout& input_layout, const IsConstant& is_constant) {
    const auto& weights = input_layout(1);
    // update_impl_params() in impls/ocl/fully_connected.cpp flattens an input of more than three dims to [rows, K] but keeps its
    // padding, so the padding of one dim then applies to another one. A padded input can't be recognized when the impl type is
    // chosen: the padding of the inputs is dropped then, and a padded input is made fit for oneDNN only afterwards (see
    // eliminate_pad_for_onednn_impl in add_required_reorders.cpp). So every such input stays on oneDNN.
    if (prim.input_size > 3 || !prim.compressed_weights || !prim.weights_transposed || prim.weights_rank > 2 || input_layout(0).data_type != data_types::f32 ||
        output_type != data_types::f32 || !one_of(weights.data_type, {data_types::u8, data_types::i8})) {
        return false;
    }
    const auto unpadded = [](const layout& param) {
        return param.is_static() && !param.data_padding && !param.data_padding.is_dynamic();
    };
    // The OCL FC takes weights in bfyx without padding: its weights reorder can't read padded weights, and finds no impl for
    // weights in a blocked format such as b_fs_yx_fsv16 (the network can't be built, or fails to run with a dynamic shape), so
    // such FCs stay on oneDNN. Once an FC got its OCL impl its weights are reordered to a weights format of that impl
    // (post_optimize_weights), and the answer must not change then: with a dynamic shape it is asked again for each runtime
    // shape, and a no for the reordered weights would give the FC a oneDNN impl that reads them as plain ones. So a weights
    // format passes, except custom, the format of the weights reordered for oneDNN.
    const auto& weights_shape = weights.get_partial_shape();
    const bool weights_format_fits = weights.format == format::bfyx || (format::is_weights_format(weights.format) && weights.format != format::custom);
    if (!is_constant(1) || !unpadded(weights) || !weights_format_fits || weights_shape.rank().is_dynamic() || weights_shape.size() < 2 ||
        weights_shape[0].is_dynamic() || weights_shape[1].is_dynamic()) {
        return false;
    }
    const auto channels = weights_shape[0].get_length();
    const auto k_size = weights_shape[1].get_length();
    // OCL reads a non-scalar scale or zero point of rank 2 to 4 from its first two dims, as [N, groups] when transpose_b_scale
    // or transpose_b_zp is set and as [groups, N] otherwise, so any other dims must be 1 and the dim of the channels must be N.
    // oneDNN reads the last two dims when the dims before them are all 1, e.g. [1, N, 1] as N channels where OCL reads N
    // groups shared by all channels, and takes a layout that contradicts the flag, e.g. [1, N] with the flag set, as the
    // flag says. A rank-1 parameter is per-channel on oneDNN, but a group axis on OCL when the flag is not set, and OCL swaps
    // the dims of such a [groups, N] layout only up to rank 4. It does so only for bfyx (convert_decompression_tensor in
    // impls/ocl/fully_connected.cpp), so a [groups, N] parameter in another format would have its axes taken the other way
    // round. A [N, groups] parameter is reordered to fbyx when it has several groups.
    const auto read_like_onednn = [&](const layout& param, bool transposed) {
        if (!unpadded(param)) {
            return false;
        }
        if (param.count() == 1) {
            return true;
        }
        if (param.format != format::bfyx && (!transposed || param.format != format::fbyx)) {
            return false;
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
        return unpadded(bias) && bias.format == format::bfyx && bias.count() == static_cast<size_t>(channels) && (bias_shape.size() < 2 || bias_shape[0] == 1);
    };
    size_t idx = 2;
    if (prim.bias.is_valid()) {
        const auto bias_idx = idx++;
        const auto& bias_layout = input_layout(bias_idx);
        if (!is_constant(bias_idx) || !one_of(bias_layout.data_type, {data_types::f16, data_types::f32}) || !is_bias_vector(bias_layout)) {
            return false;
        }
    }
    if (prim.decompression_scale.is_valid()) {
        const auto scale_idx = idx++;
        const auto& scale_layout = input_layout(scale_idx);
        if (!is_constant(scale_idx) || !one_of(scale_layout.data_type, {data_types::f16, data_types::f32}) ||
            !read_like_onednn(scale_layout, prim.transpose_b_scale)) {
            return false;
        }
    }
    if (prim.decompression_zero_point.is_valid()) {
        const auto& zp_layout = input_layout(idx);
        if (!is_constant(idx) || (!fc_has_scalar_zero_point(prim, zp_layout) &&
                                  (!one_of(zp_layout.data_type, {data_types::u8, data_types::i8}) || !read_like_onednn(zp_layout, prim.transpose_b_zp)))) {
            return false;
        }
    }
    return true;
}

}  // namespace cldnn

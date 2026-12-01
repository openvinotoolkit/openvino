// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <oneapi/dnnl/dnnl.hpp>

#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <intel_gpu/graph/serialization/weights_reorder_params.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/format.hpp"
#include <data_inst.h>
#include <utility>

namespace cldnn {
namespace onednn {

// common utils
cldnn::memory::ptr convert_zp_data_to_s32(memory::ptr zp_memory);
cldnn::format default_fmt_for_dims(size_t dims, bool is_grouped = false);

// cldnn -> onednn
dnnl::memory::dims convert_tensor(cldnn::tensor t, size_t dims = 2, bool is_grouped = false);
dnnl::memory::dims convert_spatials(cldnn::tensor t, size_t dims = 2);
dnnl::memory::dims flatten_tensor(cldnn::tensor t);
dnnl::memory::dims get_strides(dnnl::memory::dims dims);
dnnl::memory::data_type convert_data_type(cldnn::data_types dt);
dnnl::memory::format_tag convert_data_format(cldnn::format fmt);
cldnn::format convert_data_format(dnnl::memory::format_tag fmt);
dnnl::memory::format_tag get_default_data_format(const cldnn::layout& l);
dnnl::memory::format_tag convert_gemm_data_format(dnnl::memory::dims dims, format target);

// Rank of compressed weights, ignoring size-1 dims; at least 2.
int64_t get_compressed_weights_rank(const layout& weights_layout);

// Returns the oneDNN mask bits for parameter axes broadcast over non-unit weight axes.
int get_decompression_broadcast_mask(const layout& weights_layout,
                                     const layout& compressed_layout,
                                     bool weights_transposed,
                                     bool compressed_transposed,
                                     size_t weights_rank,
                                     size_t input_rank);

// Number of decompression groups along IFM, accounting for broadcast parameter axes.
int64_t get_ngroups(const layout& weights_layout,
                    const layout& compressed_layout,
                    bool weights_transposed,
                    bool compressed_transposed,
                    size_t weights_rank,
                    size_t input_rank);

// Returns {ngroups, group_size} of the weight-decompression scale along IFM.
std::pair<int64_t, int64_t> get_scale_groups(const layout& weights_layout,
                                             const layout& scale_layout,
                                             bool weights_transposed,
                                             bool scale_transposed,
                                             size_t weights_rank,
                                             size_t input_rank);

// oneDNN grouped weight scales need group_size == 1, a single group, or group_size % 16 == 0.
bool is_supported_scale_group(int64_t ngroups, int64_t group_size);

dnnl::memory::desc layout_to_memory_desc(
    const cldnn::layout& l,
    dnnl::memory::format_tag target_fmt = dnnl::memory::format_tag::undef);

dnnl::memory::desc layout_to_memory_desc_flatten(
    const cldnn::layout& l,
    dnnl::memory::format_tag target_fmt);

dnnl::memory::desc layout_to_memory_desc_strides(
    const cldnn::layout& l,
    dnnl::memory::format_tag target_fmt);

dnnl::memory::desc layout_to_memory_desc_blocked(
    const cldnn::layout& l,
    dnnl::memory::format_tag target_fmt);

/// This function is specifically designed for quantize post-op inputs where:
///  - For gemm/fully_connected: always use default format
///  - For other primitives: use blocked format if output is blocked, otherwise use undef
dnnl::memory::desc layout_to_memory_desc(cldnn::layout l, bool use_default_format, bool is_output_blocked = false);

std::tuple<dnnl::memory::desc, dnnl::memory::desc, dnnl::memory::desc> get_conv_memory_descs(cldnn::layout input_layout,
                                                                 cldnn::layout weights_layout,
                                                                 cldnn::layout output_layout,
                                                                 dnnl::memory::format_tag target_fmt = dnnl::memory::format_tag::undef);
dnnl::algorithm convert_activation_func(cldnn::activation_func func);
std::vector<std::vector<size_t>> get_candidate_orders(dnnl::memory::desc desc);
cldnn::format find_format(dnnl::memory::desc desc, bool is_grouped = false);
cldnn::format find_data_format(dnnl::memory::desc desc);
dnnl::memory::format_tag get_format_by_desc(dnnl::memory::desc desc);
cldnn::format_traits convert_memory_desc_to_traits(const dnnl::memory::desc& desc, bool is_weights = false, bool is_grouped = false);
int64_t get_offset(const cldnn::layout& l, const dnnl::memory::desc& desc);
bool keep_weights_reorder_shape_consistent(cldnn::layout& layout, const dnnl::memory::desc& desc);
size_t get_post_ops_count(const program_node& node);
bool is_supported_post_ops(const program_node& node);
bool is_supported_pad(const layout& layout);

int get_prelu_mask_from_layouts(const std::function<layout()>& get_output_layout,
                                const std::function<layout(int32_t)>& get_input_layout,
                                int32_t slope_input_idx);

std::string memory_desc_to_string(const dnnl::memory::desc& desc);
std::string dnnl_status_to_string(dnnl_status_t status);

}  // namespace onednn
}  // namespace cldnn

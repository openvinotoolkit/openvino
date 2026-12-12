// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <memory>

#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_utils.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

struct SDPARef : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::sdpa::ref")
    SDPARef(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    bool validate_impl(const program_node& node) const override {
        const auto& supported_precisions = ov::intel_gpu::op::SDPA::get_supported_precisions();
        const auto is_supported_precision = [&supported_precisions](const ov::element::Type& dt) {
            return one_of(dt, supported_precisions);
        };
        // K/V inputs additionally accept quantized (i8) data, and u8 for a per-channel compressed cache (the GQA decomposition
        // stores a 4-bit one as u8 bytes of two nibbles; per-channel = the head dim is not grouped, see
        // SDPABase::has_per_channel_compressed_kv()).
        const auto p = node.get_kernel_impl_params();
        const bool per_channel_kv = SDPABase::has_per_channel_compressed_kv(*p);
        const auto is_supported_kv_precision = [&is_supported_precision, per_channel_kv](const ov::element::Type& dt) {
            return is_supported_precision(dt) || dt == ov::element::i8 || (per_channel_kv && dt == ov::element::u8);
        };

        const auto& q_layout = node.get_input_layout(0);
        const auto& k_layout = node.get_input_layout(1);
        const auto& v_layout = node.get_input_layout(2);
        const auto& out_layout = node.get_output_layout(0);
        if (!everyone_is(format::bfyx, q_layout.format, k_layout.format, v_layout.format, out_layout.format)) {
            return false;
        }

        if (!is_supported_kv_precision(k_layout.data_type) || !is_supported_kv_precision(v_layout.data_type)) {
            return false;
        }

        const auto desc = node.as<scaled_dot_product_attention>().get_primitive();
        if (desc->has_sink_input) {
            const auto& sink_layout = node.get_input_layout(ScaledDotProductAttentionInputIdx::SINK);
            const auto q_heads_num = get_num_heads(q_layout, extend_order_in_num_heads_dim(desc->input_q_transpose_order));
            if (!is_per_head_sink_layout(sink_layout, q_heads_num)) {
                return false;
            }
        }

        const auto& out_order = desc->output_transpose_order;
        if (!out_order.empty()) {
            const auto out_rank = out_layout.get_partial_shape().rank();
            if (out_rank.is_static() && static_cast<size_t>(out_rank.get_length()) != out_order.size()) {
                return false;
            }
            if (out_order.size() != 3 && out_order.size() != 4) {
                return false;
            }
            const auto extended_out_order = extend_order_in_num_heads_dim(out_order);
            if (extended_out_order.size() != 4) {
                return false;
            }
            std::array<bool, 4> seen = {false, false, false, false};
            for (const int64_t dim : extended_out_order) {
                if (dim < 0 || dim >= 4 || seen[static_cast<size_t>(dim)]) {
                    return false;
                }
                seen[static_cast<size_t>(dim)] = true;
            }
        }

        return is_supported_precision(q_layout.data_type) && is_supported_precision(out_layout.data_type);
    }
};

}  // namespace ov::intel_gpu::ocl

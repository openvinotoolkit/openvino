// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "rope_inst.h"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct RopeOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::rope::opt")
    explicit RopeOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_types = {
            ov::element::f32,
            ov::element::f16,
            ov::element::bf16,
        };

        const auto& in0_layout = node.get_input_layout(0);
        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        const auto& desc = node.as<rope>().get_primitive();
        if (desc->fuse_rms_norm) {
            const auto& cfg = desc->config;
            if (cfg.is_qwen || cfg.is_chatglm || cfg.is_ltx_video || cfg.is_interleaved || cfg.input_interleaved ||
                cfg.output_trans0213 || cfg.support_2d_rope || cfg.support_3d_rope || cfg.slice_start != 0 ||
                cfg.slice_stop != 0 || cfg.gather_position_arg_id != 0 || cfg.rotary_ndims == 0 ||
                in0_layout.data_type == ov::element::bf16 || out_layout.data_type == ov::element::bf16 ||
                node.get_dependencies().size() < 4) {
                return false;
            }
            const auto& cos_layout = node.get_input_layout(1);
            const auto& gamma_layout = node.get_input_layout(3);
            if (!one_of(gamma_layout.format, supported_fmts) || gamma_layout.data_type == ov::element::bf16 ||
                !one_of(gamma_layout.data_type, supported_types)) {
                return false;
            }
            const size_t vec_size = in0_layout.data_type == ov::element::f16 ? 16 : 8;
            if (cfg.rotary_ndims % (2 * vec_size) != 0 ||
                (cos_layout.data_type == ov::element::f32 && in0_layout.data_type != cos_layout.data_type)) {
                return false;
            }
            const auto& out_shape = out_layout.get_partial_shape();
            size_t head_size = cfg.head_size;
            if (out_shape.rank().is_static() && out_shape.size() > 0 && out_shape[out_shape.size() - 1].is_static()) {
                head_size = static_cast<size_t>(out_shape[out_shape.size() - 1].get_length());
            } else if (gamma_layout.get_partial_shape().is_static()) {
                head_size = ov::shape_size(gamma_layout.get_partial_shape().to_shape());
            }
            if (head_size < cfg.rotary_ndims) {
                return false;
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl

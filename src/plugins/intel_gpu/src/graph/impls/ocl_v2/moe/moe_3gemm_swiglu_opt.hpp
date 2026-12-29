// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <memory>
#include <utility>

#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "moe_3gemm_base.hpp"
#include "moe_3gemm_expert_check.hpp"
#include "moe_3gemm_int3_weights.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

struct moe_3gemm_swiglu_opt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::moe::moe_3gemm_swiglu_opt")
    explicit moe_3gemm_swiglu_opt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        // TODO(MOE): support more precision
        static constexpr std::array supported_types = {
            ov::element::f16,
        };

        const auto& in0_layout = node.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        using Idx = MOE3GemmInputIndex;
        const auto dt_of = [&](Idx idx) {
            return ov::element::Type(node.get_input_layout(static_cast<size_t>(idx)).data_type);
        };
        const auto desc = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive());
        const auto& config = desc->_config;
        if (desc->_is_gemm2_bias_swiglu_clamp) {
            if (desc->_otd.lru_expert_num > 0 || config.num_shared_expert > 0 || config.num_expert == 0 || config.num_expert > 256) {
                return false;
            }
            static constexpr std::array gemm2_wei_types = {
                ov::element::u4,
                ov::element::i4,
                ov::element::u8,
                ov::element::i8,
            };
            if (dt_of(Idx::WEIGHT_1) != ov::element::f16 || dt_of(Idx::SCALE_1) != ov::element::f16) {
                return false;
            }
            static constexpr std::array gemm2_weights = {Idx::WEIGHT_0, Idx::WEIGHT_2};
            static constexpr std::array gemm2_scales = {Idx::SCALE_0, Idx::SCALE_2};
            static constexpr std::array gemm2_zps = {Idx::ZP_0, Idx::ZP_2};
            for (size_t i = 0; i < gemm2_weights.size(); ++i) {
                const auto wei_dt = dt_of(gemm2_weights[i]);
                if (!one_of(wei_dt, gemm2_wei_types) || dt_of(gemm2_scales[i]) != ov::element::f16) {
                    return false;
                }
                const auto zp_layout = node.get_input_layout(static_cast<size_t>(gemm2_zps[i]));
                if (gemm_has_zp(config.has_zp, zp_layout)) {
                    const auto zp_dt = dt_of(gemm2_zps[i]);
                    const bool zp_width_ok = zp_dt.bitwidth() == wei_dt.bitwidth() || (wei_dt.bitwidth() == 4 && zp_dt.bitwidth() == 8);
                    if (!one_of(zp_dt, get_moe_zero_point_types()) || !zp_width_ok) {
                        return false;
                    }
                }
            }
            return true;
        }

        const auto layout_of = [&](size_t idx) {
            return node.get_input_layout(idx);
        };
        // The routed experts and the shared expert, if any, are validated independently: a shared expert compressed
        // otherwise than the routed ones runs on batched GEMV dispatches of its own.
        const bool has_shared = has_shared_expert(config, node.get_dependencies().size());
        for (const bool shared : {false, true}) {
            if (shared && !has_shared) {
                continue;
            }
            std::array<MoeGemmCompression, 3> gemms;
            for (size_t gemm = 0; gemm < gemms.size(); ++gemm) {
                const auto first = moe_weight_input(gemm, shared);
                const auto zp = layout_of(first + 2);
                const bool has_zp = gemm_has_zp(config.has_zp, zp);
                // Scales [experts, N, groups, 1] of constant weights; the group size of a dynamic one is not checked
                const auto scale_layout = layout_of(first + 1);
                const size_t k = gemm == 2 ? config.inter_size : config.hidden_size;
                const auto scale_shape = scale_layout.get_partial_shape();
                size_t group_size = 0;
                if (scale_shape.is_static()) {
                    const size_t groups = scale_shape.size() >= 3 ? static_cast<size_t>(scale_shape[2].get_length()) : 1;
                    // a K that the groups do not divide is no group size
                    group_size = groups != 0 && k % groups == 0 ? k / groups : 1;
                }
                gemms[gemm] = {layout_of(first).data_type,
                               scale_layout.data_type,
                               has_zp ? ov::element::Type(zp.data_type) : ov::element::Type(ov::element::dynamic),
                               group_size,
                               k,
                               has_zp && zp.is_static() && zp.count() == 1};
            }
            if (!is_supported_expert_compression(gemms, ov::element::f16)) {
                return false;
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl

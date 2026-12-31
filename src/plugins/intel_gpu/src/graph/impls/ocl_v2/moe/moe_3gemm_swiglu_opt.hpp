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

        const auto& config = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive())->_config;
        const auto layout_of = [&](size_t idx) {
            return node.get_input_layout(idx);
        };
        // The routed experts and the shared expert, if any, are validated independently: a shared expert compressed
        // otherwise than the routed ones runs on batched GEMV dispatches of its own.
        const bool has_shared = has_shared_expert(config, node.get_dependencies().size());
        const bool has_gate = first_gemm(config) == 0;
        // The kernels compute the shared expert as act(gate) * up
        if (has_shared && !has_gate) {
            return false;
        }
        for (const bool shared : {false, true}) {
            if (shared && !has_shared) {
                continue;
            }
            std::array<MoeGemmCompression, 3> gemms;
            for (size_t gemm = first_gemm(config); gemm < gemms.size(); ++gemm) {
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
            if (!has_gate) {
                // The u3 kernels compute act(gate) * up
                if (gemms[1].weight == ov::element::u3) {
                    return false;
                }
                // Up has the gate_up GEMV to itself, so there is no gate to agree with
                gemms[0] = gemms[1];
            }
            if (!is_supported_expert_compression(gemms, ov::element::f16)) {
                return false;
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl

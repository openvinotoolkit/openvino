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

// Symmetric GEMMs keep an empty placeholder zero point while the others of the layer may be asymmetric
inline bool gemm_has_zp(bool config_has_zp, const layout& zp) {
    return config_has_zp && zp.data_type != data_types::dynamic && zp.count() != 0;
}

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
        const auto& config = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive())->_config;
        const auto layout_of = [&](size_t idx) {
            return node.get_input_layout(idx);
        };
        // The routed experts and the shared expert, if any, are validated independently: a shared expert compressed
        // otherwise than the routed ones runs on batched GEMV dispatches of its own.
        const bool has_shared = config.num_shared_expert > 0 && node.get_dependencies().size() > static_cast<size_t>(Idx::SHARED_GATE_WEIGHT);
        for (const bool shared : {false, true}) {
            if (shared && !has_shared) {
                continue;
            }
            std::array<MoeGemmCompression, 3> gemms;
            for (size_t gemm = 0; gemm < gemms.size(); ++gemm) {
                const auto first = moe_weight_input(gemm, shared);
                const auto zp = layout_of(first + 2);
                gemms[gemm] = {layout_of(first).data_type,
                               layout_of(first + 1).data_type,
                               gemm_has_zp(config.has_zp, zp) ? ov::element::Type(zp.data_type) : ov::element::Type(ov::element::dynamic)};
            }
            if (!is_supported_expert_compression(gemms)) {
                return false;
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl

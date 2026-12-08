// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "moe_3gemm_base.hpp"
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
        const auto dt_of = [&](Idx idx) {
            return ov::element::Type(node.get_input_layout(static_cast<size_t>(idx)).data_type);
        };
        const auto is_signed = [](ov::element::Type dt) {
            return dt == ov::element::i4 || dt == ov::element::i8;
        };

        // Only support weight: u4, i4, u8, i8, u3 (u3 runs prefill, and decode where the u3 batched GEMV doesn't apply, on the
        // grouped GEMM path)
        static constexpr std::array supported_wei_type = {
            ov::element::u4,
            ov::element::i4,
            ov::element::u8,
            ov::element::i8,
            ov::element::u3,
        };
        // Only support scale: f16
        static constexpr std::array supported_scale_type = {
            ov::element::f16,
        };
        // Only support zp: u4, i4, u8, i8 (skip check for symmetric quantization where ZP is element::dynamic placeholder)
        static constexpr std::array supported_zp_type = {
            ov::element::u4,  // asym-quant type
            ov::element::i4,  // sym-quant type
            ov::element::u8,  // asym-quant type
            ov::element::i8,  // sym-quant type
        };
        const auto& config = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive())->_config;

        // The routed experts, then the shared expert, whose compression may differ (it has GEMV kernels of its own then)
        const bool has_shared = config.num_shared_expert > 0 && node.get_dependencies().size() > static_cast<size_t>(Idx::SHARED_GATE_WEIGHT);
        const auto input = [](bool shared, size_t gemm, size_t offset) {
            const auto first = static_cast<size_t>(shared ? Idx::SHARED_GATE_WEIGHT : Idx::WEIGHT_0);
            return static_cast<Idx>(first + 3 * gemm + offset);
        };
        const auto layout_of = [&](Idx idx) {
            return node.get_input_layout(static_cast<size_t>(idx));
        };
        const auto has_zp_of = [&](Idx idx) {
            return gemm_has_zp(config.has_zp, layout_of(idx));
        };
        const auto zp_type = [&](bool shared, size_t gemm) {
            const auto idx = input(shared, gemm, 2);
            return has_zp_of(idx) ? dt_of(idx) : ov::element::Type{ov::element::dynamic};
        };
        // Leave the existing u3 implementation and the routed-only MoE contract unchanged.
        const bool check_shared_compression = has_shared && dt_of(Idx::WEIGHT_0) != ov::element::u3;
        const auto routed_type = dt_of(Idx::WEIGHT_0);
        const auto shared_gate_type = has_shared ? dt_of(Idx::SHARED_GATE_WEIGHT) : routed_type;
        const bool mixed_precision = shared_gate_type != routed_type;
        for (const bool shared : {false, true}) {
            if (shared && !has_shared) {
                continue;
            }
            for (size_t i = 0; i < 3; ++i) {
                const auto wei_dt = dt_of(input(shared, i, 0));
                if (!one_of(wei_dt, supported_wei_type) || !one_of(dt_of(input(shared, i, 1)), supported_scale_type)) {
                    return false;
                }
                if (check_shared_compression) {
                    const auto zp_dt = zp_type(shared, i);
                    if (zp_dt != ov::element::dynamic && zp_dt != ov::element::u4 && zp_dt != ov::element::u8) {
                        return false;
                    }
                    if (!shared && (wei_dt != routed_type || zp_dt != zp_type(false, 0))) {
                        return false;
                    }
                    if (!shared) {
                        const auto k = i == 2 ? config.inter_size : config.hidden_size;
                        const auto n = i == 2 ? config.hidden_size : config.inter_size;
                        const auto group_size = get_group_size(config, k);
                        if (group_size == 0 || k % group_size != 0 || layout_of(input(false, i, 1)).count() != config.num_expert * n * (k / group_size)) {
                            return false;
                        }
                    }
                    if (shared && (mixed_precision ? (routed_type.bitwidth() != 4 || wei_dt.bitwidth() != 8) : wei_dt != routed_type)) {
                        return false;
                    }
                    if (shared && i == 1 &&
                        (wei_dt != shared_gate_type || zp_dt != zp_type(true, 0) ||
                         layout_of(input(true, 1, 1)).get_partial_shape() != layout_of(input(true, 0, 1)).get_partial_shape())) {
                        return false;
                    }
                }
                // Signedness and zero points are per GEMV kernel: gate and up share one, down has its own
                const bool has_zp = has_zp_of(input(shared, i, 2));
                if (i == 1 && (is_signed(wei_dt) != is_signed(dt_of(input(shared, 0, 0))) || has_zp != has_zp_of(input(shared, 0, 2)))) {
                    return false;
                }
                if (has_zp) {
                    const auto zp_dt = dt_of(input(shared, i, 2));
                    // The batched GEMV reads 4-bit zero points packed and 8-bit ones unpacked, but only the 4-bit GEMV
                    // takes both: 4-bit weights accept 4-bit or u8 zero points (GGUF Q4_1/Q4_K), 8-bit weights 8-bit ones.
                    // u3 never runs it (OneDNN grouped GEMM) and its zp is u8, so it is exempt.
                    const bool zp_width_ok =
                        wei_dt == ov::element::u3 || zp_dt.bitwidth() == wei_dt.bitwidth() || (wei_dt.bitwidth() == 4 && zp_dt == ov::element::u8);
                    if (!one_of(zp_dt, supported_zp_type) || !zp_width_ok) {
                        return false;
                    }
                }
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl

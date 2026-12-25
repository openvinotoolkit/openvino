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

        const auto desc = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive());
        if (desc->_gguf_sg_weights) {
            const auto matches_weight_shape = [](const cldnn::layout& weight, ov::Shape expected) {
                if (weight.is_dynamic())
                    return false;
                const auto shape = weight.get_shape();
                if (shape == expected)
                    return true;
                expected.resize(4, 1);
                return shape == expected;
            };
            const auto& config = desc->_config;
            if (config.expert_type != ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU ||
                config.activation_type != ov::op::internal::MOE::Activation_type::SWIGLU || config.num_shared_expert > 1 || desc->_otd.lru_expert_num != 0 ||
                desc->input.size() != (config.num_shared_expert == 1 ? 22 : 12) || config.num_expert == 0 || config.hidden_size == 0 ||
                config.inter_size == 0 || config.hidden_size % 256 != 0 || config.inter_size % 256 != 0 || config.top_k == 0 ||
                config.top_k > config.num_expert) {
                return false;
            }
            static constexpr std::array sg_types = {ov::element::ggufq4k, ov::element::ggufq5k, ov::element::ggufq6k};
            const auto gate_type = node.get_input_layout(3).data_type;
            if (node.get_input_layout(6).data_type != gate_type || node.get_input_layout(1).data_type != ov::element::f16 ||
                node.get_input_layout(2).data_type != ov::element::i32) {
                return false;
            }
            for (size_t index : {size_t{3}, size_t{6}, size_t{9}}) {
                const auto& weight = node.get_input_layout(index);
                const ov::Shape expected = index == 9 ? ov::Shape{config.num_expert, config.hidden_size, config.inter_size}
                                                      : ov::Shape{config.num_expert, config.inter_size, config.hidden_size};
                if (!node.get_dependency(index).is_constant() || !one_of(weight.data_type, sg_types) || !matches_weight_shape(weight, expected) ||
                    weight.format != format::bfyx || weight.data_padding != padding()) {
                    return false;
                }
            }
            if (config.num_shared_expert == 1) {
                for (size_t index : {size_t{12}, size_t{15}, size_t{18}}) {
                    const auto& weight = node.get_input_layout(index);
                    const ov::Shape expected =
                        index == 18 ? ov::Shape{config.hidden_size, config.inter_size} : ov::Shape{config.inter_size, config.hidden_size};
                    if (!node.get_dependency(index).is_constant() || weight.data_type != ov::element::ggufq80 ||
                        !matches_weight_shape(weight, expected) || weight.format != format::bfyx || weight.data_padding != padding()) {
                        return false;
                    }
                }
                const auto& scalar = node.get_input_layout(21);
                if (!node.get_dependency(21).is_constant() || scalar.data_type != ov::element::f16 || scalar.is_dynamic() ||
                    scalar.count() != config.hidden_size || scalar.format != format::bfyx || scalar.data_padding != padding()) {
                    return false;
                }
            }
            return in0_layout.data_padding == padding() && out_layout.data_padding == padding();
        }

        const auto& config = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive())->_config;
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

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/moe_compressed.hpp"

namespace ov::op::internal {

MOECompressed::MOECompressed(const OutputVector& args, const Config& config) : MOE(args, config), m_config(config) {
    constructor_validate_and_infer_types();
}

std::shared_ptr<ov::Node> MOECompressed::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);

    return std::make_shared<MOECompressed>(new_args, m_config);
}

void MOECompressed::validate_and_infer_types() {
    auto output_type = m_config.out_type == ov::element::dynamic ? get_input_element_type(0) : m_config.out_type;

    set_output_type(0, output_type, get_input_partial_shape(0));

    if (m_config.expert_type == Expert_type::GEMM2_BIAS_SWIGLU_CLAMP) {
        NODE_VALIDATION_CHECK(this,
                              m_config.activation_type == Activation_type::SWIGLU,
                              "GEMM2_BIAS_SWIGLU_CLAMP expert type only supports SWIGLU activation");
    }

    // Check that routing_weights and router_topk_output_indices have the same shape
    const auto& routing_weights_shape = get_input_partial_shape(1);
    const auto& topk_indices_shape = get_input_partial_shape(2);
    NODE_VALIDATION_CHECK(this,
                          routing_weights_shape == topk_indices_shape,
                          "routing_weights shape ",
                          routing_weights_shape,
                          " must be compatible with router_topk_output_indices shape ",
                          topk_indices_shape);

    // Config carries a single group_size; gate/up/down must share it.
    auto check_scale = [&](size_t scale_idx, size_t K, const char* name) {
        if (scale_idx >= get_input_size())
            return;
        const auto& s = get_input_partial_shape(scale_idx);
        OPENVINO_ASSERT(s.is_static() && s.size() >= 3,
                        "MOECompressed ",
                        name,
                        " scale shape must be static rank>=3, got ",
                        s);
        const auto num_groups = static_cast<size_t>(s[2].get_length());
        OPENVINO_ASSERT(K % num_groups == 0,
                        "MOECompressed ",
                        name,
                        " K=",
                        K,
                        " not divisible by scale num_groups=",
                        num_groups);
        const size_t expected_group_size = K / num_groups;
        if (m_config.group_size != std::numeric_limits<size_t>::max()) {
            OPENVINO_ASSERT(expected_group_size == m_config.group_size,
                            "MOECompressed ",
                            name,
                            " scale shape implies group_size=",
                            expected_group_size,
                            " but config.group_size=",
                            m_config.group_size,
                            " (K=",
                            K,
                            ", scale_shape=",
                            s,
                            ", num_groups=",
                            num_groups,
                            ")");
        } else {
            OPENVINO_ASSERT(num_groups == 1,
                            "MOECompressed config.group_size==SIZE_MAX (per-channel) but ",
                            name,
                            " scale has num_groups=",
                            num_groups);
        }
    };
    auto check_zp = [&](size_t zp_idx, const char* name, bool allow_placeholder = false) {
        if (zp_idx >= get_input_size())
            return;
        // dynamic-typed zp = symmetric placeholder.
        const bool zp_dynamic = get_input_element_type(zp_idx) == ov::element::dynamic;
        if (m_config.has_zp && !allow_placeholder) {
            OPENVINO_ASSERT(!zp_dynamic,
                            "MOECompressed config.has_zp=true but ",
                            name,
                            " zp input has dynamic element type");
        } else if (!m_config.has_zp) {
            OPENVINO_ASSERT(zp_dynamic,
                            "MOECompressed config.has_zp=false but ",
                            name,
                            " zp input has non-dynamic element type");
        }
    };

    // Cross-check config ofm/K/num_expert against weight shapes (scale check only proves config-internal coherence).
    auto check_weight = [&](size_t weight_idx, size_t expected_ofm, size_t expected_K, const char* name) {
        if (weight_idx >= get_input_size())
            return;
        const auto& s = get_input_partial_shape(weight_idx);
        NODE_VALIDATION_CHECK(
            this,
            s.is_static() && (s.size() == 3 || s.size() == 4),
            "MOECompressed ",
            name,
            " weight shape must be static rank-3 [E, ofm, K] or rank-4 [E, ofm, K_groups, group_size], got ",
            s);
        NODE_VALIDATION_CHECK(this,
                              static_cast<size_t>(s[1].get_length()) == expected_ofm,
                              "MOECompressed ",
                              name,
                              " weight at idx=",
                              weight_idx,
                              " has ofm=",
                              s[1].get_length(),
                              " (shape=",
                              s,
                              ") but config-derived ofm=",
                              expected_ofm);
        const size_t actual_K = (s.size() == 4)
                                    ? static_cast<size_t>(s[2].get_length()) * static_cast<size_t>(s[3].get_length())
                                    : static_cast<size_t>(s[2].get_length());
        NODE_VALIDATION_CHECK(this,
                              actual_K == expected_K,
                              "MOECompressed ",
                              name,
                              " weight at idx=",
                              weight_idx,
                              " has K=",
                              actual_K,
                              " (shape=",
                              s,
                              ") but config-derived K=",
                              expected_K);
        if (m_config.num_expert > 0) {
            NODE_VALIDATION_CHECK(this,
                                  static_cast<size_t>(s[0].get_length()) == m_config.num_expert,
                                  "MOECompressed ",
                                  name,
                                  " weight num_experts=",
                                  s[0].get_length(),
                                  " disagrees with config.num_expert=",
                                  m_config.num_expert);
        }
    };

    // The output takes the shape of hidden_states, so they must end in hidden_size.
    auto check_hidden_states = [&]() {
        const auto& s = get_input_partial_shape(0);
        if (s.rank().is_dynamic() || s.size() == 0 || s[-1].is_dynamic())
            return;
        NODE_VALIDATION_CHECK(this,
                              static_cast<size_t>(s[-1].get_length()) == m_config.hidden_size,
                              "MOECompressed hidden_states shape ",
                              s,
                              " does not end in config.hidden_size=",
                              m_config.hidden_size);
    };

    // Subclasses (e.g. MOE3GemmFusedCompressed) use different layouts — gate by canonical input count.
    const size_t expected_gemm3_inputs = 12;
    const size_t expected_gemm2_no_zp = 9;
    const size_t expected_gemm2_with_zp = 11;

    if (m_config.expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU &&
        get_input_size() == expected_gemm3_inputs) {
        // hidden, routing, topk, gate_{w,scale,zp}, up_{w,scale,zp}, down_{w,scale,zp} [, shared...]
        check_hidden_states();
        check_weight(3, m_config.inter_size, m_config.hidden_size, "GEMM3 gate");
        check_weight(6, m_config.inter_size, m_config.hidden_size, "GEMM3 up");
        check_weight(9, m_config.hidden_size, m_config.inter_size, "GEMM3 down");
        check_scale(4, m_config.hidden_size, "GEMM3 gate");
        check_scale(7, m_config.hidden_size, "GEMM3 up");
        check_scale(10, m_config.inter_size, "GEMM3 down");
        // A symmetric GEMM keeps its placeholder next to asymmetric ones (e.g. GGUF Q8_0 down with Q4_K gate/up)
        check_zp(5, "GEMM3 gate", true);
        check_zp(8, "GEMM3 up", true);
        check_zp(11, "GEMM3 down", true);
        OPENVINO_ASSERT(!m_config.has_zp || get_input_element_type(5) != ov::element::dynamic ||
                            get_input_element_type(8) != ov::element::dynamic ||
                            get_input_element_type(11) != ov::element::dynamic,
                        "MOECompressed config.has_zp=true but all GEMM3 zp inputs have dynamic element type");
    } else if (m_config.expert_type == ov::op::internal::MOE::Expert_type::GEMM2_BIAS_SWIGLU_CLAMP &&
               (get_input_size() == expected_gemm2_no_zp || get_input_size() == expected_gemm2_with_zp)) {
        // hidden, routing, topk, gate_up_{w,scale,[zp,]bias}, down_{w,scale,[zp,]bias}.
        // inter_size is the fused gate_up dim; down K = inter_size / 2.
        const size_t gate_up_w_idx = 3;
        const size_t gate_up_scale_idx = 4;
        const size_t gate_up_zp_idx = m_config.has_zp ? 5 : SIZE_MAX;
        const size_t down_w_idx = m_config.has_zp ? 7 : 6;
        const size_t down_scale_idx = m_config.has_zp ? 8 : 7;
        const size_t down_zp_idx = m_config.has_zp ? 9 : SIZE_MAX;
        check_hidden_states();
        check_weight(gate_up_w_idx, m_config.inter_size, m_config.hidden_size, "GEMM2 gate_up");
        check_weight(down_w_idx, m_config.hidden_size, m_config.inter_size / 2, "GEMM2 down");
        check_scale(gate_up_scale_idx, m_config.hidden_size, "GEMM2 gate_up");
        check_scale(down_scale_idx, m_config.inter_size / 2, "GEMM2 down");
        check_zp(gate_up_zp_idx, "GEMM2 gate_up");
        check_zp(down_zp_idx, "GEMM2 down");
    }
}

bool MOECompressed::visit_attributes(ov::AttributeVisitor& visitor) {
    // The parent class MOE has its own m_config. After visiting its attributes, copy the MOE::Config fields into
    // MOECompressed::m_config.
    MOE::visit_attributes(visitor);
    static_cast<MOE::Config&>(m_config) = MOE::get_config();
    visitor.on_attribute("hidden_size", m_config.hidden_size);
    visitor.on_attribute("inter_size", m_config.inter_size);
    visitor.on_attribute("num_expert", m_config.num_expert);
    visitor.on_attribute("num_shared_expert", m_config.num_shared_expert);
    visitor.on_attribute("top_k", m_config.top_k);
    visitor.on_attribute("group_size", m_config.group_size);
    visitor.on_attribute("has_batch_dim", m_config.has_batch_dim);
    visitor.on_attribute("has_zp", m_config.has_zp);
    visitor.on_attribute("out_type", m_config.out_type);
    if (m_config.scale_factor.has_value())
        visitor.on_attribute("scale_factor", m_config.scale_factor.value());
    return true;
}

}  // namespace ov::op::internal

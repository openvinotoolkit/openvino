// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_shared_expert.hpp"

#include <limits>
#include <memory>
#include <optional>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
namespace {

struct CompressedWeightParts {
    std::shared_ptr<ov::op::v0::Constant> weight;
    std::shared_ptr<ov::op::v0::Constant> scale;
    std::shared_ptr<ov::op::v0::Constant> zp;
    size_t ofm = 0;
    size_t k_dim = 0;
    size_t num_groups = 0;
    size_t group_size = 0;
};

bool is_supported_shared_weight_type(const ov::element::Type& et) {
    return et == ov::element::u4 || et == ov::element::i4 || et == ov::element::u8 || et == ov::element::i8;
}

ov::Output<ov::Node> unwrap_convert_and_reshape(ov::Output<ov::Node> out) {
    while (true) {
        if (auto conv = ov::as_type_ptr<ov::op::v0::Convert>(out.get_node_shared_ptr())) {
            out = conv->input_value(0);
            continue;
        }
        if (auto rsh = ov::as_type_ptr<ov::op::v1::Reshape>(out.get_node_shared_ptr())) {
            out = rsh->input_value(0);
            continue;
        }
        break;
    }
    return out;
}

std::shared_ptr<ov::op::v0::Constant> extract_const_unwrapping_convert(const ov::Output<ov::Node>& out) {
    auto cur = out;
    if (auto conv = ov::as_type_ptr<ov::op::v0::Convert>(cur.get_node_shared_ptr())) {
        cur = conv->input_value(0);
    }
    if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(cur.get_node_shared_ptr())) {
        return c;
    }
    return ov::util::get_constant_from_source(out);
}

std::optional<CompressedWeightParts> extract_compressed_weight(const ov::Output<ov::Node>& input) {
    auto cur = input;
    if (auto conv = ov::as_type_ptr<ov::op::v0::Convert>(cur.get_node_shared_ptr())) {
        cur = conv->input_value(0);
    }
    if (auto rsh = ov::as_type_ptr<ov::op::v1::Reshape>(cur.get_node_shared_ptr())) {
        cur = rsh->input_value(0);
    }
    auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(cur.get_node_shared_ptr());
    if (!mul) {
        return std::nullopt;
    }

    auto try_extract = [&](const ov::Output<ov::Node>& decomp_out,
                           const ov::Output<ov::Node>& scale_out) -> std::optional<CompressedWeightParts> {
        auto scale_const = extract_const_unwrapping_convert(scale_out);
        if (!scale_const) {
            return std::nullopt;
        }
        if (scale_const->get_element_type() != ov::element::f16) {
            auto scale_f16 = ov::util::get_constant_from_source(
                std::make_shared<ov::op::v0::Convert>(scale_const, ov::element::f16));
            if (!scale_f16) {
                return std::nullopt;
            }
            scale_const = scale_f16;
        }

        ov::Output<ov::Node> w_conv_out = decomp_out;
        std::shared_ptr<ov::op::v0::Constant> zp_const;
        if (auto sub = ov::as_type_ptr<ov::op::v1::Subtract>(decomp_out.get_node_shared_ptr())) {
            w_conv_out = sub->input_value(0);
            zp_const = extract_const_unwrapping_convert(sub->input_value(1));
            if (!zp_const) {
                return std::nullopt;
            }
        }

        auto w_conv = ov::as_type_ptr<ov::op::v0::Convert>(w_conv_out.get_node_shared_ptr());
        if (!w_conv) {
            return std::nullopt;
        }
        auto w_node = unwrap_convert_and_reshape(w_conv->input_value(0)).get_node_shared_ptr();
        auto weight_const = ov::as_type_ptr<ov::op::v0::Constant>(w_node);
        if (!weight_const || !is_supported_shared_weight_type(weight_const->get_element_type())) {
            return std::nullopt;
        }

        const auto& w_shape = weight_const->get_shape();
        CompressedWeightParts parts;
        parts.weight = weight_const;
        parts.scale = scale_const;
        parts.zp = zp_const;
        if (w_shape.size() == 3) {
            parts.ofm = w_shape[0];
            parts.num_groups = w_shape[1];
            parts.group_size = w_shape[2];
            parts.k_dim = parts.num_groups * parts.group_size;
        } else if (w_shape.size() == 2) {
            parts.ofm = w_shape[0];
            parts.k_dim = w_shape[1];
            parts.num_groups = 1;
            parts.group_size = std::numeric_limits<size_t>::max();
        } else {
            return std::nullopt;
        }

        if (ov::shape_size(parts.scale->get_shape()) != parts.ofm * parts.num_groups) {
            return std::nullopt;
        }
        if (parts.zp && ov::shape_size(parts.zp->get_shape()) != parts.ofm * parts.num_groups) {
            return std::nullopt;
        }
        return parts;
    };

    if (auto res = try_extract(mul->input_value(0), mul->input_value(1))) {
        return res;
    }
    return try_extract(mul->input_value(1), mul->input_value(0));
}

bool append_compressed_shared_weight(ov::OutputVector& out,
                                     const CompressedWeightParts& parts,
                                     const ov::op::internal::MOECompressed& moe,
                                     size_t routed_w_idx,
                                     size_t routed_s_idx,
                                     size_t routed_zp_idx,
                                     size_t expected_ofm,
                                     size_t expected_k) {
    const auto& config = moe.get_config();
    if (parts.ofm != expected_ofm || parts.k_dim != expected_k) {
        return false;
    }
    if (parts.weight->get_element_type() != moe.get_input_element_type(routed_w_idx)) {
        return false;
    }

    const auto& routed_w_ps = moe.get_input_partial_shape(routed_w_idx);
    const auto& routed_s_ps = moe.get_input_partial_shape(routed_s_idx);
    if (!routed_w_ps.is_static() || !routed_s_ps.is_static() || routed_s_ps.size() < 3) {
        return false;
    }
    const auto routed_num_groups = static_cast<size_t>(routed_s_ps[2].get_length());
    if (parts.num_groups != routed_num_groups) {
        return false;
    }
    if (config.has_zp) {
        if (!parts.zp || parts.zp->get_element_type() != moe.get_input_element_type(routed_zp_idx)) {
            return false;
        }
    } else if (parts.zp) {
        return false;
    }

    const ov::Shape target_w_shape = (routed_w_ps.size() == 4)
                                         ? ov::Shape{1, parts.ofm, parts.num_groups, parts.k_dim / parts.num_groups}
                                         : ov::Shape{1, parts.ofm, parts.k_dim};
    const ov::Shape target_s_shape =
        (routed_s_ps.size() == 4) ? ov::Shape{1, parts.ofm, parts.num_groups, 1} : ov::Shape{1, parts.ofm, parts.num_groups};

    out.push_back(std::make_shared<ov::op::v0::Constant>(*parts.weight, target_w_shape));
    out.push_back(std::make_shared<ov::op::v0::Constant>(*parts.scale, target_s_shape));
    if (config.has_zp) {
        out.push_back(std::make_shared<ov::op::v0::Constant>(*parts.zp, target_s_shape));
    } else {
        out.push_back(ov::op::v0::Constant::create(ov::element::dynamic, ov::Shape{0}, {}));
    }
    return true;
}

std::shared_ptr<ov::op::v0::Constant> decompress_shared_gate_weight_to_f16(const ov::Output<ov::Node>& input,
                                                                           size_t expected_hidden_size) {
    auto c = ov::util::get_constant_from_source(input);
    if (!c) {
        c = extract_const_unwrapping_convert(input);
    }
    if (c) {
        if (ov::shape_size(c->get_shape()) != expected_hidden_size) {
            return nullptr;
        }
        if (c->get_element_type() != ov::element::f16) {
            auto conv = std::make_shared<ov::op::v0::Convert>(c, ov::element::f16);
            ov::Tensor out_t(ov::element::f16, c->get_shape());
            ov::TensorVector outs{out_t};
            if (!conv->evaluate(outs, {c->get_tensor_view()})) {
                return nullptr;
            }
            c = std::make_shared<ov::op::v0::Constant>(outs[0]);
        }
        return std::make_shared<ov::op::v0::Constant>(*c, ov::Shape{expected_hidden_size});
    }

    auto parts = extract_compressed_weight(input);
    if (!parts || parts->ofm * parts->k_dim != expected_hidden_size) {
        return nullptr;
    }

    const auto& w_shape = parts->weight->get_shape();
    const ov::Shape scale_shape =
        (w_shape.size() == 3) ? ov::Shape{parts->ofm, parts->num_groups, 1} : ov::Shape{parts->ofm, 1};

    auto w_f16_node = std::make_shared<ov::op::v0::Convert>(parts->weight, ov::element::f16);
    ov::Tensor w_f16(ov::element::f16, w_shape);
    ov::TensorVector w_outs{w_f16};
    if (!w_f16_node->evaluate(w_outs, {parts->weight->get_tensor_view()})) {
        return nullptr;
    }

    ov::Tensor decomp_t = w_f16;
    if (parts->zp) {
        auto zp_reshaped = std::make_shared<ov::op::v0::Constant>(*parts->zp, scale_shape);
        auto zp_f16_node = std::make_shared<ov::op::v0::Convert>(zp_reshaped, ov::element::f16);
        ov::Tensor zp_f16(ov::element::f16, scale_shape);
        ov::TensorVector zp_outs{zp_f16};
        if (!zp_f16_node->evaluate(zp_outs, {zp_reshaped->get_tensor_view()})) {
            return nullptr;
        }
        auto sub_node = std::make_shared<ov::op::v1::Subtract>(
            std::make_shared<ov::op::v0::Constant>(w_f16),
            std::make_shared<ov::op::v0::Constant>(zp_f16));
        ov::Tensor sub_out(ov::element::f16, w_shape);
        ov::TensorVector sub_outs{sub_out};
        if (!sub_node->evaluate(sub_outs, {w_f16, zp_f16})) {
            return nullptr;
        }
        decomp_t = sub_out;
    }

    auto scale_reshaped = std::make_shared<ov::op::v0::Constant>(*parts->scale, scale_shape);
    auto mul_node = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v0::Constant>(decomp_t),
        scale_reshaped);
    ov::Tensor mul_out(ov::element::f16, w_shape);
    ov::TensorVector mul_outs{mul_out};
    if (!mul_node->evaluate(mul_outs, {decomp_t, scale_reshaped->get_tensor_view()})) {
        return nullptr;
    }

    auto flat = std::make_shared<ov::op::v0::Constant>(mul_out);
    return std::make_shared<ov::op::v0::Constant>(*flat, ov::Shape{expected_hidden_size});
}

}  // namespace

FuseMOESharedExpert::FuseMOESharedExpert() {
    using namespace ov::pass::pattern;

    // Match the MOE node (GEMM3_SWIGLU type, 6 inputs: hidden, routing, topk, gate, up, down)
    auto hidden_states_m = any_input();
    auto routing_weights_m = any_input();
    auto topk_m = any_input();
    auto gate_weight_m = any_input();
    auto up_weight_m = any_input();
    auto down_weight_m = any_input();

    auto is_gemm3_swiglu = [](const ov::Output<ov::Node>& output) {
        auto moe = ov::as_type_ptr<ov::op::internal::MOE>(output.get_node_shared_ptr());
        return moe && moe->get_config().expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
    };

    auto moe_base_m = wrap_type<ov::op::internal::MOE>({hidden_states_m, routing_weights_m, topk_m,
                                                         gate_weight_m, up_weight_m, down_weight_m},
                                                        is_gemm3_swiglu);

    // Match MOECompressed node (12 inputs: hidden, routing, topk, gate/scale/zp, up/scale/zp, down/scale/zp)
    auto gate_scale_m = any_input();
    auto gate_zp_m = any_input();
    auto up_scale_m = any_input();
    auto up_zp_m = any_input();
    auto down_scale_m = any_input();
    auto down_zp_m = any_input();

    auto moe_compressed_m = wrap_type<ov::op::internal::MOECompressed>(
        {hidden_states_m, routing_weights_m, topk_m,
         gate_weight_m, gate_scale_m, gate_zp_m,
         up_weight_m, up_scale_m, up_zp_m,
         down_weight_m, down_scale_m, down_zp_m},
        is_gemm3_swiglu);

    auto moe_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{moe_base_m, moe_compressed_m});
    // MoeOpFusion may insert Convert(f16 -> orig_type) and/or Reshape(2D -> 3D) after MOECompressed.
    auto moe_converted_m = optional<ov::op::v0::Convert>({moe_m});
    auto moe_out_m = optional<ov::op::v1::Reshape>({moe_converted_m, any_input()});

    // Shared expert subgraph:
    //   shared_gate = MatMul(shared_hidden, shared_gate_weight)
    //   shared_swish = Swish(shared_gate)
    //   shared_up   = MatMul(shared_hidden, shared_up_weight)
    //   shared_mul  = Mul(shared_swish, shared_up)
    //   shared_down = MatMul(shared_mul, shared_down_weight)
    //   Optional gating: sigmoid(MatMul(shared_hidden, gate_gate_weight)) * shared_down
    //   Optional reshape before Add
    auto shared_hidden_states_m = any_input();
    auto shared_gate_weight_m = any_input();
    auto shared_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_gate_weight_m});
    auto shared_swish_m = wrap_type<ov::op::v4::Swish>({shared_gate_m});
    auto shared_up_weight_m = any_input();
    auto shared_up_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_up_weight_m});
    // Multiply is commutative: handle both input orders
    auto shared_mul_m_1 = wrap_type<ov::op::v1::Multiply>({shared_swish_m, shared_up_m});
    auto shared_mul_m_2 = wrap_type<ov::op::v1::Multiply>({shared_up_m, shared_swish_m});
    auto shared_mul_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_mul_m_1, shared_mul_m_2});
    auto shared_down_weight_m = any_input();
    auto shared_down_m = wrap_type<ov::op::v0::MatMul>({shared_mul_m, shared_down_weight_m});

    // Optional sigmoid gating: sigmoid(MatMul(hidden, gate_gate)) * down
    auto shared_gate_gate_wei_m = any_input();
    auto shared_gate_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_gate_gate_wei_m});
    auto shared_gate_sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({shared_gate_gate_m});
    // Multiply is commutative: handle both input orders
    auto shared_expert_gated_m_1 = wrap_type<ov::op::v1::Multiply>({shared_gate_sigmoid_m, shared_down_m});
    auto shared_expert_gated_m_2 = wrap_type<ov::op::v1::Multiply>({shared_down_m, shared_gate_sigmoid_m});
    auto shared_expert_gated_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_expert_gated_m_1, shared_expert_gated_m_2});
    auto shared_expert_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_down_m, shared_expert_gated_m});
    auto shared_expert_reshaped_m = optional<ov::op::v1::Reshape>({shared_expert_m, any_input()});

    // Root: Add(MOE, SharedExpert) or Add(SharedExpert, MOE)
    auto add_1 = wrap_type<ov::op::v1::Add>({moe_out_m, shared_expert_reshaped_m});
    auto add_2 = wrap_type<ov::op::v1::Add>({shared_expert_reshaped_m, moe_out_m});
    auto root = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{add_1, add_2});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto root_node = pattern_map.at(root).get_node_shared_ptr();
        auto moe_node = pattern_map.at(moe_m).get_node_shared_ptr();
        auto moe = ov::as_type_ptr<ov::op::internal::MOE>(moe_node);
        if (!moe || transformation_callback(root_node)) {
            return false;
        }

        // any_input() may be spuriously bound on the non-gating branch — use sigmoid as ground truth.
        const bool has_gating = pattern_map.count(shared_gate_sigmoid_m) > 0;

        auto moe_compressed = ov::as_type_ptr<ov::op::internal::MOECompressed>(moe_node);
        if (moe_compressed) {
            const auto& cfg = moe_compressed->get_config();
            // moe_3gemm_swiglu_opt always applies sigmoid gating to the fused shared expert;
            // fusing an ungated shared expert with zero gate weights would halve its output.
            if (!has_gating || moe_compressed->get_input_size() != 12 || cfg.num_shared_expert != 0) {
                return false;
            }

            auto sh_gate_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(shared_gate_m).get_node_shared_ptr());
            auto sh_up_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(shared_up_m).get_node_shared_ptr());
            auto sh_down_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(shared_down_m).get_node_shared_ptr());
            auto sh_gg_mm = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(shared_gate_gate_m).get_node_shared_ptr());
            if (!sh_gate_mm || !sh_up_mm || !sh_down_mm || !sh_gg_mm ||
                sh_gate_mm->get_transpose_a() || !sh_gate_mm->get_transpose_b() ||
                sh_up_mm->get_transpose_a() || !sh_up_mm->get_transpose_b() ||
                sh_down_mm->get_transpose_a() || !sh_down_mm->get_transpose_b() ||
                sh_gg_mm->get_transpose_a()) {
                return false;
            }

            auto sh_gate = extract_compressed_weight(pattern_map.at(shared_gate_weight_m));
            auto sh_up = extract_compressed_weight(pattern_map.at(shared_up_weight_m));
            auto sh_down = extract_compressed_weight(pattern_map.at(shared_down_weight_m));
            if (!sh_gate || !sh_up || !sh_down) {
                return false;
            }

            auto gg_const = decompress_shared_gate_weight_to_f16(pattern_map.at(shared_gate_gate_wei_m), cfg.hidden_size);
            if (!gg_const) {
                return false;
            }

            OutputVector new_inputs;
            new_inputs.reserve(22);
            for (size_t i = 0; i < 12; ++i) {
                new_inputs.push_back(moe_compressed->input_value(i));
            }
            if (!append_compressed_shared_weight(new_inputs, *sh_gate, *moe_compressed, 3, 4, 5, cfg.inter_size, cfg.hidden_size) ||
                !append_compressed_shared_weight(new_inputs, *sh_up, *moe_compressed, 6, 7, 8, cfg.inter_size, cfg.hidden_size) ||
                !append_compressed_shared_weight(new_inputs, *sh_down, *moe_compressed, 9, 10, 11, cfg.hidden_size, cfg.inter_size)) {
                return false;
            }
            new_inputs.push_back(gg_const);

            auto new_cfg = cfg;
            new_cfg.num_shared_expert = 1;
            auto new_moe = std::make_shared<ov::op::internal::MOECompressed>(new_inputs, new_cfg);

            std::shared_ptr<ov::Node> replacement = new_moe;
            ov::NodeVector created{new_moe};

            if (pattern_map.count(moe_converted_m)) {
                auto conv = ov::as_type_ptr<ov::op::v0::Convert>(pattern_map.at(moe_converted_m).get_node_shared_ptr());
                if (conv && conv != moe_node) {
                    replacement = std::make_shared<ov::op::v0::Convert>(replacement, conv->get_destination_type());
                    created.push_back(replacement);
                }
            }
            if (pattern_map.count(moe_out_m)) {
                auto rsh = ov::as_type_ptr<ov::op::v1::Reshape>(pattern_map.at(moe_out_m).get_node_shared_ptr());
                if (rsh && rsh != moe_node) {
                    replacement = rsh->clone_with_new_inputs({replacement, rsh->input_value(1)});
                    created.push_back(replacement);
                }
            }

            if (replacement == new_moe) {
                new_moe->set_friendly_name(root_node->get_friendly_name());
            } else {
                new_moe->set_friendly_name(root_node->get_friendly_name() + "/MOECompressed");
                replacement->set_friendly_name(root_node->get_friendly_name());
            }
            ov::copy_runtime_info({moe_node, root_node}, created);
            ov::replace_node(root_node, replacement);
            return true;
        }

        // Base MOE (uncompressed 6-input op): keep direct Add(MOE, SharedExpert) behavior.
        if ((pattern_map.count(moe_converted_m) && pattern_map.at(moe_converted_m).get_node_shared_ptr() != moe_node) ||
            (pattern_map.count(moe_out_m) && pattern_map.at(moe_out_m).get_node_shared_ptr() != moe_node)) {
            return false;
        }

        OutputVector new_inputs;
        for (size_t i = 0; i < moe->get_input_size(); ++i) {
            new_inputs.push_back(moe->input_value(i));
        }
        new_inputs.push_back(pattern_map.at(shared_gate_weight_m));  // shared gate weight
        new_inputs.push_back(pattern_map.at(shared_up_weight_m));    // shared up weight
        new_inputs.push_back(pattern_map.at(shared_down_weight_m));  // shared down weight

        if (has_gating) {
            new_inputs.push_back(pattern_map.at(shared_gate_gate_wei_m));
        } else {
            // No gate_gate: dummy keeps input count consistent.
            size_t hidden_size = moe->get_output_partial_shape(0).rbegin()->get_length();
            new_inputs.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size, 1}, std::vector<float>(hidden_size, 0.0F)));
        }

        auto new_moe = std::make_shared<ov::op::internal::MOE>(new_inputs, moe->get_config());
        new_moe->set_friendly_name(root_node->get_friendly_name());
        ov::copy_runtime_info({moe_node, root_node}, new_moe);
        ov::replace_node(root_node, new_moe);

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOESharedExpert");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

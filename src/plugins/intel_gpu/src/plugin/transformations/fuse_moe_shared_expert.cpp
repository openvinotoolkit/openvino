// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_shared_expert.hpp"

#include <array>
#include <limits>
#include <memory>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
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

// Decompression chain of a group-compressed weight: Const -> Convert -> [Subtract(zp)] -> Multiply(scale) -> [Reshape] -> [Convert]
struct CompressedWeightPattern {
    std::shared_ptr<ov::Node> weights;
    std::shared_ptr<ov::Node> zp;
    std::shared_ptr<ov::Node> scale;
    std::shared_ptr<ov::Node> output;
};

CompressedWeightPattern make_compressed_weight_pattern() {
    using namespace ov::pass::pattern;
    CompressedWeightPattern p;
    p.weights = wrap_type<ov::op::v0::Constant>(type_matches_any({ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8}));
    auto weights_convert_m = wrap_type<ov::op::v0::Convert>({p.weights});
    p.zp = wrap_type<ov::op::v0::Constant>();
    auto zp_m = optional<ov::op::v0::Convert>({p.zp});
    auto sub_m = wrap_type<ov::op::v1::Subtract>({weights_convert_m, zp_m});
    p.scale = wrap_type<ov::op::v0::Constant>();
    auto mul_asym_m = wrap_type<ov::op::v1::Multiply>({sub_m, p.scale});
    auto mul_sym_m = wrap_type<ov::op::v1::Multiply>({weights_convert_m, p.scale});
    auto mul_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{mul_asym_m, mul_sym_m});
    auto reshape_m = optional<ov::op::v1::Reshape>({mul_m, any_input()});
    p.output = optional<ov::op::v0::Convert>({reshape_m});
    return p;
}

// Dequantizes a [N, groups, group_size] weight with [N, groups, 1] scale / zp into a flat f16 constant.
std::shared_ptr<ov::op::v0::Constant> dequantize_to_f16(const ov::op::v0::Constant& weights,
                                                        const ov::op::v0::Constant& scale,
                                                        const ov::op::v0::Constant* zp) {
    const auto& w_shape = weights.get_shape();
    if (w_shape.size() != 3 || scale.get_shape() != ov::Shape{w_shape[0], w_shape[1], 1} || (zp != nullptr && zp->get_shape() != scale.get_shape())) {
        return nullptr;
    }
    const auto w = weights.cast_vector<float>();
    const auto s = scale.cast_vector<float>();
    const auto z = zp != nullptr ? zp->cast_vector<float>() : std::vector<float>(s.size(), 0.0F);
    const size_t group_size = w_shape[2];
    std::vector<float> result(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        result[i] = (w[i] - z[i / group_size]) * s[i / group_size];
    }
    return std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{w.size()}, result);
}

// Walks up through Convert / Reshape, which do not change the values of the tensor.
ov::Output<ov::Node> strip_convert_reshape(ov::Output<ov::Node> output) {
    while (ov::is_type_any_of<ov::op::v0::Convert, ov::op::v1::Reshape>(output.get_node())) {
        output = output.get_node()->input_value(0);
    }
    return output;
}

bool same_dims(const ov::PartialShape& a, const ov::PartialShape& b) {
    if (a.rank().is_dynamic() || b.rank().is_dynamic() || a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].is_static() != b[i].is_static() || (a[i].is_static() && a[i].get_length() != b[i].get_length())) {
            return false;
        }
    }
    return true;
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

    // Shared expert subgraph:
    //   shared_gate = MatMul(shared_hidden, shared_gate_weight)
    //   shared_swish = Swish(shared_gate)
    //   shared_up   = MatMul(shared_hidden, shared_up_weight)
    //   shared_mul  = Mul(shared_swish, shared_up)
    //   shared_down = MatMul(shared_mul, shared_down_weight)
    //   Optional gating: sigmoid(MatMul(shared_hidden, gate_gate_weight)) * shared_down
    //   Optional reshape before Add
    //   For MOECompressed the shared weights are group-compressed decompression chains: their constants are
    //   extracted and passed to the fused node in the same layout as the routed experts ([1, N, groups, group_size]).
    auto shared_hidden_states_m = any_input();
    auto shared_matmul_transposed_b = [](const ov::Output<ov::Node>& output) {
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(output.get_node_shared_ptr());
        return matmul && !matmul->get_transpose_a() && matmul->get_transpose_b();
    };
    const auto shared_gate_chain = make_compressed_weight_pattern();
    const auto shared_up_chain = make_compressed_weight_pattern();
    const auto shared_down_chain = make_compressed_weight_pattern();
    auto shared_gate_weight_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_gate_chain.output, any_input()});
    auto shared_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_gate_weight_m}, shared_matmul_transposed_b);
    auto shared_swish_m = wrap_type<ov::op::v4::Swish>({shared_gate_m});
    auto shared_up_weight_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_up_chain.output, any_input()});
    auto shared_up_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_up_weight_m}, shared_matmul_transposed_b);
    // Multiply is commutative: handle both input orders
    auto shared_mul_m_1 = wrap_type<ov::op::v1::Multiply>({shared_swish_m, shared_up_m});
    auto shared_mul_m_2 = wrap_type<ov::op::v1::Multiply>({shared_up_m, shared_swish_m});
    auto shared_mul_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_mul_m_1, shared_mul_m_2});
    auto shared_down_weight_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_down_chain.output, any_input()});
    auto shared_down_m = wrap_type<ov::op::v0::MatMul>({shared_mul_m, shared_down_weight_m}, shared_matmul_transposed_b);

    // Optional sigmoid gating: sigmoid(MatMul(hidden, gate_gate)) * down
    const auto shared_gate_gate_chain = make_compressed_weight_pattern();
    auto shared_gate_gate_wei_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_gate_gate_chain.output, any_input()});
    auto shared_gate_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_gate_gate_wei_m});
    auto shared_gate_sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({shared_gate_gate_m});
    // Multiply is commutative: handle both input orders
    auto shared_expert_gated_m_1 = wrap_type<ov::op::v1::Multiply>({shared_gate_sigmoid_m, shared_down_m});
    auto shared_expert_gated_m_2 = wrap_type<ov::op::v1::Multiply>({shared_down_m, shared_gate_sigmoid_m});
    auto shared_expert_gated_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_expert_gated_m_1, shared_expert_gated_m_2});
    auto shared_expert_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_down_m, shared_expert_gated_m});
    auto shared_expert_reshaped_m = optional<ov::op::v1::Reshape>({shared_expert_m, any_input()});

    // The routed output may be converted back to the model precision and reshaped to the original layout
    // (MoeOpFusion); the callback checks that this Reshape keeps the [tokens, hidden] shape of the MOE output.
    auto moe_converted_m = optional<ov::op::v0::Convert>({moe_m});
    auto moe_reshaped_m = optional<ov::op::v1::Reshape>({moe_converted_m, any_input()});

    // Root: Add(MOE, SharedExpert) or Add(SharedExpert, MOE)
    auto add_1 = wrap_type<ov::op::v1::Add>({moe_reshaped_m, shared_expert_reshaped_m});
    auto add_2 = wrap_type<ov::op::v1::Add>({shared_expert_reshaped_m, moe_reshaped_m});
    auto root = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{add_1, add_2});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto root_node = pattern_map.at(root).get_node_shared_ptr();
        auto moe_node = pattern_map.at(moe_m).get_node_shared_ptr();
        auto moe = ov::as_type_ptr<ov::op::internal::MOE>(moe_node);
        if (!moe || transformation_callback(root_node)) {
            return false;
        }

        // The fused node computes the shared expert from its own hidden states, so the shared expert must read the same
        // tensor (up to Convert / Reshape) with the hidden size as the last dimension, i.e. its rows are the MOE rows.
        // The Convert / Reshape between the MOE and the Add are kept after the fused node; the Add must not broadcast.
        const auto moe_hidden = strip_convert_reshape(moe->input_value(0));
        const auto& shared_hidden_shape = pattern_map.at(shared_hidden_states_m).get_partial_shape();
        const auto& moe_shape = moe->get_output_partial_shape(0);
        if (moe_hidden != strip_convert_reshape(pattern_map.at(shared_hidden_states_m)) || moe_shape.rank().is_dynamic() || moe_shape.size() == 0 ||
            !moe_shape[moe_shape.size() - 1].is_static() || shared_hidden_shape.rank().is_dynamic() || shared_hidden_shape.size() == 0 ||
            shared_hidden_shape[shared_hidden_shape.size() - 1] != moe_shape[moe_shape.size() - 1]) {
            return false;
        }
        // Optional pattern nodes are absent from the map when skipped: find the Add input that is fed by the MOE.
        ov::Output<ov::Node> moe_side;
        ov::Output<ov::Node> shared_side;
        for (size_t i = 0; i < 2; ++i) {
            const auto input = root_node->input_value(i);
            auto source = input;
            while (source.get_node() != moe_node.get() && ov::is_type_any_of<ov::op::v0::Convert, ov::op::v1::Reshape>(source.get_node())) {
                source = source.get_node()->input_value(0);
            }
            (source.get_node() == moe_node.get() ? moe_side : shared_side) = input;
        }
        if (!moe_side.get_node() || !shared_side.get_node() || !same_dims(moe_side.get_partial_shape(), root_node->get_output_partial_shape(0)) ||
            !same_dims(shared_side.get_partial_shape(), root_node->get_output_partial_shape(0))) {
            return false;
        }
        const size_t hidden_size = moe_shape[moe_shape.size() - 1].get_length();

        // any_input() may be spuriously bound on the non-gating branch — use sigmoid as ground truth.
        const bool has_gating = pattern_map.count(shared_gate_sigmoid_m) > 0;

        OutputVector new_inputs;
        for (size_t i = 0; i < moe->get_input_size(); ++i) {
            new_inputs.push_back(moe->input_value(i));
        }

        std::shared_ptr<ov::Node> new_moe;
        auto moe_compressed = ov::as_type_ptr<ov::op::internal::MOECompressed>(moe_node);
        if (moe_compressed) {
            // MOECompressed takes the shared expert as 10 more inputs (weights/scale/zp of gate, up, down + gate_gate weight)
            // with the same compressed layout and group size as the routed experts. The kernels apply the routed gate
            // activation to the shared expert too, which is a Swish here.
            // The kernels always scale the shared expert by sigmoid(dot(x, gate_gate)), so a non-gated shared expert cannot be
            // expressed (a zero weight would give 0.5).
            auto config = moe_compressed->get_config();
            if (!has_gating || moe_compressed->get_input_size() != 12 || config.num_shared_expert != 0 ||
                config.group_size == std::numeric_limits<size_t>::max() || config.activation_type != ov::op::internal::MOE::Activation_type::SWIGLU) {
                return false;
            }
            struct SharedWeight {
                const CompressedWeightPattern& chain;
                size_t routed_idx;  // gate / up / down weight input of the routed experts
                size_t out_features;
                size_t in_features;
            };
            const std::array<SharedWeight, 3> shared_weights = {SharedWeight{shared_gate_chain, 3, config.inter_size, config.hidden_size},
                                                                SharedWeight{shared_up_chain, 6, config.inter_size, config.hidden_size},
                                                                SharedWeight{shared_down_chain, 9, config.hidden_size, config.inter_size}};
            const auto reshaped = [](const std::shared_ptr<ov::op::v0::Constant>& constant, const ov::Shape& shape) {
                auto view = std::make_shared<ov::op::v0::Constant>(*constant, shape);
                ov::copy_weightless_cache_attr(constant, view);
                return view;
            };
            for (const auto& shared : shared_weights) {
                if (!pattern_map.count(shared.chain.weights) || !pattern_map.count(shared.chain.scale) ||
                    static_cast<bool>(pattern_map.count(shared.chain.zp)) != config.has_zp) {
                    return false;
                }
                const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared.chain.weights).get_node_shared_ptr());
                const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared.chain.scale).get_node_shared_ptr());
                const auto& w_shape = weights->get_shape();  // [N, groups, group_size]
                const auto& s_shape = scale->get_shape();    // [N, groups, 1]
                if (w_shape.size() != 3 || s_shape != ov::Shape{w_shape[0], w_shape[1], 1} || w_shape[0] != shared.out_features ||
                    w_shape[1] * w_shape[2] != shared.in_features || w_shape[2] != config.group_size ||
                    weights->get_element_type() != moe->get_input_element_type(shared.routed_idx) ||
                    scale->get_element_type() != moe->get_input_element_type(shared.routed_idx + 1)) {
                    return false;
                }
                std::shared_ptr<ov::Node> zp_input;
                if (config.has_zp) {
                    const auto zp = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared.chain.zp).get_node_shared_ptr());
                    if (zp->get_shape() != s_shape || zp->get_element_type() != moe->get_input_element_type(shared.routed_idx + 2)) {
                        return false;
                    }
                    zp_input = reshaped(zp, ov::Shape{1, w_shape[0], w_shape[1], 1});
                } else {
                    // Symmetric: the same placeholder as the routed experts.
                    zp_input = moe->input_value(shared.routed_idx + 2).get_node_shared_ptr();
                }
                new_inputs.push_back(reshaped(weights, ov::Shape{1, w_shape[0], w_shape[1], w_shape[2]}));
                new_inputs.push_back(reshaped(scale, ov::Shape{1, w_shape[0], w_shape[1], 1}));
                new_inputs.push_back(zp_input);
            }

            // The scalar gate weight is a tiny [hidden] vector: it is dequantized once here and kept in f16.
            const auto gate_weight = pattern_map.at(shared_gate_gate_wei_m);
            if (gate_weight.get_partial_shape().is_dynamic() || ov::shape_size(gate_weight.get_shape()) != hidden_size) {
                return false;
            }
            std::shared_ptr<ov::op::v0::Constant> gate_f16;
            if (pattern_map.count(shared_gate_gate_chain.weights) && pattern_map.count(shared_gate_gate_chain.scale)) {
                const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared_gate_gate_chain.weights).get_node_shared_ptr());
                const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared_gate_gate_chain.scale).get_node_shared_ptr());
                const auto zp = pattern_map.count(shared_gate_gate_chain.zp)
                                    ? ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(shared_gate_gate_chain.zp).get_node_shared_ptr())
                                    : nullptr;
                gate_f16 = dequantize_to_f16(*weights, *scale, zp.get());
            } else if (const auto gate_const = ov::util::constantfold_subgraph(gate_weight)) {
                gate_f16 = ov::as_type_ptr<ov::op::v0::Constant>(ov::op::util::make_try_fold<ov::op::v0::Convert>(gate_const, ov::element::f16));
            }
            if (!gate_f16 || ov::shape_size(gate_f16->get_shape()) != hidden_size) {
                return false;
            }
            new_inputs.push_back(std::make_shared<ov::op::v0::Constant>(*gate_f16, ov::Shape{hidden_size}));

            config.num_shared_expert = 1;
            new_moe = std::make_shared<ov::op::internal::MOECompressed>(new_inputs, config);
        } else {
            // Append shared expert weights to existing MOE inputs.
            new_inputs.push_back(pattern_map.at(shared_gate_weight_m));  // shared gate weight
            new_inputs.push_back(pattern_map.at(shared_up_weight_m));    // shared up weight
            new_inputs.push_back(pattern_map.at(shared_down_weight_m));  // shared down weight
            if (has_gating) {
                new_inputs.push_back(pattern_map.at(shared_gate_gate_wei_m));
            } else {
                // No gate_gate: dummy keeps input count consistent.
                new_inputs.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size, 1}, std::vector<float>(hidden_size, 0.0F)));
            }
            new_moe = std::make_shared<ov::op::internal::MOE>(new_inputs, moe->get_config());
        }
        new_moe->set_friendly_name(moe_node->get_friendly_name());
        ov::copy_runtime_info({moe_node, root_node}, new_moe);

        // Re-apply the Convert / Reshape that followed the MOE (innermost first); the last one takes over the Add.
        std::vector<std::shared_ptr<ov::Node>> post_ops;
        for (auto node = moe_side.get_node_shared_ptr(); node != moe_node; node = node->input_value(0).get_node_shared_ptr()) {
            post_ops.push_back(node);
        }
        std::shared_ptr<ov::Node> replacement = new_moe;
        for (auto it = post_ops.rbegin(); it != post_ops.rend(); ++it) {
            auto inputs = (*it)->input_values();
            inputs[0] = replacement->output(0);
            replacement = (*it)->clone_with_new_inputs(inputs);
            replacement->set_friendly_name((*it)->get_friendly_name());
            ov::copy_runtime_info(*it, replacement);
        }
        if (replacement == new_moe) {
            new_moe->set_friendly_name(root_node->get_friendly_name());
        } else {
            replacement->set_friendly_name(root_node->get_friendly_name());
        }
        ov::replace_node(root_node, replacement);

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOESharedExpert");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_shared_expert.hpp"

#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <set>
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
#include "transformations/pattern_blocks/compressed_weights_block.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

// Constants of a group-compressed weight matched by CompressedWeightsBlock.
struct CompressedChain {
    std::shared_ptr<ov::op::v0::Constant> weights;
    std::shared_ptr<ov::op::v0::Constant> scale;
    std::shared_ptr<ov::op::v0::Constant> zp;  // null for symmetric weights
};

std::optional<CompressedChain> get_compressed_chain(const std::shared_ptr<ov::pass::pattern::op::CompressedWeightsBlock>& block,
                                                    const ov::pass::pattern::PatternValueMap& pm) {
    const auto weights = block->get_anchor("weights", pm);
    const auto scale = block->get_anchor("mul_const", pm);
    if (!weights || !scale || block->get_anchor("transpose", pm)) {
        return std::nullopt;
    }
    const auto zp = block->get_anchor("sub_const", pm);
    return CompressedChain{ov::as_type_ptr<ov::op::v0::Constant>(weights->get_node_shared_ptr()),
                           ov::as_type_ptr<ov::op::v0::Constant>(scale->get_node_shared_ptr()),
                           zp ? ov::as_type_ptr<ov::op::v0::Constant>(zp->get_node_shared_ptr()) : nullptr};
}

// Walks up through Convert / Reshape, which do not change the values of the tensor.
ov::Output<ov::Node> strip_convert_reshape(ov::Output<ov::Node> output) {
    while (ov::is_type_any_of<ov::op::v0::Convert, ov::op::v1::Reshape>(output.get_node())) {
        output = output.get_node()->input_value(0);
    }
    return output;
}

// True if `output` is produced by `node` through Convert / Reshape only.
bool is_fed_by(ov::Output<ov::Node> output, const std::shared_ptr<ov::Node>& node) {
    while (output.get_node() != node.get() && ov::is_type_any_of<ov::op::v0::Convert, ov::op::v1::Reshape>(output.get_node())) {
        output = output.get_node()->input_value(0);
    }
    return output.get_node() == node.get();
}

}  // namespace

FuseMOEBaseSharedExpert::FuseMOEBaseSharedExpert() {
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

    auto moe_m = wrap_type<ov::op::internal::MOE>({hidden_states_m, routing_weights_m, topk_m, gate_weight_m, up_weight_m, down_weight_m}, is_gemm3_swiglu);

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
    auto add_1 = wrap_type<ov::op::v1::Add>({moe_m, shared_expert_reshaped_m});
    auto add_2 = wrap_type<ov::op::v1::Add>({shared_expert_reshaped_m, moe_m});
    auto root = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{add_1, add_2});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto root_node = pattern_map.at(root).get_node_shared_ptr();
        auto moe_node = pattern_map.at(moe_m).get_node_shared_ptr();
        auto moe = ov::as_type_ptr<ov::op::internal::MOE>(moe_node);
        if (!moe || transformation_callback(root_node)) {
            return false;
        }

        // Append shared expert weights to existing MOE inputs.
        OutputVector new_inputs;
        for (size_t i = 0; i < moe->get_input_size(); ++i) {
            new_inputs.push_back(moe->input_value(i));
        }
        new_inputs.push_back(pattern_map.at(shared_gate_weight_m));  // shared gate weight
        new_inputs.push_back(pattern_map.at(shared_up_weight_m));    // shared up weight
        new_inputs.push_back(pattern_map.at(shared_down_weight_m));  // shared down weight

        // any_input() may be spuriously bound on the non-gating branch — use sigmoid as ground truth.
        bool has_gating = pattern_map.count(shared_gate_sigmoid_m) > 0;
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

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOEBaseSharedExpert");
    this->register_matcher(m, callback);
}

FuseMOECompressedSharedExpert::FuseMOECompressedSharedExpert() {
    using namespace ov::pass::pattern;
    using ov::pass::pattern::op::CompressedWeightsBlock;

    // MOECompressed (12 inputs: hidden, routing, topk, gate/scale/zp, up/scale/zp, down/scale/zp), possibly followed by
    // the Convert / Reshape added by MoeOpFusion. They stay in the graph, so nothing else may consume them.
    // The kernels apply the routed SwiGLU to the shared expert and need group-compressed weights.
    auto is_fusable_moe = [](const ov::Output<ov::Node>& output) {
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(output.get_node_shared_ptr());
        if (!moe || output.get_target_inputs().size() != 1) {
            return false;
        }
        const auto& config = moe->get_config();
        return config.expert_type == ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU &&
               config.activation_type == ov::op::internal::MOE::Activation_type::SWIGLU && config.num_shared_expert == 0 &&
               config.group_size != std::numeric_limits<size_t>::max();
    };
    auto moe_m = wrap_type<ov::op::internal::MOECompressed>({any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input(),
                                                             any_input()},
                                                            is_fusable_moe);
    auto moe_converted_m = optional<ov::op::v0::Convert>({moe_m}, consumers_count(1));
    auto moe_reshaped_m = optional<ov::op::v1::Reshape>({moe_converted_m, any_input()}, consumers_count(1));

    // Shared expert: sigmoid(MatMul(x, gate_gate)) * MatMul(Swish(MatMul(x, gate)) * MatMul(x, up), down), where the weights
    // are group-compressed decompression chains. The gate is required: the kernels always apply it.
    const auto types = std::vector<ov::element::Type>{ov::element::u4, ov::element::i4, ov::element::u8, ov::element::i8};
    const auto make_weights_block = [&] {
        return std::make_shared<CompressedWeightsBlock>(types, std::set<size_t>{2});
    };
    auto shared_gate_block = make_weights_block();
    auto shared_up_block = make_weights_block();
    auto shared_down_block = make_weights_block();
    // The tiny gate_gate weight may be left uncompressed.
    auto gate_gate_block = make_weights_block();
    auto gate_gate_wei_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{gate_gate_block, any_input()});

    auto shared_matmul_transposed_b = [](const ov::Output<ov::Node>& output) {
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(output.get_node_shared_ptr());
        return matmul && !matmul->get_transpose_a() && matmul->get_transpose_b();
    };
    auto shared_hidden_states_m = any_input();
    auto shared_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_gate_block}, shared_matmul_transposed_b);
    auto shared_swish_m = wrap_type<ov::op::v4::Swish>({shared_gate_m});
    auto shared_up_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, shared_up_block}, shared_matmul_transposed_b);
    // Multiply is commutative: handle both input orders
    auto shared_mul_m_1 = wrap_type<ov::op::v1::Multiply>({shared_swish_m, shared_up_m});
    auto shared_mul_m_2 = wrap_type<ov::op::v1::Multiply>({shared_up_m, shared_swish_m});
    auto shared_mul_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_mul_m_1, shared_mul_m_2});
    auto shared_down_m = wrap_type<ov::op::v0::MatMul>({shared_mul_m, shared_down_block}, shared_matmul_transposed_b);

    auto gate_gate_m = wrap_type<ov::op::v0::MatMul>({shared_hidden_states_m, gate_gate_wei_m});
    auto gate_sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({gate_gate_m});
    auto shared_gated_m_1 = wrap_type<ov::op::v1::Multiply>({gate_sigmoid_m, shared_down_m});
    auto shared_gated_m_2 = wrap_type<ov::op::v1::Multiply>({shared_down_m, gate_sigmoid_m});
    auto shared_gated_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{shared_gated_m_1, shared_gated_m_2});
    auto shared_reshaped_m = optional<ov::op::v1::Reshape>({shared_gated_m, any_input()});

    // Root: Add(MOE, SharedExpert) or Add(SharedExpert, MOE)
    auto add_1 = wrap_type<ov::op::v1::Add>({moe_reshaped_m, shared_reshaped_m});
    auto add_2 = wrap_type<ov::op::v1::Add>({shared_reshaped_m, moe_reshaped_m});
    auto root = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{add_1, add_2});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pm = m.get_pattern_value_map();

        const auto root_node = pm.at(root).get_node_shared_ptr();
        const auto moe_node = pm.at(moe_m).get_node_shared_ptr();
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(moe_node);
        if (!moe || transformation_callback(root_node)) {
            return false;
        }

        // The fused node computes the shared expert from its own hidden states, so the shared expert must read the same
        // tensor (up to Convert / Reshape) with the hidden size as the last dimension, i.e. its rows are the MOE rows.
        const auto moe_hidden = strip_convert_reshape(moe->input_value(0));
        const auto& shared_hidden_shape = pm.at(shared_hidden_states_m).get_partial_shape();
        const auto& moe_shape = moe->get_output_partial_shape(0);
        if (moe_hidden != strip_convert_reshape(pm.at(shared_hidden_states_m)) || moe_shape.rank().is_dynamic() || moe_shape.size() == 0 ||
            !moe_shape[moe_shape.size() - 1].is_static() || shared_hidden_shape.rank().is_dynamic() || shared_hidden_shape.size() == 0 ||
            shared_hidden_shape[shared_hidden_shape.size() - 1] != moe_shape[moe_shape.size() - 1]) {
            return false;
        }
        // The Add must not broadcast.
        // pm may keep entries of an Or branch that failed to match, so find the MOE side from the graph.
        const size_t moe_idx = is_fed_by(root_node->input_value(0), moe_node) ? 0 : 1;
        const auto& add_shape = root_node->get_output_partial_shape(0);
        if (!root_node->get_input_partial_shape(moe_idx).same_scheme(add_shape) || !root_node->get_input_partial_shape(1 - moe_idx).same_scheme(add_shape)) {
            return false;
        }
        const size_t hidden_size = moe_shape[moe_shape.size() - 1].get_length();

        // The shared expert takes 10 more inputs with the same compressed layout and group size as the routed experts.
        auto config = moe->get_config();
        OutputVector new_inputs;
        for (size_t i = 0; i < moe->get_input_size(); ++i) {
            new_inputs.push_back(moe->input_value(i));
        }
        struct SharedWeight {
            const std::shared_ptr<CompressedWeightsBlock>& block;
            size_t routed_idx;  // gate / up / down weight input of the routed experts
            size_t out_features;
            size_t in_features;
        };
        const std::array<SharedWeight, 3> shared_weights = {SharedWeight{shared_gate_block, 3, config.inter_size, config.hidden_size},
                                                            SharedWeight{shared_up_block, 6, config.inter_size, config.hidden_size},
                                                            SharedWeight{shared_down_block, 9, config.hidden_size, config.inter_size}};
        const auto reshaped = [](const std::shared_ptr<ov::op::v0::Constant>& constant, const ov::Shape& shape) {
            auto view = std::make_shared<ov::op::v0::Constant>(*constant, shape);
            ov::copy_weightless_cache_attr(constant, view);
            return view;
        };
        for (const auto& shared : shared_weights) {
            const auto chain = get_compressed_chain(shared.block, pm);
            if (!chain || static_cast<bool>(chain->zp) != config.has_zp) {
                return false;
            }
            const auto& w_shape = chain->weights->get_shape();  // [N, groups, group_size]
            const auto& s_shape = chain->scale->get_shape();    // [N, groups, 1]
            if (w_shape.size() != 3 || s_shape != ov::Shape{w_shape[0], w_shape[1], 1} || w_shape[0] != shared.out_features ||
                w_shape[1] * w_shape[2] != shared.in_features || w_shape[2] != config.group_size ||
                chain->weights->get_element_type() != moe->get_input_element_type(shared.routed_idx) ||
                chain->scale->get_element_type() != moe->get_input_element_type(shared.routed_idx + 1)) {
                return false;
            }
            std::shared_ptr<ov::Node> zp_input;
            if (chain->zp) {
                if (chain->zp->get_shape() != s_shape || chain->zp->get_element_type() != moe->get_input_element_type(shared.routed_idx + 2)) {
                    return false;
                }
                zp_input = reshaped(chain->zp, ov::Shape{1, w_shape[0], w_shape[1], 1});
            } else {
                // Symmetric: the same placeholder as the routed experts.
                zp_input = moe->input_value(shared.routed_idx + 2).get_node_shared_ptr();
            }
            new_inputs.push_back(reshaped(chain->weights, ov::Shape{1, w_shape[0], w_shape[1], w_shape[2]}));
            new_inputs.push_back(reshaped(chain->scale, ov::Shape{1, w_shape[0], w_shape[1], 1}));
            new_inputs.push_back(zp_input);
        }

        // The scalar gate weight is a tiny [hidden] vector: the kernels take it dense in f16. The decompression Converts
        // are not foldable, so a compressed gate is dequantized with new ops.
        const auto to_f32 = [](const std::shared_ptr<ov::op::v0::Constant>& constant) {
            return std::make_shared<ov::op::v0::Convert>(constant, ov::element::f32)->output(0);
        };
        ov::Output<ov::Node> gate_weight = pm.at(gate_gate_wei_m);
        if (const auto gate_chain = get_compressed_chain(gate_gate_block, pm)) {
            gate_weight = to_f32(gate_chain->weights);
            if (gate_chain->zp) {
                gate_weight = std::make_shared<ov::op::v1::Subtract>(gate_weight, to_f32(gate_chain->zp))->output(0);
            }
            gate_weight = std::make_shared<ov::op::v1::Multiply>(gate_weight, to_f32(gate_chain->scale))->output(0);
        }
        const auto gate_f16 = ov::util::get_constant_from_source(std::make_shared<ov::op::v0::Convert>(gate_weight, ov::element::f16));
        if (!gate_f16 || ov::shape_size(gate_f16->get_shape()) != hidden_size) {
            return false;
        }
        new_inputs.push_back(std::make_shared<ov::op::v0::Constant>(*gate_f16, ov::Shape{hidden_size}));

        config.num_shared_expert = 1;
        auto new_moe = std::make_shared<ov::op::internal::MOECompressed>(new_inputs, config);
        new_moe->set_friendly_name(moe_node->get_friendly_name());
        ov::copy_runtime_info({moe_node, root_node}, new_moe);
        ov::replace_node(moe_node, new_moe);
        ov::replace_output_update_name(root_node->output(0), root_node->input_value(moe_idx));

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOECompressedSharedExpert");
    this->register_matcher(m, callback);
}

FuseMOESharedExpert::FuseMOESharedExpert() {
    add_matcher<FuseMOEBaseSharedExpert>();
    add_matcher<FuseMOECompressedSharedExpert>();
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_shared_expert.hpp"

#include <array>
#include <limits>
#include <memory>
#include <set>
#include <unordered_set>
#include <vector>

#include "graph/impls/ocl_v2/moe/moe_3gemm_expert_check.hpp"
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
#include "openvino/op/swish.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/op_conversions/convert_fc_to_compressed.hpp"
#include "transformations/pattern_blocks/compressed_weights_block.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

// Gate / up / down weight inputs of the routed experts of MOECompressed
constexpr std::array<size_t, 3> kRoutedWeightInputs{3, 6, 9};

// OneDNN takes no u3 zero points: those of u3 weights become u8, as MoeOpFusion makes them for the routed experts
std::shared_ptr<ov::Node> prepare_zero_point(const std::shared_ptr<ov::Node>& zp, ov::element::Type weight_type) {
    if (weight_type != ov::element::u3 || zp->get_output_element_type(0) != ov::element::u3) {
        return zp;
    }
    auto result = ov::op::util::make_try_fold<ov::op::v0::Convert>(zp, ov::element::u8);
    ov::copy_runtime_info(zp, result);
    return result;
}

}  // namespace

FuseMOEUncompressedSharedExpert::FuseMOEUncompressedSharedExpert() {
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

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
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

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOEUncompressedSharedExpert");
    this->register_matcher(m, callback);
}

FuseMOECompressedSharedExpert::FuseMOECompressedSharedExpert() {
    using namespace ov::pass::pattern;
    using ov::pass::pattern::op::CompressedWeightsBlock;

    // The routed experts must be ones the primitive takes.
    const auto routed_compression_matches = [](const ov::Output<ov::Node>& output) {
        const auto* moe = output.get_node();
        const auto* compressed = ov::as_type<const ov::op::internal::MOECompressed>(moe);
        if (!compressed) {
            return false;
        }
        const auto& config = compressed->get_config();
        // Per-projection group size derived from each scale shape ([E, N, groups, 1] or [E, N, groups]).
        // A single group (groups <= 1) is per-channel compression (group_size == k).
        const auto routed_group_size = [&](size_t scale_idx, size_t k) -> size_t {
            const auto& s = moe->get_input_partial_shape(scale_idx);
            if (s.is_static()) {
                const size_t groups = s.size() >= 3 ? static_cast<size_t>(s[2].get_length()) : 1;
                return groups != 0 && k % groups == 0 ? k / groups : 1;
            }
            return config.group_size == std::numeric_limits<size_t>::max() ? k : config.group_size;
        };
        std::array<ocl::MoeGemmCompression, 3> routed;
        for (size_t i = 0; i < routed.size(); ++i) {
            const auto first = kRoutedWeightInputs[i];
            const size_t k = i == 2 ? config.inter_size : config.hidden_size;
            const auto zp_type = moe->get_input_element_type(first + 2);
            const auto& zp_shape = moe->get_input_partial_shape(first + 2);
            const bool zp_scalar = zp_type != ov::element::dynamic && zp_shape.is_static() && ov::shape_size(zp_shape.to_shape()) == 1;
            routed[i] = {moe->get_input_element_type(first),
                         moe->get_input_element_type(first + 1),
                         zp_type,
                         routed_group_size(first + 1, k),
                         k,
                         zp_scalar};
        }
        // ConvertPrecision, which runs later, gives the scales the type the primitive takes
        return ocl::is_supported_expert_compression(routed, routed[0].scale);
    };
    // The fused node feeds its input 0 to the shared expert, so both read the same tensor (H: the hidden size).
    auto moe_input_m = any_input(shape_matches("..., H"));
    auto moe_m =
        wrap_type<ov::op::internal::MOECompressed>({moe_input_m,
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
                                                   consumers_count(1) && routed_compression_matches,
                                                   {{"expert_type", "gemm3_swiglu"}, {"activation_type", "swiglu"}, {"num_shared_expert", int64_t{0}}});
    // MoeOpFusion may restore the precision and the layout of the routed output; both stay in the graph.
    auto moe_converted_m = optional<ov::op::v0::Convert>({moe_m}, consumers_count(1));
    auto moe_reshaped_m = optional<ov::op::v1::Reshape>({moe_converted_m, any_input()}, consumers_count(1));

    const auto make_weights_block = [] {
        return std::make_shared<CompressedWeightsBlock>(ocl::get_moe_compressed_weight_types(), std::set<size_t>{2});
    };
    auto shared_gate_block = make_weights_block();
    auto shared_up_block = make_weights_block();
    auto shared_down_block = make_weights_block();

    auto shared_input_m = optional<ov::op::v1::Reshape>({moe_input_m, any_input()}, shape_matches("..., H"));
    auto shared_gate_m = wrap_type<ov::op::v0::MatMul>({shared_input_m, shared_gate_block}, {{"transpose_a", false}, {"transpose_b", true}});
    auto shared_swish_m = wrap_type<ov::op::v4::Swish>({shared_gate_m});
    auto shared_up_m = wrap_type<ov::op::v0::MatMul>({shared_input_m, shared_up_block}, {{"transpose_a", false}, {"transpose_b", true}});
    auto shared_mul_m = wrap_type<ov::op::v1::Multiply>({shared_swish_m, shared_up_m});
    auto shared_down_m = wrap_type<ov::op::v0::MatMul>({shared_mul_m, shared_down_block}, {{"transpose_a", false}, {"transpose_b", true}});
    // The kernels always scale the shared expert by this gate, so it is required.
    // One gate value per token: [..., H] x [H, 1], or [1, H] with transpose_b (the weight shape implies transpose_b).
    auto gate_gate_wei_m = any_input(shape_matches("H, 1") || shape_matches("1, H"));
    auto gate_gate_m = wrap_type<ov::op::v0::MatMul>({shared_input_m, gate_gate_wei_m}, {{"transpose_a", false}});
    auto gate_sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({gate_gate_m});
    auto shared_gated_m = wrap_type<ov::op::v1::Multiply>({gate_sigmoid_m, shared_down_m});
    auto shared_reshaped_m = optional<ov::op::v1::Reshape>({shared_gated_m, any_input()});
    auto root = wrap_type<ov::op::v1::Add>({moe_reshaped_m, shared_reshaped_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto root_node = m.get_match_root();
        const auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(pm.at(moe_m).get_node_shared_ptr());
        OPENVINO_ASSERT(moe, "FuseMOECompressedSharedExpert: matched node is expected to be MOECompressed");
        if (transformation_callback(root_node)) {
            return false;
        }

        // Skipped optional nodes are absent from pm.
        auto moe_side = pm.at(moe_m);
        for (const auto& post_op : {moe_converted_m, moe_reshaped_m}) {
            if (pm.count(post_op)) {
                moe_side = pm.at(post_op);
            }
        }
        const auto shared_side = pm.count(shared_reshaped_m) ? pm.at(shared_reshaped_m) : pm.at(shared_gated_m);
        // The Add must not broadcast.
        const auto& add_shape = root_node->get_output_partial_shape(0);
        if (!moe_side.get_partial_shape().same_scheme(add_shape) || !shared_side.get_partial_shape().same_scheme(add_shape)) {
            return false;
        }

        // The shared expert takes 10 more inputs: weights [1, N, groups, group_size], scale / zp [1, N, groups, 1], then the
        // gate. Its weight types, zero point forms and group size are its own: if they differ from the routed ones, the
        // primitive computes it on GEMV dispatches of its own, or on OneDNN where no GEMV kernel takes it.
        auto config = moe->get_config();
        OutputVector new_inputs = moe->input_values();
        const auto view = [](const std::shared_ptr<ov::Node>& node, ov::Shape shape) {
            const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
            OPENVINO_ASSERT(constant, "FuseMOECompressedSharedExpert: ", node->get_friendly_name(), " is expected to be a Constant");
            shape.insert(shape.begin(), 1);
            auto result = std::make_shared<ov::op::v0::Constant>(*constant, shape);
            ov::copy_weightless_cache_attr(constant, result);
            ov::copy_runtime_info(constant, result);
            return result;
        };
        struct SharedWeight {
            const std::shared_ptr<CompressedWeightsBlock>& block;
            size_t out_features;
            size_t in_features;
        };
        const std::array<SharedWeight, 3> shared_weights = {SharedWeight{shared_gate_block, config.inter_size, config.hidden_size},
                                                            SharedWeight{shared_up_block, config.inter_size, config.hidden_size},
                                                            SharedWeight{shared_down_block, config.hidden_size, config.inter_size}};
        std::array<ocl::MoeGemmCompression, 3> shared_compression;
        for (size_t i = 0; i < shared_weights.size(); ++i) {
            const auto& shared = shared_weights[i];
            // A Transpose would change the [N, groups, group_size] layout.
            if (shared.block->get_anchor("transpose", pm)) {
                return false;
            }
            ov::NodeVector result_nodes;
            const auto [weights, scale, zp] =
                ov::pass::ConvertFullyConnectedToFullyConnectedCompressed::process_compressed_weights(shared.block, pm, {}, false, true, true, result_nodes);
            // Weights compressed per output channel, [N, K] with an [N, 1] scale, are a single group of K.
            auto w_shape = weights->get_output_shape(0);
            auto s_shape = scale->get_output_shape(0);
            if (w_shape.size() == 2 && s_shape.size() == 2) {
                w_shape.insert(w_shape.begin() + 1, 1);
                s_shape.insert(s_shape.begin() + 1, 1);
            }
            const bool layout_ok = w_shape.size() == 3 && w_shape[0] == shared.out_features && w_shape[1] * w_shape[2] == shared.in_features &&
                                   s_shape == ov::Shape{w_shape[0], w_shape[1], 1};
            // A symmetric GEMM has a dynamic-typed placeholder instead of the zero point.
            const bool has_zp = zp->get_output_element_type(0) != ov::element::dynamic;
            const auto weight_type = weights->get_output_element_type(0);
            // One zero point for all the weights, or one per scale
            const bool zp_scalar = has_zp && ov::shape_size(zp->get_output_shape(0)) == 1;
            if (!layout_ok || (has_zp && !zp_scalar && zp->get_output_shape(0) != scale->get_output_shape(0))) {
                return false;
            }
            const auto zero_point = prepare_zero_point(zp, weight_type);
            shared_compression[i] =
                {weight_type, scale->get_output_element_type(0), zero_point->get_output_element_type(0), w_shape[2], shared.in_features, zp_scalar};
            config.has_zp = config.has_zp || has_zp;
            new_inputs.push_back(view(weights, w_shape));
            new_inputs.push_back(view(scale, s_shape));
            if (has_zp) {
                new_inputs.push_back(view(zero_point, zp_scalar ? ov::Shape{1, 1, 1} : s_shape));
            } else {
                ov::copy_runtime_info(weights, zp);
                new_inputs.push_back(zp);
            }
        }
        // The primitive takes the shared expert if it takes its compression, with scales of the routed experts' type (both get
        // the type the primitive takes from ConvertPrecision).
        const auto routed_scale_type = moe->get_input_element_type(kRoutedWeightInputs.front() + 1);
        if (!ocl::is_supported_expert_compression(shared_compression, routed_scale_type)) {
            return false;
        }
        // A u3 shared expert is fused next to u3 routed experts only: next to the other routed weight types it is not validated.
        const bool shared_u3 = shared_compression.front().weight == ov::element::u3;
        const bool routed_u3 = moe->get_input_element_type(kRoutedWeightInputs.front()) == ov::element::u3;
        if (shared_u3 && !routed_u3) {
            return false;
        }

        // The kernels take the gate as a dense f16 [hidden] vector. Its decompression nodes are excluded from constant
        // folding, so folding is enabled on this subgraph only while it is folded here.
        const auto gate_weight = pm.at(gate_gate_wei_m);
        std::vector<std::shared_ptr<ov::Node>> unmarked;
        std::unordered_set<ov::Node*> visited;
        ov::op::util::visit_path(
            gate_weight.get_node(),
            visited,
            [&](ov::Node* node) {
                if (ov::pass::constant_folding_is_disabled(node)) {
                    unmarked.push_back(node->shared_from_this());
                    ov::pass::enable_constant_folding(unmarked.back());
                }
            },
            [](ov::Node* node) {
                return node->get_output_partial_shape(0).is_dynamic();
            });
        const auto gate = ov::util::constantfold_subgraph(std::make_shared<ov::op::v0::Convert>(gate_weight, ov::element::f16));
        for (const auto& node : unmarked) {
            ov::pass::disable_constant_folding(node);
        }
        if (!gate) {
            return false;
        }
        auto gate_f16 = std::make_shared<ov::op::v0::Constant>(*gate, ov::Shape{config.hidden_size});
        ov::copy_runtime_info(gate_weight.get_node_shared_ptr(), gate_f16);
        new_inputs.push_back(gate_f16);

        config.num_shared_expert = 1;
        auto new_moe = std::make_shared<ov::op::internal::MOECompressed>(new_inputs, config);
        if (!ov::replace_output_update_name(root_node->output(0), moe_side)) {
            return false;
        }
        new_moe->set_friendly_name(moe->get_friendly_name());
        ov::copy_runtime_info({moe, root_node}, new_moe);
        ov::replace_node(moe, new_moe);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(root, "FuseMOECompressedSharedExpert");
    this->register_matcher(m, callback);
}

FuseMOESharedExpert::FuseMOESharedExpert() {
    add_matcher<FuseMOEUncompressedSharedExpert>();
    add_matcher<FuseMOECompressedSharedExpert>();
}

}  // namespace ov::intel_gpu

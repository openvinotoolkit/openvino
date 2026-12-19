// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "stateful_sdpa_fusion.hpp"

#include <utils/general_utils.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/sdpa_util.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/common_optimizations/simplify_shape_of_sub_graph.hpp"
#include "transformations/cpu_opset/common/op/sdpa.hpp"
#include "transformations/defs.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"
#include "transformations/transpose_sinking/ts_shape_of.hpp"
#include "transformations/utils/utils.hpp"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include "transformations/cpu_opset/x64/pass/sdpa_fuse_transpose_reshape.hpp"
#endif

using namespace ov::pass;

namespace ov::intel_cpu {

namespace {
// ScaledDotProductAttentionWithKVCache and the CPU ScaledAttn node implement a narrower contract than v13 SDPA.
// The fusion drops the key/value head repeat and feeds the raw caches, so it declines the graphs that the node
// cannot execute; the unfused SDPA is then decomposed as the spec defines. Each declined case either fails to
// compile or gives wrong results when fused, so declining slows down no graph that works today.
bool is_supported_by_fused_node(const ov::op::v13::ScaledDotProductAttention& sdpa,
                                const ov::Output<ov::Node>& q,
                                const ov::Output<ov::Node>& cur_k,
                                const ov::Output<ov::Node>& cur_v,
                                const ov::Output<ov::Node>& past_k,
                                const ov::Output<ov::Node>& past_v,
                                const std::vector<size_t>& permute_axes) {
    // The node takes a rank-4 query ([B, H, L, D] or a permutation of it) and rank-4 caches.
    const auto& q_rank = q.get_partial_shape().rank();
    if (q_rank.is_dynamic() || q_rank.get_length() != 4) {
        return false;
    }
    for (const auto& kv : {cur_k, cur_v, past_k, past_v}) {
        const auto& rank = kv.get_partial_shape().rank();
        if (rank.is_static() && rank.get_length() != 4) {
            return false;
        }
    }
    // The node broadcasts a mask of rank 2 to 4 against the attention weights. A lower rank, such as the scalar
    // zero mask a frontend adds when only the scale is given, is rejected at run time unless the SDPA is causal.
    if (sdpa.get_input_size() > 3) {
        const auto& mask_rank = sdpa.get_input_partial_shape(3).rank();
        if (mask_rank.is_static() &&
            (mask_rank.get_length() > 4 || (mask_rank.get_length() < 2 && !sdpa.get_causal()))) {
            return false;
        }
    }
    // Key and value caches must have the same number of heads, and it must divide the query's. The inputs are in
    // their original layout: with Transposes, the head axis is the one moved to position 1.
    const size_t head_axis = permute_axes.empty() ? 1 : permute_axes[1];
    auto num_heads = [head_axis](const ov::Output<ov::Node>& cur, const ov::Output<ov::Node>& past) {
        auto heads =
            cur.get_partial_shape().rank().is_static() ? cur.get_partial_shape()[head_axis] : ov::Dimension::dynamic();
        if (past.get_partial_shape().rank().is_static()) {
            // A mismatch between the cache and the current key or value is already rejected by the Concat.
            std::ignore = ov::Dimension::merge(heads, heads, past.get_partial_shape()[head_axis]);
        }
        return heads;
    };
    const auto k_heads = num_heads(cur_k, past_k);
    const auto v_heads = num_heads(cur_v, past_v);
    if (k_heads.is_static() && v_heads.is_static() && k_heads != v_heads) {
        return false;
    }
    const auto& q_heads = q.get_partial_shape()[head_axis];
    for (const auto& heads : {k_heads, v_heads}) {
        if (q_heads.is_static() && heads.is_static() &&
            (heads.get_length() == 0 || q_heads.get_length() % heads.get_length() != 0)) {
            return false;
        }
    }
    // The kernels read a zero scale as "use 1 / sqrt(head size)", while v13 multiplies by it. A scale that is not
    // a constant is read at run time and kept. ConvertLike is not folded by get_constant_from_source, so look
    // through it.
    if (sdpa.get_input_size() > 4) {
        auto scale_source = sdpa.input_value(4);
        if (const auto convert_like = ov::as_type_ptr<ov::op::v1::ConvertLike>(scale_source.get_node_shared_ptr())) {
            scale_source = convert_like->input_value(0);
        }
        if (const auto scale = ov::util::get_constant_from_source(scale_source)) {
            const auto values = scale->cast_vector<float>();
            if (std::any_of(values.begin(), values.end(), [](float value) {
                    return value == 0.0F;
                })) {
                return false;
            }
        }
    }
    // is_causal is not checked: the fused kernels align the causal mask bottom-right while v13 aligns it top-left.
    // Both agree when the cache is empty, which is unknown at compile time, and models traced with is_causal and
    // made stateful expect bottom-right, so declining would slow them down and change their output.
    return true;
}
}  // namespace

StatefulSDPAFusion::StatefulSDPAFusion() {
    MATCHER_SCOPE(StatefulSDPAFusion);
    using namespace ov::pass::pattern;

    auto beam_idx = any_input(type_matches(element::i32) && shape_matches("[?]"));
    auto cur_q = any_input();
    auto cur_k = any_input();
    auto cur_v = any_input();
    auto atten_sink = any_input();

    auto past_k = wrap_type<ov::op::v6::ReadValue>();
    auto past_v = wrap_type<ov::op::v6::ReadValue>();

    auto convert_past_k = wrap_type<ov::op::v0::Convert>({past_k});
    auto convert_past_v = wrap_type<ov::op::v0::Convert>({past_v});

    auto gather_input_k =
        wrap_type<ov::op::v8::Gather>({past_k | convert_past_k, beam_idx, "axis_beam"}, {{"batch_dims", 0}});
    auto gather_input_v =
        wrap_type<ov::op::v8::Gather>({past_v | convert_past_v, beam_idx, "axis_beam"}, {{"batch_dims", 0}});

    auto concat_k = wrap_type<ov::op::v0::Concat>({gather_input_k, cur_k});
    auto concat_v = wrap_type<ov::op::v0::Concat>({gather_input_v, cur_v});

    std::shared_ptr<Node> mq_reshape_k, reshape_k, unsqueeze_k, computed_bcst_k, multiply_k, computed_bcst3_k;
    std::tie(mq_reshape_k, reshape_k, unsqueeze_k, computed_bcst_k, multiply_k, computed_bcst3_k) =
        ov::op::util::match_multi_query_bcst(concat_k);
    std::shared_ptr<Node> mq_reshape_v, reshape_v, unsqueeze_v, computed_bcst_v, multiply_v, computed_bcst3_v;
    std::tie(mq_reshape_v, reshape_v, unsqueeze_v, computed_bcst_v, multiply_v, computed_bcst3_v) =
        ov::op::util::match_multi_query_bcst(concat_v);
    auto present_k = concat_k | mq_reshape_k;
    auto present_v = concat_v | mq_reshape_v;

    // The node this fusion builds reads its key and value cache at the query's precision, so an integer one would be
    // reinterpreted rather than converted. Such an SDPA is not matched: it gets its key and value converted on the way
    // in.
    auto float_kv = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(output.get_node_shared_ptr());
            return sdpa && !ov::op::util::sdpa_has_integer_kv(*sdpa);
        },
        "sdpa_float_kv");

    // canonical q/k/v shape definition: [B,H,...L,S]
    auto sdp0 = wrap_type<ov::op::v13::ScaledDotProductAttention>({cur_q, present_k, present_v}, float_kv);
    auto sdp1 = wrap_type<ov::op::v13::ScaledDotProductAttention>({cur_q, present_k, present_v, any_input()}, float_kv);
    auto sdp2 =
        wrap_type<ov::op::v13::ScaledDotProductAttention>({cur_q, present_k, present_v, any_input(), any_input()},
                                                          float_kv);
    // gpt-oss
    auto sdp3 = wrap_type<ov::op::v13::ScaledDotProductAttention>(
        {cur_q, present_k, present_v, any_input(), any_input(), atten_sink},
        float_kv);

    // non-canonical q/k/v shape definitions, for example: [L, B, H, S]/[B, L, H, S]
    auto order_k = wrap_type<ov::op::v0::Constant>();
    auto order_v = wrap_type<ov::op::v0::Constant>();
    auto order_q = wrap_type<ov::op::v0::Constant>();
    auto transpose_q = wrap_type<ov::op::v1::Transpose>({cur_q, order_q});
    auto transpose_k = wrap_type<ov::op::v1::Transpose>({present_k, order_k});
    auto transpose_v = wrap_type<ov::op::v1::Transpose>({present_v, order_v});

    auto sdp_trans0 =
        wrap_type<ov::op::v13::ScaledDotProductAttention>({transpose_q, transpose_k, transpose_v}, float_kv);
    auto sdp_trans1 =
        wrap_type<ov::op::v13::ScaledDotProductAttention>({transpose_q, transpose_k, transpose_v, any_input()},
                                                          float_kv);
    auto sdp_trans2 = wrap_type<ov::op::v13::ScaledDotProductAttention>(
        {transpose_q, transpose_k, transpose_v, any_input(), any_input()},
        float_kv);
    // gpt-oss
    auto sdp_trans3 = wrap_type<ov::op::v13::ScaledDotProductAttention>(
        {transpose_q, transpose_k, transpose_v, any_input(), any_input(), atten_sink},
        float_kv);

    auto sdp = sdp0 | sdp1 | sdp2 | sdp3 | sdp_trans0 | sdp_trans1 | sdp_trans2 | sdp_trans3;

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto root = m.get_match_root();

        // Check concat axes equality first
        const auto concat_k_node = ov::as_type_ptr<ov::op::v0::Concat>(pattern_map.at(concat_k).get_node_shared_ptr());
        const auto concat_v_node = ov::as_type_ptr<ov::op::v0::Concat>(pattern_map.at(concat_v).get_node_shared_ptr());
        if (concat_k_node->get_axis() != concat_v_node->get_axis()) {
            return false;
        }

        auto find_assign =
            [&](const ov::Output<ov::Node>& out, ov::op::v6::Assign*& assign, ov::op::v0::Convert*& cvt) {
                auto present_to = out.get_target_inputs();
                for (const auto& to : present_to) {
                    auto* to_node = to.get_node();
                    if (auto* convert = ov::as_type<ov::op::v0::Convert>(to_node)) {
                        auto cvt_targets = convert->get_output_target_inputs(0);
                        if (cvt_targets.size() == 1) {
                            to_node = cvt_targets.begin()->get_node();
                            cvt = convert;
                        }
                    }
                    assign = ov::as_type<ov::op::v6::Assign>(to_node);
                    if (assign) {
                        return true;
                    }
                }
                return false;
            };
        auto check_valid_children_type = [](const ov::Output<ov::Node>& out) {
            auto children = out.get_target_inputs();
            return std::all_of(children.begin(), children.end(), [](const ov::Input<ov::Node>& child) {
                auto* node = child.get_node();
                return any_of(node->get_type_info(),
                              ov::op::v13::ScaledDotProductAttention::get_type_info_static(),
                              ov::op::v0::ShapeOf::get_type_info_static(),
                              ov::op::v3::ShapeOf::get_type_info_static(),
                              ov::op::v0::Convert::get_type_info_static(),
                              ov::op::v8::Gather::get_type_info_static());
            });
        };

        const auto sdp_node = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(root);
        const auto past_k_node = ov::as_type_ptr<ov::op::v6::ReadValue>(pattern_map.at(past_k).get_node_shared_ptr());
        const auto past_v_node = ov::as_type_ptr<ov::op::v6::ReadValue>(pattern_map.at(past_v).get_node_shared_ptr());
        if (m_processed_k_variable_ids.find(past_k_node->get_variable_id()) != m_processed_k_variable_ids.end() ||
            m_processed_v_variable_ids.find(past_v_node->get_variable_id()) != m_processed_v_variable_ids.end()) {
            return false;
        }
        if (!check_valid_children_type(past_k_node) || !check_valid_children_type(past_v_node)) {
            return false;
        }
        for (auto&& item : {concat_k_node, concat_v_node}) {
            auto&& children = item->get_output_target_inputs(0);
            switch (children.size()) {
            case 2:
                // pass, as the existence of Assign will be checked later
                break;
            case 3:
                // the first one leads to SDPA, otherwise the matcher doesn't find the pattern
                // the second one leads to Assign, and this is checked later
                // the third child is allowed to be a ShapeOf op only, thus one of them must be ShapeOf
                if (!std::any_of(children.begin(), children.end(), [](const ov::Input<ov::Node>& child) {
                        return ov::is_type_any_of<ov::op::v3::ShapeOf, ov::op::v0::ShapeOf>(child.get_node());
                    })) {
                    return false;
                }
                break;
            default:
                return false;
            }
        }

        ov::op::v6::Assign* assign_k_node = nullptr;
        ov::op::v6::Assign* assign_v_node = nullptr;
        ov::op::v0::Convert* assign_cvt_k_node = nullptr;
        ov::op::v0::Convert* assign_cvt_v_node = nullptr;
        if (!find_assign(concat_k_node, assign_k_node, assign_cvt_k_node)) {
            return false;
        }
        if (past_k_node->get_variable_id() != assign_k_node->get_variable_id()) {
            return false;
        }

        if (!find_assign(concat_v_node, assign_v_node, assign_cvt_v_node)) {
            return false;
        }
        if (past_v_node->get_variable_id() != assign_v_node->get_variable_id()) {
            return false;
        }

        auto is_optional_one_child = [&pattern_map](const std::vector<std::shared_ptr<Node>>& nodes) {
            return std::all_of(nodes.begin(), nodes.end(), [&](const std::shared_ptr<Node>& node) {
                if (pattern_map.count(node)) {
                    auto p = pattern_map.at(node).get_node_shared_ptr();
                    return p->get_output_target_inputs(0).size() == 1;
                }
                return true;
            });
        };
        auto is_optional_one_data_child = [&pattern_map](const std::shared_ptr<Node>& node) {
            if (!pattern_map.count(node)) {
                return true;
            }
            const auto children = pattern_map.at(node).get_target_inputs();
            return std::count_if(children.begin(), children.end(), [](const ov::Input<Node>& child) {
                       return !ov::is_type<ov::op::util::ShapeOfBase>(child.get_node());
                   }) == 1;
        };
        if (!is_optional_one_data_child(convert_past_k) || !is_optional_one_data_child(convert_past_v) ||
            !is_optional_one_child({transpose_q,
                                    transpose_k,
                                    transpose_v,
                                    reshape_k,
                                    unsqueeze_k,
                                    computed_bcst_k,
                                    multiply_k,
                                    reshape_v,
                                    unsqueeze_v,
                                    computed_bcst_v,
                                    multiply_v,
                                    mq_reshape_k,
                                    mq_reshape_v,
                                    computed_bcst3_k,
                                    computed_bcst3_v})) {
            return false;
        }

        // past_k & past_v must be reordered by same beam_idx
        const auto gather_k_node =
            ov::as_type_ptr<ov::op::util::GatherBase>(pattern_map.at(gather_input_k).get_node_shared_ptr());
        const auto gather_v_node =
            ov::as_type_ptr<ov::op::util::GatherBase>(pattern_map.at(gather_input_v).get_node_shared_ptr());
        OPENVINO_ASSERT(gather_k_node && gather_v_node, "StatefulSDPAFusion: expected Gather nodes for K and V");
        if (gather_k_node->input_value(1) != gather_v_node->input_value(1) ||
            gather_k_node->get_output_target_inputs(0).size() != 1 ||
            gather_v_node->get_output_target_inputs(0).size() != 1) {
            return false;
        }

        OutputVector args = sdp_node->input_values();
        args[0] = pattern_map.at(cur_q);
        args[1] = pattern_map.at(cur_k);
        args[2] = pattern_map.at(cur_v);
        args.push_back(pattern_map.at(beam_idx));
        args.push_back(gather_k_node->input_value(0));
        args.push_back(gather_v_node->input_value(0));
        ov::intel_cpu::ScaledDotProductAttentionWithKVCache::Config config;

        config.is_causal = sdp_node->get_causal();
        config.fuse_concat = true;

        if (pattern_map.count(order_q) && pattern_map.count(order_k) && pattern_map.count(order_v)) {
            const auto order_q_node =
                ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(order_q).get_node_shared_ptr());
            const auto order_k_node =
                ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(order_k).get_node_shared_ptr());
            const auto order_v_node =
                ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(order_v).get_node_shared_ptr());
            const auto& permute_q = order_q_node->cast_vector<int32_t>();
            const auto& permute_k = order_k_node->cast_vector<int32_t>();
            const auto& permute_v = order_v_node->cast_vector<int32_t>();
            if (permute_q != permute_k || permute_q != permute_v) {
                return false;
            }
            config.permute_axes.resize(permute_q.size());
            for (size_t i = 0; i < permute_q.size(); i++) {
                config.permute_axes[i] = static_cast<size_t>(permute_q[i]);
            }
        }

        if (!is_supported_by_fused_node(*sdp_node,
                                        pattern_map.at(cur_q),
                                        pattern_map.at(cur_k),
                                        pattern_map.at(cur_v),
                                        gather_k_node->input_value(0),
                                        gather_v_node->input_value(0),
                                        config.permute_axes)) {
            return false;
        }

        const auto& old_node = sdp_node;
        auto new_node = std::make_shared<ov::intel_cpu::ScaledDotProductAttentionWithKVCache>(args, config);
        new_node->set_friendly_name(old_node->get_friendly_name());
        copy_runtime_info(old_node, new_node);
        ov::replace_node(old_node, {new_node->output(0)});
        if (assign_cvt_k_node) {
            assign_cvt_k_node->set_arguments({new_node->output(1)});
        } else {
            assign_k_node->set_arguments({new_node->output(1)});
        }

        if (assign_cvt_v_node) {
            assign_cvt_v_node->set_arguments({new_node->output(2)});
        } else {
            assign_v_node->set_arguments({new_node->output(2)});
        }

        // Without this reroute the dead Concat keeps the old Gather alive as a MemoryInput child;
        // MatchSdpaKvCache rejects non-{SDPA, ShapeOf} children and the fused kernel asserts on null states.
        auto reroute_shape_of_consumers = [](const std::shared_ptr<Node>& concat_node,
                                             const ov::Output<ov::Node>& replacement) {
            std::vector<ov::Input<Node>> shape_of_inputs;
            for (const auto& target : concat_node->get_output_target_inputs(0)) {
                auto* child = target.get_node();
                if (ov::is_type<ov::op::util::ShapeOfBase>(child)) {
                    shape_of_inputs.push_back(target);
                }
            }
            for (const auto& inp : shape_of_inputs) {
                inp.replace_source_output(replacement);
            }
        };
        reroute_shape_of_consumers(concat_k_node, new_node->output(1));
        reroute_shape_of_consumers(concat_v_node, new_node->output(2));

        // Markup pattern:
        // ReadValue->Convert(Optional)->ScaledDotProductAttentionWithKVCache->Convert(Optional)->Assign, so that
        // ReadValue can't be replaced with ReadValueWithSubgraph in this pattern.
        // TODO: Temporarily skip this pattern. If MemoryInputSDPA supports Subgraph in the future, it may be deleted.
        past_k_node->get_rt_info()["DisableInitSubgraphFusing"] = true;
        past_v_node->get_rt_info()["DisableInitSubgraphFusing"] = true;

        m_processed_k_variable_ids.insert(past_k_node->get_variable_id());
        m_processed_v_variable_ids.insert(past_v_node->get_variable_id());
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(sdp, matcher_name);
    this->register_matcher(m, callback);
}

bool SDPASubgraphFusion::run_on_model(const std::shared_ptr<ov::Model>& f) {
    RUN_ON_FUNCTION_SCOPE(SDPASubgraphFusion);
    ov::pass::SymbolicOptimizations symbolic_optimizations(true, get_pass_config());
    auto& ctx_manager = *symbolic_optimizations.get_manager();

    CPU_REGISTER_PASS_COMMON(ctx_manager, ov::pass::SimplifyGatherShapeOf);
    CPU_REGISTER_PASS_COMMON(ctx_manager, ov::pass::transpose_sinking::TSShapeOfForward);
    CPU_REGISTER_PASS_COMMON(ctx_manager, StatefulSDPAFusion);
    // TODO: remove the following after snippets support patterns with dynamic shapes
    CPU_REGISTER_PASS_X64(ctx_manager, ov::intel_cpu::SDPAFuseTransposeReshape);

    return symbolic_optimizations.run_on_model(f);
}

}  // namespace ov::intel_cpu

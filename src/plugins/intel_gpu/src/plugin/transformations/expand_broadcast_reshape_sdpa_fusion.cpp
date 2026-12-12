// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expand_broadcast_reshape_sdpa_fusion.hpp"

#include <algorithm>
#include <optional>

#include "intel_gpu/op/kv_cache.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "transformations/symbolic_transformations/utils.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
using ov::pass::pattern::op::Or;

namespace {
// True when the 5D expansion only inserts a unit axis into its source; otherwise it also splits or merges
// dimensions (e.g. flat [1, 1, L*H, S] cache rows into [1, L, H, 1, S]) and its source cannot replace it.
bool only_inserts_unit_axis(const ov::Node& expansion) {
    const auto& in = expansion.get_input_partial_shape(0);
    const auto& out = expansion.get_output_partial_shape(0);
    if (in.rank().is_dynamic() || out.rank().is_dynamic() || out.size() != in.size() + 1) {
        return false;
    }
    if (ov::is_type<ov::op::v0::Unsqueeze>(&expansion)) {
        return true;
    }
    for (size_t axis = 0; axis < out.size(); ++axis) {
        if (out[axis].is_dynamic() || out[axis].get_length() != 1) {
            continue;
        }
        bool same = true;
        for (size_t i = 0; i < in.size() && same; ++i) {
            same = ov::symbol::util::dims_are_equal(in[i], out[i < axis ? i : i + 1]);
        }
        if (same) {
            return true;
        }
    }
    return false;
}
}  // namespace

ExpandBroadcastReshapeSDPAFusion::ExpandBroadcastReshapeSDPAFusion() {
    using namespace ov::pass::pattern;

    // ── Pattern A predicates ──
    auto unsqueeze_predicate = rank_equals(5) && consumers_count(1);

    auto broadcast_predicate = unsqueeze_predicate && [](const ov::Output<ov::Node>& output) -> bool {
        const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(output.get_node_shared_ptr());
        return broadcast && broadcast->get_broadcast_spec().m_type == ov::op::BroadcastType::BIDIRECTIONAL;
    };

    auto reshape_predicate = rank_equals(4) && consumers_count(1);

    // ── Shared inputs ──
    auto input_a_m = any_input();
    auto input_attn_mask_m = any_input();
    auto input_scale_m = any_input();
    // ── Pattern A: KVCache → [Unsqueeze|Reshape](5D) → Broadcast(BIDIRECTIONAL) → Reshape(4D) → [Convert] ──
    auto input_b_kvcache_m = wrap_type<ov::intel_gpu::op::KVCache>({any_input(), any_input()});
    auto input_c_kvcache_m = wrap_type<ov::intel_gpu::op::KVCache>({any_input(), any_input()});

    auto input_b_rope_m = wrap_type<ov::op::internal::RoPE>({any_input(), any_input(), any_input()});
    auto concat_b_m = optional<ov::op::v0::Concat>({any_input(), any_input()});
    auto pre_reshape_input_b_m = std::make_shared<Or>(OutputVector{input_b_rope_m, concat_b_m});

    auto input_c_transpose_m = wrap_type<ov::op::v1::Transpose>({any_input(), any_input()});
    auto input_c_reshape_m = optional<ov::op::v1::Reshape>({input_c_transpose_m, any_input()});
    auto concat_c_m = optional<ov::op::v0::Concat>({any_input(), any_input()});
    auto pre_reshape_input_c_m = std::make_shared<Or>(OutputVector{input_c_transpose_m, input_c_reshape_m, concat_c_m});

    auto axes_const_b_m = wrap_type<ov::op::v0::Constant>();
    auto axes_const_c_m = wrap_type<ov::op::v0::Constant>();

    auto unsqueeze_b_m = wrap_type<ov::op::v0::Unsqueeze>({input_b_kvcache_m, axes_const_b_m}, unsqueeze_predicate);
    auto unsqueeze_c_m = wrap_type<ov::op::v0::Unsqueeze>({input_c_kvcache_m, axes_const_c_m}, unsqueeze_predicate);

    auto pre_reshape_b_m = wrap_type<ov::op::v1::Reshape>({pre_reshape_input_b_m, any_input()}, unsqueeze_predicate);
    auto pre_reshape_c_m = wrap_type<ov::op::v1::Reshape>({pre_reshape_input_c_m, any_input()}, unsqueeze_predicate);

    auto broadcast_input_b_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{unsqueeze_b_m, pre_reshape_b_m});
    auto broadcast_input_c_m = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{unsqueeze_c_m, pre_reshape_c_m});
    auto broadcast_b_m = wrap_type<ov::op::v3::Broadcast>({broadcast_input_b_m, any_input()}, broadcast_predicate);
    auto broadcast_c_m = wrap_type<ov::op::v3::Broadcast>({broadcast_input_c_m, any_input()}, broadcast_predicate);
    auto reshape_b_m = wrap_type<ov::op::v1::Reshape>({broadcast_b_m, any_input()}, reshape_predicate);
    auto reshape_c_m = wrap_type<ov::op::v1::Reshape>({broadcast_c_m, any_input()}, reshape_predicate);

    auto convert_reshape_b_m = wrap_type<ov::op::v0::Convert>({reshape_b_m});
    auto convert_reshape_c_m = wrap_type<ov::op::v0::Convert>({reshape_c_m});

    auto concat_expand_pred = [](const ov::Output<ov::Node>& out) {
        auto concat = ov::as_type_ptr<ov::op::v0::Concat>(out.get_node_shared_ptr());
        if (!concat) {
            return false;
        }
        auto reshape_input = ov::as_type_ptr<ov::op::v1::Reshape>(concat->get_input_node_shared_ptr(0));
        bool reshape_check =
            reshape_input && reshape_input->get_output_partial_shape(0).rank().is_static() && reshape_input->get_output_partial_shape(0).size() == 5;

        return concat && concat->get_axis() == 2 && concat->get_input_size() > 2 && reshape_check;
    };

    auto reshape_k_m = wrap_type<ov::op::v1::Reshape>({any_input(), any_input()});
    auto concat_k_expand_m = wrap_type<ov::op::v0::Concat>(concat_expand_pred);
    auto broadcast_k_expand_m = wrap_type<ov::op::v3::Broadcast>({reshape_k_m, any_input()});
    auto expand_key_m = std::make_shared<ov::pass::pattern::op::Label>(ov::element::dynamic,
                                                                       ov::PartialShape::dynamic(),
                                                                       rank_equals(5),
                                                                       OutputVector{concat_k_expand_m, broadcast_k_expand_m});
    auto reshape_b_b_m = wrap_type<ov::op::v1::Reshape>({expand_key_m, any_input()}, rank_equals(4));

    auto reshape_v_m = wrap_type<ov::op::v1::Reshape>({any_input(), any_input()});
    auto concat_v_expand_m = wrap_type<ov::op::v0::Concat>(concat_expand_pred);
    auto broadcast_v_expand_m = wrap_type<ov::op::v3::Broadcast>({reshape_v_m, any_input()});
    auto expand_value_m = std::make_shared<ov::pass::pattern::op::Label>(ov::element::dynamic,
                                                                         ov::PartialShape::dynamic(),
                                                                         rank_equals(5),
                                                                         OutputVector{concat_v_expand_m, broadcast_v_expand_m});
    auto reshape_c_b_m = wrap_type<ov::op::v1::Reshape>({expand_value_m, any_input()}, rank_equals(4));

    // ── Combined K/V inputs: Pattern A (with optional Convert) OR Pattern B ──
    auto key_input_m = std::make_shared<Or>(OutputVector{reshape_b_m, convert_reshape_b_m, reshape_b_b_m});
    auto value_input_m = std::make_shared<Or>(OutputVector{reshape_c_m, convert_reshape_c_m, reshape_c_b_m});

    // ── SDPA variants ──
    auto sdpa_without_attn_mask_m = wrap_type<op::SDPA>({input_a_m, key_input_m, value_input_m});
    auto sdpa_with_attn_mask_m = wrap_type<op::SDPA>({input_a_m, key_input_m, value_input_m, input_attn_mask_m});
    auto sdpa_with_attn_mask_and_scale_m = wrap_type<op::SDPA>({input_a_m, key_input_m, value_input_m, input_attn_mask_m, input_scale_m});

    auto sdpa_m = std::make_shared<Or>(OutputVector{sdpa_without_attn_mask_m, sdpa_with_attn_mask_m, sdpa_with_attn_mask_and_scale_m});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();

        auto sdpa = ov::as_type_ptr<op::SDPA>(m.get_match_root());

        auto valid_broadcast_target_shape = [](const std::vector<int32_t>& input_shape, const std::vector<int32_t>& target_shape, bool is_static_output) {
            if (is_static_output) {
                // For static output shapes, check that input_shape and target_shape differ in exactly one dimension
                if (input_shape.empty() || (input_shape.size() != target_shape.size())) {
                    return false;
                }
                int diff_cnt = 0;
                for (size_t i = 0; i < input_shape.size(); ++i) {
                    if (input_shape[i] != target_shape[i]) {
                        ++diff_cnt;
                    }
                }
                return diff_cnt == 1;
            }
            // For dynamic output shapes, check the target_shape pattern
            return std::count_if(target_shape.begin(), target_shape.end(), [](int32_t s) {
                       return s != 1;
                   }) == 1;
        };
        auto get_input_shape = [](const std::shared_ptr<ov::op::v3::Broadcast>& broadcast) -> std::vector<int32_t> {
            if (!broadcast) {
                return {};
            }
            auto input_node = broadcast->get_input_node_shared_ptr(0);
            if (input_node && input_node->get_output_partial_shape(0).is_static()) {
                auto pshape = input_node->get_output_shape(0);
                std::vector<int32_t> result(pshape.size());
                std::transform(pshape.begin(), pshape.end(), result.begin(), [](size_t v) {
                    return static_cast<int32_t>(v);
                });
                return result;
            }
            return {};
        };

        // ── Pattern B path: bypass reshape→expand→reshape by rewiring SDPA inputs directly ──
        if (pattern_map.count(expand_key_m) > 0) {
            if (pattern_map.count(expand_value_m) == 0) {
                return false;
            }

            // --- Validate broadcast for expand_key_m ---
            auto expand_key_node = pattern_map.at(expand_key_m).get_node_shared_ptr();
            if (auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(expand_key_node)) {
                auto input_node = broadcast->get_input_node_shared_ptr(0);
                auto target_shape_const = ov::as_type_ptr<ov::op::v0::Constant>(broadcast->get_input_node_shared_ptr(1));
                if (input_node && target_shape_const) {
                    auto input_shape_vec = get_input_shape(broadcast);
                    auto target_shape_vec = target_shape_const->cast_vector<int32_t>();
                    bool is_static = broadcast->get_output_partial_shape(0).is_static();
                    if (!valid_broadcast_target_shape(input_shape_vec, target_shape_vec, is_static)) {
                        return false;
                    }
                }
            }

            // --- Validate broadcast for expand_value_m ---
            auto expand_value_node = pattern_map.at(expand_value_m).get_node_shared_ptr();
            if (auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(expand_value_node)) {
                auto input_node = broadcast->get_input_node_shared_ptr(0);
                auto target_shape_const = ov::as_type_ptr<ov::op::v0::Constant>(broadcast->get_input_node_shared_ptr(1));
                if (input_node && target_shape_const) {
                    auto input_shape_vec = get_input_shape(broadcast);
                    auto target_shape_vec = target_shape_const->cast_vector<int32_t>();
                    bool is_static = broadcast->get_output_partial_shape(0).is_static();
                    if (!valid_broadcast_target_shape(input_shape_vec, target_shape_vec, is_static)) {
                        return false;
                    }
                }
            }

            auto rank_matches_order = [](const ov::Output<ov::Node>& out, size_t order_size) -> bool {
                const auto& r = out.get_partial_shape().rank();
                return r.is_static() && r.get_length() == static_cast<int64_t>(order_size);
            };
            auto replace_sdpa_inputs = [&](ov::Node* reshape_k, ov::Node* reshape_v) {
                auto key_source = reshape_k->input_value(0);
                auto value_source = reshape_v->input_value(0);
                if (!rank_matches_order(key_source, sdpa->get_input1_transpose_order().size()) ||
                    !rank_matches_order(value_source, sdpa->get_input2_transpose_order().size()) ||
                    !only_inserts_unit_axis(*reshape_k) || !only_inserts_unit_axis(*reshape_v)) {
                    return false;
                }
                sdpa->input(1).replace_source_output(key_source);
                sdpa->input(2).replace_source_output(value_source);
                return true;
            };

            if (pattern_map.count(concat_k_expand_m) > 0 && pattern_map.count(concat_v_expand_m) > 0) {
                auto concat_k_node = pattern_map.at(concat_k_expand_m).get_node_shared_ptr();
                auto* reshape_k = concat_k_node->input_value(0).get_node();
                auto concat_v_node = pattern_map.at(concat_v_expand_m).get_node_shared_ptr();
                auto* reshape_v = concat_v_node->input_value(0).get_node();
                return replace_sdpa_inputs(reshape_k, reshape_v);
            }

            if (pattern_map.count(broadcast_k_expand_m) > 0 && pattern_map.count(broadcast_v_expand_m) > 0) {
                auto* reshape_k = pattern_map.at(reshape_k_m).get_node_shared_ptr().get();
                auto* reshape_v = pattern_map.at(reshape_v_m).get_node_shared_ptr().get();
                return replace_sdpa_inputs(reshape_k, reshape_v);
            }
        }

        // ── Pattern A path: validate broadcast shapes and rebuild SDPA without the expand chain ──
        auto broadcast_b = ov::as_type_ptr<ov::op::v3::Broadcast>(pattern_map.at(broadcast_b_m).get_node_shared_ptr());
        auto broadcast_c = ov::as_type_ptr<ov::op::v3::Broadcast>(pattern_map.at(broadcast_c_m).get_node_shared_ptr());

        std::vector<int32_t> target_shape_val_b;
        auto target_shape_constant_b = ov::as_type_ptr<ov::op::v0::Constant>(broadcast_b->get_input_node_shared_ptr(1));
        if (target_shape_constant_b) {
            target_shape_val_b = target_shape_constant_b->cast_vector<int32_t>();
            std::vector<int32_t> input_shape_b = get_input_shape(broadcast_b);
            bool is_static_b = broadcast_b->get_output_partial_shape(0).is_static();
            if (!valid_broadcast_target_shape(input_shape_b, target_shape_val_b, is_static_b)) {
                return false;
            }
        }

        std::vector<int32_t> target_shape_val_c;
        auto target_shape_constant_c = ov::as_type_ptr<ov::op::v0::Constant>(broadcast_c->get_input_node_shared_ptr(1));
        if (target_shape_constant_c) {
            target_shape_val_c = target_shape_constant_c->cast_vector<int32_t>();
            std::vector<int32_t> input_shape_c = get_input_shape(broadcast_c);
            bool is_static_c = broadcast_c->get_output_partial_shape(0).is_static();
            if (!valid_broadcast_target_shape(input_shape_c, target_shape_val_c, is_static_c)) {
                return false;
            }
        }

        // Expect the same broadcast rules for key and value inputs
        if (target_shape_val_b != target_shape_val_c) {
            return false;
        }

        auto ensure_4d = [&](const ov::Output<ov::Node>& input,
                             const std::shared_ptr<ov::Node>& orig_5d_expansion,
                             const std::shared_ptr<ov::Node>& orig_broadcast) -> std::optional<ov::Output<ov::Node>> {
            const auto& pshape = input.get_partial_shape();

            // If it's already 4D, we don't need to do anything
            if (pshape.rank().is_static() && pshape.rank().get_length() == 4 && only_inserts_unit_axis(*orig_5d_expansion)) {
                return input;
            }

            // Check which axis the Broadcast node is expanding
            auto pshape_in = orig_broadcast->get_input_partial_shape(0);
            auto pshape_out = orig_broadcast->get_output_partial_shape(0);
            int broadcast_axis = -1;

            for (size_t i = 0; i < pshape_in.size(); ++i) {
                if (pshape_in[i].is_static() && pshape_out[i].is_static()) {
                    if (pshape_in[i].get_length() == 1 && pshape_out[i].get_length() > 1) {
                        broadcast_axis = static_cast<int>(i);
                        break;
                    }
                }
            }

            if (broadcast_axis == -1) {
                return std::nullopt;
            }

            // handle if the 5D expansion was a reshape
            if (auto reshape_node = ov::as_type_ptr<ov::op::v1::Reshape>(orig_5d_expansion)) {
                auto pshape = reshape_node->get_output_partial_shape(0);
                if (pshape.is_dynamic() && reshape_node->get_special_zero()) {
                    // Copy dimensions in the original target may constrain runtime input shapes.
                    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {broadcast_axis});
                    auto squeezed = std::make_shared<ov::op::v0::Squeeze>(reshape_node->output(0), axis);
                    squeezed->set_friendly_name(input.get_node()->get_friendly_name() + "_dynamic_4d_reshape");
                    ov::copy_runtime_info({orig_5d_expansion, orig_broadcast}, {axis, squeezed});
                    return squeezed->output(0);
                }
                if (pshape.is_dynamic() &&
                    !ov::is_type<ov::op::v0::Constant>(reshape_node->get_input_node_shared_ptr(1))) {
                    return std::nullopt;
                }
                std::vector<int64_t> shape_vec;
                for (const auto& dim : pshape) {
                    if (dim.is_static()) {
                        shape_vec.push_back(dim.get_length());
                    } else {
                        shape_vec.push_back(-1);
                    }
                }
                // Remove the broadcast axis
                shape_vec.erase(shape_vec.begin() + broadcast_axis);
                const auto inferred_dims = std::count(shape_vec.begin(), shape_vec.end(), -1);
                if (inferred_dims > 1 ||
                    (inferred_dims == 1 && std::find(shape_vec.begin(), shape_vec.end(), 0) != shape_vec.end())) {
                    return std::nullopt;
                }

                auto new_shape_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, shape_vec);
                auto new_reshape = std::make_shared<ov::op::v1::Reshape>(input, new_shape_const, false);
                new_reshape->set_friendly_name(input.get_node()->get_friendly_name() + "_dynamic_4d_reshape");
                ov::copy_runtime_info({orig_5d_expansion, orig_broadcast}, {new_shape_const, new_reshape});
                return new_reshape->output(0);
            }

            if (auto unsqueeze_node = ov::as_type_ptr<ov::op::v0::Unsqueeze>(orig_5d_expansion)) {
                auto pshape = unsqueeze_node->get_output_partial_shape(0);
                std::vector<int64_t> shape_vec;
                for (const auto& dim : pshape) {
                    if (dim.is_static()) {
                        shape_vec.push_back(dim.get_length());
                    } else {
                        shape_vec.push_back(0);
                    }
                }

                // Remove the broadcast axis
                shape_vec.erase(shape_vec.begin() + broadcast_axis);

                auto new_shape_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, shape_vec);
                auto new_reshape = std::make_shared<ov::op::v1::Reshape>(input, new_shape_const, true);
                new_reshape->set_friendly_name(input.get_node()->get_friendly_name() + "_dynamic_4d_unsqueeze_to_reshape");
                ov::copy_runtime_info({orig_5d_expansion, orig_broadcast}, {new_shape_const, new_reshape});
                return new_reshape->output(0);
            }

            return std::nullopt;
        };

        std::shared_ptr<ov::Node> k_5d;
        if (pattern_map.count(pre_reshape_b_m)) {
            k_5d = pattern_map.at(pre_reshape_b_m).get_node_shared_ptr();
        } else if (pattern_map.count(unsqueeze_b_m)) {
            k_5d = pattern_map.at(unsqueeze_b_m).get_node_shared_ptr();
        }

        std::shared_ptr<ov::Node> v_5d;
        if (pattern_map.count(pre_reshape_c_m)) {
            v_5d = pattern_map.at(pre_reshape_c_m).get_node_shared_ptr();
        } else if (pattern_map.count(unsqueeze_c_m)) {
            v_5d = pattern_map.at(unsqueeze_c_m).get_node_shared_ptr();
        }

        auto k_bc = pattern_map.at(broadcast_b_m).get_node_shared_ptr();
        auto v_bc = pattern_map.at(broadcast_c_m).get_node_shared_ptr();

        OutputVector data_inputs;
        data_inputs.push_back(pattern_map.at(input_a_m).get_node_shared_ptr());  // Q input
        if (pattern_map.count(unsqueeze_b_m) || pattern_map.count(pre_reshape_b_m)) {
            ov::Output<ov::Node> key_input = k_5d->input_value(0);
            auto opt_key_input = ensure_4d(key_input, k_5d, k_bc);
            if (!opt_key_input) {
                return false;
            }
            data_inputs.push_back(opt_key_input.value());
        } else {
            return false;
        }

        if (pattern_map.count(unsqueeze_c_m) || pattern_map.count(pre_reshape_c_m)) {
            ov::Output<ov::Node> value_input = v_5d->input_value(0);
            auto opt_value_input = ensure_4d(value_input, v_5d, v_bc);
            if (!opt_value_input) {
                return false;
            }
            data_inputs.push_back(opt_value_input.value());
        } else {
            return false;
        }

        if (pattern_map.find(sdpa_with_attn_mask_m) != pattern_map.end()) {
            data_inputs.push_back(sdpa->get_input_source_output(3));  // attn_mask
        } else if (pattern_map.find(sdpa_with_attn_mask_and_scale_m) != pattern_map.end()) {
            data_inputs.push_back(sdpa->get_input_source_output(3));  // attn_mask
            data_inputs.push_back(sdpa->get_input_source_output(4));  // scale
        }

        auto order_a = sdpa->get_input0_transpose_order();
        auto order_b = sdpa->get_input1_transpose_order();
        auto order_c = sdpa->get_input2_transpose_order();
        auto order_d = sdpa->get_output_transpose_order();

        auto sdpa_new = std::make_shared<op::SDPA>(data_inputs,
                               sdpa->get_causal(),
                               order_a,
                               order_b,
                               order_c,
                               order_d,
                               ov::element::dynamic,
                               sdpa->get_causal_mask_alignment(),
                               sdpa->get_sliding_window_size());

        sdpa_new->set_friendly_name(sdpa->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), sdpa_new);
        ov::replace_node(sdpa, sdpa_new);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(sdpa_m, "ExpandBroadcastReshapeSDPAFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

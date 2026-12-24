// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sdpa_valid_kv_lengths_fusion.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/cpu_opset/common/op/sdpa.hpp"

using namespace ov::pass::pattern;

namespace ov::intel_cpu {

namespace {

bool is_scalar_zero(const ov::Output<ov::Node>& out) {
    auto source = out;
    if (const auto convert_like = ov::as_type_ptr<ov::op::v1::ConvertLike>(source.get_node_shared_ptr())) {
        source = convert_like->input_value(0);
    }
    const auto constant = ov::util::get_constant_from_source(source);
    if (!constant || !constant->get_element_type().is_real() || ov::shape_size(constant->get_shape()) != 1) {
        return false;
    }
    return constant->cast_vector<double>()[0] == 0.0;
}

bool is_int_scalar_value(const ov::Output<ov::Node>& out, int64_t expected) {
    const auto constant = ov::util::get_constant_from_source(out);
    if (!constant || !constant->get_element_type().is_integral_number() || ov::shape_size(constant->get_shape()) != 1) {
        return false;
    }
    return constant->cast_vector<int64_t>()[0] == expected;
}

bool extract_valid_kv_lengths(const ov::Output<ov::Node>& pred,
                              ov::Output<ov::Node>& valid_lengths,
                              ov::Dimension& len_batch_dim) {
    const auto less = ov::as_type_ptr<ov::op::v1::Less>(pred.get_node_shared_ptr());
    if (!less) {
        return false;
    }
    const auto& rt_info = less->get_rt_info();
    const auto marker_it = rt_info.find("gqa_valid_kv_rows");
    if (marker_it == rt_info.end() || !marker_it->second.is<bool>() || !marker_it->second.as<bool>()) {
        return false;
    }

    const auto lhs_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(less->input_value(0).get_node_shared_ptr());
    if (!lhs_reshape) {
        return false;
    }
    const auto lhs_pattern_const = ov::util::get_constant_from_source(lhs_reshape->input_value(1));
    if (!lhs_pattern_const || !lhs_pattern_const->get_element_type().is_integral_number()) {
        return false;
    }
    const auto lhs_pattern = lhs_pattern_const->cast_vector<int64_t>();
    if (lhs_pattern.size() != 4 || lhs_pattern[0] != 1 || lhs_pattern[1] != 1 ||
        (lhs_pattern[2] != -1 && lhs_pattern[2] <= 0) || lhs_pattern[3] != 1) {
        return false;
    }
    const auto range = ov::as_type_ptr<ov::op::v4::Range>(lhs_reshape->input_value(0).get_node_shared_ptr());
    if (!range || !is_int_scalar_value(range->input_value(0), 0) || !is_int_scalar_value(range->input_value(2), 1)) {
        return false;
    }

    const auto rhs_out = less->input_value(1);
    if (const auto rhs_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(rhs_out.get_node_shared_ptr())) {
        const auto rhs_pattern_const = ov::util::get_constant_from_source(rhs_reshape->input_value(1));
        if (!rhs_pattern_const || !rhs_pattern_const->get_element_type().is_integral_number()) {
            return false;
        }
        const auto rhs_pattern = rhs_pattern_const->cast_vector<int64_t>();
        if (rhs_pattern.size() != 4 || (rhs_pattern[0] != -1 && rhs_pattern[0] < 1) || rhs_pattern[1] != 1 ||
            rhs_pattern[2] != 1 || rhs_pattern[3] != 1) {
            return false;
        }
        const auto candidate = rhs_reshape->input_value(0);
        valid_lengths = candidate.get_partial_shape().rank().is_static() ? candidate : rhs_reshape->output(0);
    } else {
        const auto& rhs_ps = rhs_out.get_partial_shape();
        if (rhs_ps.rank().is_dynamic() || rhs_ps.size() != 4 || rhs_ps[1] != 1 || rhs_ps[2] != 1 || rhs_ps[3] != 1) {
            return false;
        }
        valid_lengths = rhs_out;
    }

    if (!valid_lengths.get_element_type().is_integral_number() ||
        valid_lengths.get_partial_shape().rank().is_dynamic()) {
        return false;
    }
    const auto& rhs_ps = rhs_out.get_partial_shape();
    len_batch_dim = (rhs_ps.rank().is_static() && rhs_ps.size() == 4) ? rhs_ps[0] : ov::Dimension::dynamic();
    return true;
}

bool is_supported_by_valid_lengths_sdpa(const ov::op::v13::ScaledDotProductAttention& sdpa,
                                        const ov::Output<ov::Node>& q,
                                        const ov::Output<ov::Node>& k,
                                        const ov::Output<ov::Node>& v,
                                        const ov::Dimension& len_batch_dim) {
    if (!sdpa.is_dynamic() || sdpa.get_causal()) {
        return false;
    }
    const auto q_et = q.get_element_type();
    if (!q_et.is_real() || k.get_element_type() != q_et || v.get_element_type() != q_et) {
        return false;
    }

    const auto& q_ps = q.get_partial_shape();
    const auto& k_ps = k.get_partial_shape();
    const auto& v_ps = v.get_partial_shape();
    if (q_ps.rank().is_dynamic() || q_ps.size() != 4 || k_ps.rank().is_dynamic() || k_ps.size() != 4 ||
        v_ps.rank().is_dynamic() || v_ps.size() != 4) {
        return false;
    }

    // Native CPU SDPA requires matching batch sizes across Q, K, V (no batch=1 broadcast on K/V).
    const bool q_batch_is_one = q_ps[0].is_static() && q_ps[0].get_length() == 1;
    for (const auto& kv_ps : {k_ps, v_ps}) {
        if (!q_ps[0].compatible(kv_ps[0])) {
            return false;
        }
        if (!q_batch_is_one && kv_ps[0].is_static() && kv_ps[0].get_length() == 1) {
            return false;
        }
    }
    if (len_batch_dim.is_static() && len_batch_dim.get_length() != 1 && !len_batch_dim.compatible(q_ps[0])) {
        return false;
    }

    if (!k_ps[1].compatible(v_ps[1]) || !k_ps[2].compatible(v_ps[2]) || !q_ps[3].compatible(k_ps[3])) {
        return false;
    }
    if (k_ps[1].is_static() && k_ps[1].get_length() <= 0) {
        return false;
    }
    if (v_ps[1].is_static() && v_ps[1].get_length() <= 0) {
        return false;
    }
    if (q_ps[1].is_static() && k_ps[1].is_static() && q_ps[1].get_length() % k_ps[1].get_length() != 0) {
        return false;
    }
    if (q_ps[1].is_static() && v_ps[1].is_static() && q_ps[1].get_length() % v_ps[1].get_length() != 0) {
        return false;
    }

    const size_t input_size = sdpa.get_input_size();
    if (input_size > 3) {
        const auto& mask_ps = sdpa.get_input_partial_shape(3);
        if (mask_ps.rank().is_dynamic() || mask_ps.size() > 4) {
            return false;
        }
        if (mask_ps.size() < 2) {
            // Only accept a scalar zero placeholder mask (used when scale is given without an additive mask).
            if (!is_scalar_zero(sdpa.input_value(3))) {
                return false;
            }
        } else {
            const auto& mask_last_dim = mask_ps[mask_ps.size() - 1];
            const bool kv_len_is_one = k_ps[2].is_static() && k_ps[2].get_length() == 1;
            if (!kv_len_is_one && mask_last_dim.is_static() && mask_last_dim.get_length() == 1) {
                return false;
            }
        }
    }

    // Native CPU SDPA interprets scale == 0.0F as "use default 1 / sqrt(D)", whereas v13 multiplies by 0.
    if (input_size > 4) {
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

    if (input_size > 5) {
        const auto& sink_ps = sdpa.get_input_partial_shape(5);
        if (sink_ps.rank().is_dynamic() || sink_ps.size() != 4 || (sink_ps[3].is_static() && sink_ps[3] != 1)) {
            return false;
        }
    }

    return true;
}

// Unwraps GroupQueryAttentionDecomposition's grouped KV-head replication when present:
//   Select [B, Hk, S, D] -> Reshape [B, Hk, 1, S, D] -> Concat(G copies, axis=2) [B, Hk, G, S, D]
//   -> Reshape [B, Hk * G, S, D]
// Direct Select inputs pass through with repeat_factor = 1.
std::shared_ptr<ov::op::v1::Select> unwrap_kv_guard(const ov::Output<ov::Node>& input,
                                                    size_t& repeat_factor,
                                                    ov::NodeVector& unwrapped_nodes) {
    repeat_factor = 1;
    unwrapped_nodes.clear();
    if (auto select = ov::as_type_ptr<ov::op::v1::Select>(input.get_node_shared_ptr())) {
        return select;
    }

    const auto outer_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(input.get_node_shared_ptr());
    if (!outer_reshape || outer_reshape->get_special_zero()) {
        return nullptr;
    }
    const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(outer_reshape->input_value(0).get_node_shared_ptr());
    if (!concat || concat->get_input_size() < 2) {
        return nullptr;
    }
    const auto& concat_ps = concat->get_output_partial_shape(0);
    if (concat_ps.rank().is_dynamic() || concat_ps.size() != 5) {
        return nullptr;
    }
    const int64_t axis = concat->get_axis();
    if (axis != 2 && axis != -3) {
        return nullptr;
    }
    const auto repeated_in = concat->input_value(0);
    for (size_t i = 1; i < concat->get_input_size(); ++i) {
        if (concat->input_value(i) != repeated_in) {
            return nullptr;
        }
    }
    const auto inner_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(repeated_in.get_node_shared_ptr());
    if (!inner_reshape || inner_reshape->get_special_zero()) {
        return nullptr;
    }
    const auto select = ov::as_type_ptr<ov::op::v1::Select>(inner_reshape->input_value(0).get_node_shared_ptr());
    if (!select) {
        return nullptr;
    }

    const auto& outer_ps = outer_reshape->get_output_partial_shape(0);
    const auto& inner_ps = inner_reshape->get_output_partial_shape(0);
    const auto& src_ps = select->get_output_partial_shape(0);
    if (outer_ps.rank().is_dynamic() || outer_ps.size() != 4 || inner_ps.rank().is_dynamic() || inner_ps.size() != 5 ||
        src_ps.rank().is_dynamic() || src_ps.size() != 4) {
        return nullptr;
    }
    if (!src_ps[1].is_static() || !outer_ps[1].is_static() || inner_ps[1] != src_ps[1] || inner_ps[2] != 1) {
        return nullptr;
    }
    const size_t group = concat->get_input_size();
    if (outer_ps[1].get_length() != src_ps[1].get_length() * static_cast<int64_t>(group)) {
        return nullptr;
    }
    if (!inner_ps[0].compatible(src_ps[0]) || !outer_ps[0].compatible(src_ps[0]) || inner_ps[3] != src_ps[2] ||
        outer_ps[2] != src_ps[2] || inner_ps[4] != src_ps[3] || outer_ps[3] != src_ps[3]) {
        return nullptr;
    }

    repeat_factor = group;
    unwrapped_nodes = {outer_reshape, concat, inner_reshape};
    return select;
}

}  // namespace

SDPAValidKVLengthsFusion::SDPAValidKVLengthsFusion() {
    MATCHER_SCOPE(SDPAValidKVLengthsFusion);

    auto sdp_m = wrap_type<ov::op::v13::ScaledDotProductAttention>();

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto sdp_node = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(m.get_match_root());
        if (!sdp_node || transformation_callback(sdp_node)) {
            return false;
        }
        const size_t input_size = sdp_node->get_input_size();
        if (input_size < 3 || input_size > 6) {
            return false;
        }

        size_t k_repeat = 1;
        size_t v_repeat = 1;
        ov::NodeVector unwrapped_k;
        ov::NodeVector unwrapped_v;
        const auto select_k = unwrap_kv_guard(sdp_node->input_value(1), k_repeat, unwrapped_k);
        const auto select_v = unwrap_kv_guard(sdp_node->input_value(2), v_repeat, unwrapped_v);
        if (!select_k || !select_v || k_repeat != v_repeat) {
            return false;
        }
        if (select_k->get_auto_broadcast().m_type != ov::op::AutoBroadcastType::NUMPY ||
            select_v->get_auto_broadcast().m_type != ov::op::AutoBroadcastType::NUMPY) {
            return false;
        }

        const auto pred = select_k->input_value(0);
        if (select_v->input_value(0) != pred) {
            return false;
        }
        if (!is_scalar_zero(select_k->input_value(2)) || !is_scalar_zero(select_v->input_value(2))) {
            return false;
        }

        ov::Output<ov::Node> valid_lengths;
        ov::Dimension len_batch_dim;
        if (!extract_valid_kv_lengths(pred, valid_lengths, len_batch_dim)) {
            return false;
        }

        const auto q = sdp_node->input_value(0);
        const auto raw_k = select_k->input_value(1);
        const auto raw_v = select_v->input_value(1);
        if (k_repeat > 1) {
            const auto& q_ps = q.get_partial_shape();
            const auto& k_ps = raw_k.get_partial_shape();
            if (q_ps.rank().is_dynamic() || q_ps.size() != 4 || !q_ps[1].is_static() || k_ps.rank().is_dynamic() ||
                k_ps.size() != 4 || !k_ps[1].is_static() ||
                q_ps[1].get_length() != k_ps[1].get_length() * static_cast<int64_t>(k_repeat)) {
                return false;
            }
        }

        if (!is_supported_by_valid_lengths_sdpa(*sdp_node, q, raw_k, raw_v, len_batch_dim)) {
            return false;
        }

        ov::OutputVector args = sdp_node->input_values();
        args[1] = raw_k;
        args[2] = raw_v;
        args.push_back(valid_lengths);

        ScaledDotProductAttentionWithKVCache::Config config;
        config.is_causal = sdp_node->get_causal();
        config.fuse_concat = false;
        config.has_valid_kv_lengths = true;

        auto new_node = std::make_shared<ScaledDotProductAttentionWithKVCache>(args, config);
        new_node->set_friendly_name(sdp_node->get_friendly_name());
        ov::NodeVector rt_from = {sdp_node, select_k, select_v, pred.get_node_shared_ptr()};
        rt_from.insert(rt_from.end(), unwrapped_k.begin(), unwrapped_k.end());
        rt_from.insert(rt_from.end(), unwrapped_v.begin(), unwrapped_v.end());
        ov::copy_runtime_info(rt_from, new_node);
        ov::replace_node(sdp_node, {new_node->output(0)});
        return true;
    };

    auto m = std::make_shared<Matcher>(sdp_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu

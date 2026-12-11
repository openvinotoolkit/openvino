// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/eliminate_nop_sdpa_mask.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/symbolic_transformations/utils.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace ov::pass {

namespace {

bool dim_is_one(const ov::Dimension& dim) {
    return dim.is_static() && dim.get_length() == 1;
}

bool is_nop_mask_constant(const std::shared_ptr<v0::Constant>& constant) {
    const auto& const_et = constant->get_element_type();
    const auto& shape = constant->get_shape();
    if (ov::shape_size(shape) == 0 || !constant->get_data_ptr()) {
        return false;
    }

    // Check element 0 via folded OV ops (O(1)). When all elements are bitwise identical
    // (cached on Constant, the common case for exported no-op masks), this avoids materializing
    // a full-size Equal output tensor.
    const auto first_elem = std::make_shared<v0::Constant>(const_et, Shape{}, constant->get_data_ptr());
    std::shared_ptr<v0::Constant> zero_const;
    if (const_et == element::boolean) {
        if (!first_elem->cast_vector<bool>()[0]) {
            return false;
        }
    } else {
        zero_const = v0::Constant::create(const_et, Shape{}, {0});
        const auto first_eq =
            ov::as_type_ptr<v0::Constant>(ov::op::util::make_try_fold<v1::Equal>(first_elem, zero_const));
        if (!first_eq || !first_eq->cast_vector<bool>()[0]) {
            return false;
        }
    }

    if (constant->get_all_data_elements_bitwise_identical() || shape.empty()) {
        return true;
    }

    // Fallback for non-bitwise-identical constants (e.g. mixed +0.0 / -0.0 floats): evaluate
    // element-wise comparison and logical-AND reduction via folded OV ops.
    std::shared_ptr<Node> eq_node = constant;
    if (const_et != element::boolean) {
        eq_node = ov::op::util::make_try_fold<v1::Equal>(constant, zero_const);
        if (!ov::is_type<v0::Constant>(eq_node)) {
            return false;
        }
    }
    std::vector<int64_t> axes(shape.size());
    std::iota(axes.begin(), axes.end(), 0);
    const auto axes_const = v0::Constant::create(element::i64, Shape{axes.size()}, axes);
    const auto all_nop =
        ov::as_type_ptr<v0::Constant>(ov::op::util::make_try_fold<v1::ReduceLogicalAnd>(eq_node, axes_const, false));
    return all_nop && all_nop->cast_vector<bool>()[0];
}

// Proves that `bcast` cannot reject any runtime target_shape accepted by the rest of the model,
// so bypassing it cannot silently accept inputs that the original Broadcast would have rejected.
bool is_broadcast_compatible_with_source(const ov::op::util::BroadcastBase& bcast) {
    const auto& src_ps = bcast.get_input_partial_shape(0);
    const auto& target_shape_ps = bcast.get_input_partial_shape(1);
    const auto& out_ps = bcast.get_output_partial_shape(0);
    if (!src_ps.is_static() || !target_shape_ps.is_static() || target_shape_ps.size() != 1 ||
        out_ps.rank().is_dynamic()) {
        return false;
    }

    const auto src_shape = src_ps.to_shape();
    const int64_t src_rank = static_cast<int64_t>(src_shape.size());
    const int64_t target_rank = target_shape_ps[0].get_length();
    const int64_t out_rank = out_ps.rank().get_length();
    const auto& mode = bcast.get_broadcast_spec();

    ov::PartialShape target_ps;
    bool target_ps_evaluated = false;
    bool target_ps_valid = false;
    auto get_target_ps = [&]() -> const ov::PartialShape* {
        if (!target_ps_evaluated) {
            target_ps_evaluated = true;
            target_ps_valid = ov::util::evaluate_as_partial_shape(bcast.input_value(1), target_ps) &&
                              target_ps.rank().is_static() && target_ps.rank().get_length() == target_rank;
        }
        return target_ps_valid ? &target_ps : nullptr;
    };

    switch (mode.m_type) {
    case op::BroadcastType::NUMPY: {
        if (target_rank != out_rank || src_rank > out_rank) {
            return false;
        }
        const int64_t offset = out_rank - src_rank;
        for (int64_t i = 0; i < src_rank; ++i) {
            if (src_shape[i] == 1) {
                continue;
            }
            const auto& out_dim = out_ps[offset + i];
            if (!out_dim.is_static() || out_dim.get_length() != static_cast<int64_t>(src_shape[i])) {
                return false;
            }
        }
        return true;
    }
    case op::BroadcastType::BIDIRECTIONAL: {
        if (out_rank != std::max(src_rank, target_rank)) {
            return false;
        }
        const int64_t src_pad = out_rank - src_rank;
        const int64_t target_pad = out_rank - target_rank;
        for (int64_t i = 0; i < src_rank; ++i) {
            if (src_shape[i] == 1) {
                continue;
            }
            const int64_t out_idx = src_pad + i;
            if (out_idx < target_pad) {
                continue;
            }
            const auto* tps = get_target_ps();
            if (!tps) {
                return false;
            }
            const auto& target_dim = (*tps)[out_idx - target_pad];
            if (!target_dim.is_static() ||
                (target_dim.get_length() != 1 && target_dim.get_length() != static_cast<int64_t>(src_shape[i]))) {
                return false;
            }
        }
        return true;
    }
    case op::BroadcastType::PDPD: {
        if (target_rank != out_rank) {
            return false;
        }
        const int64_t start_axis = (mode.m_axis == -1) ? (target_rank - src_rank) : mode.m_axis;
        if (start_axis < 0 || start_axis + src_rank > target_rank) {
            return false;
        }
        for (int64_t i = 0; i < src_rank; ++i) {
            if (src_shape[i] == 1) {
                continue;
            }
            const auto* tps = get_target_ps();
            if (!tps) {
                return false;
            }
            const auto& target_dim = (*tps)[start_axis + i];
            if (!target_dim.is_static() ||
                (target_dim.get_length() != 1 && target_dim.get_length() != static_cast<int64_t>(src_shape[i]))) {
                return false;
            }
        }
        return true;
    }
    case op::BroadcastType::NONE: {
        if (bcast.get_input_size() < 3 || target_rank != out_rank) {
            return false;
        }
        const auto axes_const = ov::util::get_constant_from_source(bcast.input_value(2));
        if (!axes_const || axes_const->get_shape().size() != 1) {
            return false;
        }
        const auto axes = axes_const->cast_vector<int64_t>();
        for (size_t i = 0; i < axes.size(); ++i) {
            if (axes[i] < 0 || axes[i] >= out_rank) {
                return false;
            }
            if (i > 0 && axes[i] <= axes[i - 1]) {
                return false;
            }
        }
        if (src_rank == 0) {
            if (axes.empty()) {
                return true;
            }
            return axes.size() == 1 && dim_is_one(out_ps[axes[0]]);
        }
        if (static_cast<int64_t>(axes.size()) != src_rank) {
            return false;
        }
        for (int64_t i = 0; i < src_rank; ++i) {
            if (src_shape[i] == 1) {
                continue;
            }
            const auto& out_dim = out_ps[axes[i]];
            if (!out_dim.is_static() || out_dim.get_length() != static_cast<int64_t>(src_shape[i])) {
                return false;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

ov::Interval broadcast_merge_interval(const ov::Interval& a, const ov::Interval& b) {
    const bool a_has_1 = a.contains(1);
    const bool b_has_1 = b.contains(1);
    if (a_has_1 && b_has_1) {
        return ov::Interval(std::min(a.get_min_val(), b.get_min_val()), std::max(a.get_max_val(), b.get_max_val()));
    }
    if (a_has_1) {
        return b;
    }
    if (b_has_1) {
        return a;
    }
    return a & b;
}

ov::Output<ov::Node> unwrap_convert(ov::Output<ov::Node> out) {
    if (ov::is_type<v0::Convert>(out.get_node_shared_ptr())) {
        return out.get_node()->input_value(0);
    }
    return out;
}

// Structurally proves that `mask_out` comes from a BroadcastBase whose target_shape entry for
// `mask_axis` directly extracts `cand_out`'s dimension at `cand_axis` (independent of SDPA).
bool is_broadcast_axis_from_tensor_dim(const ov::Output<ov::Node>& mask_out,
                                       int64_t mask_axis,
                                       const ov::Output<ov::Node>& cand_out,
                                       int64_t cand_axis) {
    const auto bcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(unwrap_convert(mask_out).get_node_shared_ptr());
    if (!bcast) {
        return false;
    }
    const auto& out_ps = bcast->get_output_partial_shape(0);
    const auto& target_ps = bcast->get_input_partial_shape(1);
    if (out_ps.rank().is_dynamic() || !target_ps.is_static() || target_ps.size() != 1) {
        return false;
    }

    const int64_t out_rank = out_ps.rank().get_length();
    const int64_t target_rank = target_ps[0].get_length();
    const auto mode = bcast->get_broadcast_spec().m_type;
    int64_t target_idx = mask_axis;
    if (mode == op::BroadcastType::BIDIRECTIONAL) {
        const int64_t target_pad = out_rank - target_rank;
        if (mask_axis < target_pad) {
            return false;
        }
        target_idx = mask_axis - target_pad;
    } else if (target_rank != out_rank) {
        return false;
    }

    const auto cand_rank = cand_out.get_partial_shape().rank().get_length();
    const auto target_node = unwrap_convert(bcast->input_value(1)).get_node_shared_ptr();
    if (ov::is_type<ov::op::util::ShapeOfBase>(target_node)) {
        return target_node->input_value(0) == cand_out && target_idx == cand_axis;
    }

    const auto concat = ov::as_type_ptr<v0::Concat>(target_node);
    if (!concat || concat->get_axis() != 0) {
        return false;
    }

    int64_t offset = 0;
    for (const auto& item : concat->input_values()) {
        const auto& item_ps = item.get_partial_shape();
        if (!item_ps.is_static() || item_ps.size() != 1) {
            return false;
        }
        const int64_t len = item_ps[0].get_length();
        if (target_idx < offset + len) {
            const auto item_node = unwrap_convert(item).get_node_shared_ptr();
            if (ov::is_type<ov::op::util::ShapeOfBase>(item_node)) {
                return item_node->input_value(0) == cand_out && (target_idx - offset) == cand_axis;
            }
            const auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(item_node);
            if (!gather || len != 1) {
                return false;
            }
            const auto gather_src = unwrap_convert(gather->input_value(0)).get_node_shared_ptr();
            if (!ov::is_type<ov::op::util::ShapeOfBase>(gather_src) || gather_src->input_value(0) != cand_out) {
                return false;
            }
            const auto axis_const = ov::util::get_constant_from_source(gather->input_value(2));
            const auto idx_const = ov::util::get_constant_from_source(gather->input_value(1));
            if (!axis_const || !idx_const || ov::shape_size(axis_const->get_shape()) != 1 ||
                ov::shape_size(idx_const->get_shape()) != 1) {
                return false;
            }
            const int64_t gather_axis = axis_const->cast_vector<int64_t>()[0];
            if (gather_axis != 0) {
                return false;
            }
            int64_t idx = idx_const->cast_vector<int64_t>()[0];
            if (idx < 0) {
                idx += cand_rank;
            }
            return idx == cand_axis;
        }
        offset += len;
    }
    return false;
}

// Checks that `mask_dim` (at `mask_axis` of `mask_out`) is provably equal to `cand_dim`
// (at `cand_axis` of `cand_out`) independently of SDPA's own broadcast validation, given the
// pre-mask SDPA interval `qkv_interval` at that axis.
bool is_dim_independently_equal(const ov::Output<ov::Node>& mask_out,
                                int64_t mask_axis,
                                const ov::Dimension& mask_dim,
                                const ov::Interval& qkv_interval,
                                const ov::Output<ov::Node>& cand_out,
                                int64_t cand_axis,
                                const ov::Dimension& cand_dim) {
    if (mask_dim.is_static()) {
        return cand_dim.is_static() && cand_dim.get_length() == mask_dim.get_length();
    }
    // When neither the pre-mask SDPA interval nor mask_dim contains 1, SDPA's own
    // Dimension::broadcast_merge calls Dimension::merge -> ov::symbol::set_equal during
    // SymbolicPropagation, making independent bounded dimensions appear symbol-equivalent.
    // Only trust symbol equality when SDPA could not have merged the symbols; otherwise
    // require direct structural ShapeOf provenance from the candidate Q/K/V tensor.
    if ((qkv_interval.contains(1) || mask_dim.get_interval().contains(1)) &&
        ov::symbol::are_equal(mask_dim.get_symbol(), cand_dim.get_symbol())) {
        return true;
    }
    return is_broadcast_axis_from_tensor_dim(mask_out, mask_axis, cand_out, cand_axis);
}

// Verifies that removing or collapsing `attn_mask` to a scalar cannot change SDPA output shape
// inference or hide a runtime broadcast mismatch against Q, K, or V.
bool is_mask_shape_non_broadcasting(const ov::Node& sdpa) {
    const auto q_out = sdpa.input_value(0);
    const auto k_out = sdpa.input_value(1);
    const auto v_out = sdpa.input_value(2);
    const auto mask_out = sdpa.input_value(3);

    const auto& q_ps = q_out.get_partial_shape();
    const auto& k_ps = k_out.get_partial_shape();
    const auto& v_ps = v_out.get_partial_shape();
    const auto& mask_ps = mask_out.get_partial_shape();

    if (q_ps.rank().is_dynamic() || k_ps.rank().is_dynamic() || v_ps.rank().is_dynamic() ||
        mask_ps.rank().is_dynamic()) {
        return false;
    }

    const int64_t q_rank = q_ps.rank().get_length();
    const int64_t k_rank = k_ps.rank().get_length();
    const int64_t v_rank = v_ps.rank().get_length();
    if (q_rank < 3 || k_rank < 3 || v_rank < 3) {
        return false;
    }

    const int64_t mask_rank = mask_ps.rank().get_length();
    if (mask_rank == 0) {
        return true;
    }
    if (mask_rank < 2) {
        return false;
    }

    const int64_t qkv_max_rank = std::max({q_rank, k_rank, v_rank});
    if (mask_rank > qkv_max_rank) {
        return false;
    }

    // L dimension (second-to-last): must be 1, or preserve Q[-2]'s interval and be proven equal to Q[-2].
    const int64_t mask_l_axis = mask_rank - 2;
    const auto& mask_l = mask_ps[mask_l_axis];
    if (!dim_is_one(mask_l)) {
        const auto& q_l = q_ps[q_rank - 2];
        const auto qkv_l_interval = q_l.get_interval();
        if (broadcast_merge_interval(qkv_l_interval, mask_l.get_interval()) != qkv_l_interval) {
            return false;
        }
        if (!is_dim_independently_equal(mask_out, mask_l_axis, mask_l, qkv_l_interval, q_out, q_rank - 2, q_l)) {
            return false;
        }
    }

    // S dimension (last): must be 1, or preserve merge(K[-2], V[-2])'s interval and be proven equal to K[-2] or V[-2].
    const int64_t mask_s_axis = mask_rank - 1;
    const auto& mask_s = mask_ps[mask_s_axis];
    if (!dim_is_one(mask_s)) {
        const auto& k_s = k_ps[k_rank - 2];
        const auto& v_s = v_ps[v_rank - 2];
        const auto qkv_s_interval = k_s.get_interval() & v_s.get_interval();
        if (qkv_s_interval.empty() ||
            broadcast_merge_interval(qkv_s_interval, mask_s.get_interval()) != qkv_s_interval) {
            return false;
        }
        if (!is_dim_independently_equal(mask_out, mask_s_axis, mask_s, qkv_s_interval, k_out, k_rank - 2, k_s) &&
            !is_dim_independently_equal(mask_out, mask_s_axis, mask_s, qkv_s_interval, v_out, v_rank - 2, v_s)) {
            return false;
        }
    }

    // Batch/head dimensions (leading mask_rank - 2 dims, right-aligned to Q/K/V batch dims):
    // every non-1 mask batch dim must preserve the pre-mask Q/K/V batch interval and be proven
    // equal to the corresponding dimension of at least one of Q, K, or V.
    const int64_t mask_batch_rank = mask_rank - 2;
    for (int64_t offset = 0; offset < mask_batch_rank; ++offset) {
        const int64_t mask_axis = mask_batch_rank - 1 - offset;
        const auto& mask_dim = mask_ps[mask_axis];
        if (dim_is_one(mask_dim)) {
            continue;
        }

        const int64_t q_idx = (q_rank - 2) - 1 - offset;
        const int64_t k_idx = (k_rank - 2) - 1 - offset;
        const int64_t v_idx = (v_rank - 2) - 1 - offset;

        bool has_qkv_b = false;
        ov::Interval qkv_b_interval;
        auto accumulate_b = [&](const ov::PartialShape& ps, int64_t idx) {
            if (idx >= 0) {
                const auto& iv = ps[idx].get_interval();
                qkv_b_interval = has_qkv_b ? broadcast_merge_interval(qkv_b_interval, iv) : iv;
                has_qkv_b = true;
            }
        };
        accumulate_b(q_ps, q_idx);
        accumulate_b(k_ps, k_idx);
        accumulate_b(v_ps, v_idx);

        if (!has_qkv_b || qkv_b_interval.empty() ||
            broadcast_merge_interval(qkv_b_interval, mask_dim.get_interval()) != qkv_b_interval) {
            return false;
        }

        auto matches_at_offset = [&](const ov::Output<ov::Node>& cand_out, const ov::PartialShape& ps, int64_t idx) {
            return idx >= 0 &&
                   is_dim_independently_equal(mask_out, mask_axis, mask_dim, qkv_b_interval, cand_out, idx, ps[idx]);
        };
        if (!matches_at_offset(q_out, q_ps, q_idx) && !matches_at_offset(k_out, k_ps, k_idx) &&
            !matches_at_offset(v_out, v_ps, v_idx)) {
            return false;
        }
    }

    return true;
}

}  // namespace

EliminateNopSDPAMask::EliminateNopSDPAMask() {
    MATCHER_SCOPE(EliminateNopSDPAMask);

    const auto is_bool = pattern::type_matches(element::boolean);
    const auto is_supported_float =
        pattern::type_matches_any({element::f16, element::bf16, element::f32, element::f64});
    const auto is_valid_mask_rank = pattern::rank_equals(0) || pattern::rank_more_than(1);
    const auto is_non_empty_const = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto& ps = output.get_partial_shape();
            return ps.is_static() && ov::shape_size(ps.to_shape()) > 0;
        },
        "is_non_empty_const");
    const auto is_nop_const = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto constant = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
            return constant && is_nop_mask_constant(constant);
        },
        "is_nop_mask_constant");
    const auto broadcast_is_compatible = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto bcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(output.get_node_shared_ptr());
            return bcast && is_broadcast_compatible_with_source(*bcast);
        },
        "broadcast_is_compatible_with_source");
    const auto mask_shape_is_non_broadcasting = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            return is_mask_shape_non_broadcasting(*output.get_node());
        },
        "mask_shape_is_non_broadcasting");
    const auto preserves_output_type_without_mask = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto* node = output.get_node();
            const auto& out_et = output.get_element_type();
            return node->get_input_element_type(0) == out_et || node->get_input_element_type(1) == out_et ||
                   node->get_input_element_type(2) == out_et;
        },
        "preserves_output_type_without_mask");
    const auto mask_is_not_canonical_scalar = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto mask_out = output.get_node()->input_value(3);
            return !(ov::is_type<v0::Constant>(mask_out.get_node_shared_ptr()) &&
                     mask_out.get_element_type() == output.get_element_type() &&
                     mask_out.get_partial_shape() == PartialShape{});
        },
        "mask_is_not_canonical_scalar");

    auto q_m = pattern::any_input(pattern::rank_more_than(2));
    auto k_m = pattern::any_input(pattern::rank_more_than(2));
    auto v_m = pattern::any_input(pattern::rank_more_than(2));

    auto make_typed_mask = [&](const pattern::op::Predicate& et_pred) -> std::shared_ptr<Node> {
        auto const_m = pattern::wrap_type<v0::Constant>(et_pred && is_non_empty_const && is_nop_const);
        auto pre_convert = pattern::optional<v0::Convert>({const_m}, et_pred);
        auto bcast_2in = pattern::wrap_type<ov::op::util::BroadcastBase>({pre_convert, pattern::any_input()},
                                                                         broadcast_is_compatible);
        auto bcast_3in =
            pattern::wrap_type<ov::op::util::BroadcastBase>({pre_convert, pattern::any_input(), pattern::any_input()},
                                                            broadcast_is_compatible);
        auto bcast_or_src = pre_convert | bcast_2in | bcast_3in;
        auto post_convert = pattern::optional<v0::Convert>({bcast_or_src}, et_pred);
        return std::make_shared<pattern::op::Label>(element::dynamic,
                                                    PartialShape::dynamic(),
                                                    et_pred && is_valid_mask_rank,
                                                    OutputVector{post_convert});
    };

    auto mask_m = make_typed_mask(is_bool) | make_typed_mask(is_supported_float);

    auto sdpa_4_m = pattern::wrap_type<v13::ScaledDotProductAttention>(
        {q_m, k_m, v_m, mask_m},
        preserves_output_type_without_mask && mask_shape_is_non_broadcasting,
        {{"causal", false}});
    auto sdpa_5_m = pattern::wrap_type<v13::ScaledDotProductAttention>(
        {q_m, k_m, v_m, mask_m, pattern::any_input()},
        is_supported_float && mask_is_not_canonical_scalar && mask_shape_is_non_broadcasting,
        {{"causal", false}});
    auto sdpa_6_m = pattern::wrap_type<v13::ScaledDotProductAttention>(
        {q_m, k_m, v_m, mask_m, pattern::any_input(), pattern::any_input()},
        is_supported_float && mask_is_not_canonical_scalar && mask_shape_is_non_broadcasting,
        {{"causal", false}});
    auto sdpa_m = sdpa_4_m | sdpa_5_m | sdpa_6_m;

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(m.get_match_root());
        OPENVINO_ASSERT(sdpa, "EliminateNopSDPAMask: matched root is expected to be v13::ScaledDotProductAttention");

        if (transformation_callback(sdpa)) {
            return false;
        }

        if (sdpa->get_input_size() == 4) {
            auto new_sdpa = std::make_shared<v13::ScaledDotProductAttention>(sdpa->input_value(0),
                                                                             sdpa->input_value(1),
                                                                             sdpa->input_value(2),
                                                                             false);
            OPENVINO_ASSERT(new_sdpa->get_output_element_type(0) == sdpa->get_output_element_type(0),
                            "EliminateNopSDPAMask: 3-input SDPA output element type mismatch");
            new_sdpa->set_friendly_name(sdpa->get_friendly_name());
            ov::copy_runtime_info(sdpa, new_sdpa);
            ov::replace_node(sdpa, new_sdpa);
            return true;
        }

        auto zero_mask = v0::Constant::create(sdpa->get_output_element_type(0), Shape{}, {0});
        ov::copy_runtime_info(sdpa, zero_mask);
        sdpa->input(3).replace_source_output(zero_mask);
        sdpa->validate_and_infer_types();
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(sdpa_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass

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
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/util/broadcast_base.hpp"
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

// Verifies that removing or collapsing `attn_mask` to a scalar cannot change SDPA output shape
// inference or hide a runtime broadcast mismatch against Q, K, or V.
bool is_mask_shape_non_broadcasting(const ov::PartialShape& q_ps,
                                    const ov::PartialShape& k_ps,
                                    const ov::PartialShape& v_ps,
                                    const ov::PartialShape& mask_ps) {
    const int64_t mask_rank = mask_ps.rank().get_length();
    if (mask_rank == 0) {
        return true;
    }

    const int64_t q_rank = q_ps.rank().get_length();
    const int64_t k_rank = k_ps.rank().get_length();
    const int64_t v_rank = v_ps.rank().get_length();
    const int64_t qkv_max_rank = std::max({q_rank, k_rank, v_rank});
    if (mask_rank > qkv_max_rank) {
        return false;
    }

    // L dimension (second-to-last): must be 1 or provably equal to Q[-2].
    const auto& mask_l = mask_ps[mask_rank - 2];
    if (!dim_is_one(mask_l) && !ov::symbol::util::dims_are_equal(mask_l, q_ps[q_rank - 2])) {
        return false;
    }

    // S dimension (last): must be 1 or provably equal to K[-2] or V[-2].
    const auto& mask_s = mask_ps[mask_rank - 1];
    if (!dim_is_one(mask_s) && !ov::symbol::util::dims_are_equal(mask_s, k_ps[k_rank - 2]) &&
        !ov::symbol::util::dims_are_equal(mask_s, v_ps[v_rank - 2])) {
        return false;
    }

    // Batch/head dimensions (leading mask_rank - 2 dims, right-aligned to Q/K/V batch dims):
    // every non-1 mask batch dim must be carried by at least one of Q, K, or V.
    const int64_t mask_batch_rank = mask_rank - 2;
    for (int64_t offset = 0; offset < mask_batch_rank; ++offset) {
        const auto& mask_dim = mask_ps[mask_batch_rank - 1 - offset];
        if (dim_is_one(mask_dim)) {
            continue;
        }
        auto matches_at_offset = [&](const ov::PartialShape& ps, int64_t rank) {
            const int64_t idx = (rank - 2) - 1 - offset;
            return idx >= 0 && ov::symbol::util::dims_are_equal(ps[idx], mask_dim);
        };
        if (!matches_at_offset(q_ps, q_rank) && !matches_at_offset(k_ps, k_rank) && !matches_at_offset(v_ps, v_rank)) {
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
    const auto broadcast_is_compatible = pattern::op::Predicate(
        [](const Output<Node>& output) -> bool {
            const auto bcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(output.get_node_shared_ptr());
            return bcast && is_broadcast_compatible_with_source(*bcast);
        },
        "broadcast_is_compatible_with_source");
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

    auto make_typed_mask = [&](const pattern::op::Predicate& et_pred,
                               std::shared_ptr<Node>& out_const) -> std::shared_ptr<Node> {
        out_const = pattern::wrap_type<v0::Constant>(et_pred && is_non_empty_const);
        auto pre_convert = pattern::optional<v0::Convert>({out_const}, et_pred);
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

    std::shared_ptr<Node> bool_const_m;
    std::shared_ptr<Node> float_const_m;
    auto mask_m = make_typed_mask(is_bool, bool_const_m) | make_typed_mask(is_supported_float, float_const_m);

    auto sdpa_4_m = pattern::wrap_type<v13::ScaledDotProductAttention>({q_m, k_m, v_m, mask_m},
                                                                       preserves_output_type_without_mask,
                                                                       {{"causal", false}});
    auto sdpa_5_m =
        pattern::wrap_type<v13::ScaledDotProductAttention>({q_m, k_m, v_m, mask_m, pattern::any_input()},
                                                           is_supported_float && mask_is_not_canonical_scalar,
                                                           {{"causal", false}});
    auto sdpa_6_m = pattern::wrap_type<v13::ScaledDotProductAttention>(
        {q_m, k_m, v_m, mask_m, pattern::any_input(), pattern::any_input()},
        is_supported_float && mask_is_not_canonical_scalar,
        {{"causal", false}});
    auto sdpa_m = sdpa_4_m | sdpa_5_m | sdpa_6_m;

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(m.get_match_root());
        OPENVINO_ASSERT(sdpa, "EliminateNopSDPAMask: matched root is expected to be v13::ScaledDotProductAttention");

        if (transformation_callback(sdpa)) {
            return false;
        }

        if (!is_mask_shape_non_broadcasting(sdpa->get_input_partial_shape(0),
                                            sdpa->get_input_partial_shape(1),
                                            sdpa->get_input_partial_shape(2),
                                            sdpa->get_input_partial_shape(3))) {
            return false;
        }

        const auto const_it =
            pattern_map.count(bool_const_m) ? pattern_map.find(bool_const_m) : pattern_map.find(float_const_m);
        OPENVINO_ASSERT(const_it != pattern_map.end(), "EliminateNopSDPAMask: expected matched mask Constant");
        const auto mask_const = ov::as_type_ptr<v0::Constant>(const_it->second.get_node_shared_ptr());
        OPENVINO_ASSERT(mask_const, "EliminateNopSDPAMask: matched constant is expected to be v0::Constant");
        if (!is_nop_mask_constant(mask_const)) {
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

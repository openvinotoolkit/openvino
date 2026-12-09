// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/eliminate_nop_sdpa_mask.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/symbolic_transformations/utils.hpp"

namespace v0 = ov::op::v0;
namespace v13 = ov::op::v13;

namespace ov::pass {

namespace {

template <typename T>
bool is_all_zero_float(const v0::Constant& constant, size_t count) {
    const auto* data = constant.get_data_ptr<T>();
    if (!data) {
        return false;
    }
    auto is_zero = [](const T& val) {
        if constexpr (std::is_same_v<T, double>) {
            return val == 0.0;
        } else {
            return static_cast<float>(val) == 0.0f;
        }
    };
    if (!is_zero(data[0])) {
        return false;
    }
    if (constant.get_all_data_elements_bitwise_identical()) {
        return true;
    }
    return std::all_of(data + 1, data + count, is_zero);
}

bool is_all_true_bool(const v0::Constant& constant, size_t count) {
    const auto* data = constant.get_data_ptr<uint8_t>();
    if (!data || data[0] == 0) {
        return false;
    }
    if (constant.get_all_data_elements_bitwise_identical()) {
        return true;
    }
    return std::all_of(data + 1, data + count, [](uint8_t v) {
        return v != 0;
    });
}

bool is_nop_mask_constant(const v0::Constant& constant, const element::Type& mask_et) {
    const size_t count = ov::shape_size(constant.get_shape());
    if (count == 0) {
        return false;
    }
    const auto& const_et = constant.get_element_type();
    if (mask_et == element::boolean) {
        return const_et == element::boolean && is_all_true_bool(constant, count);
    }
    if (!mask_et.is_real() || !const_et.is_real()) {
        return false;
    }
    switch (const_et) {
    case element::f32:
        return is_all_zero_float<float>(constant, count);
    case element::f16:
        return is_all_zero_float<ov::float16>(constant, count);
    case element::bf16:
        return is_all_zero_float<ov::bfloat16>(constant, count);
    case element::f64:
        return is_all_zero_float<double>(constant, count);
    default:
        return false;
    }
}

bool dim_is_one(const ov::Dimension& dim) {
    return dim.is_static() && dim.get_length() == 1;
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
    if (mask_rank < 2) {
        return false;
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

    auto q_m = pattern::any_input(pattern::rank_more_than(2));
    auto k_m = pattern::any_input(pattern::rank_more_than(2));
    auto v_m = pattern::any_input(pattern::rank_more_than(2));

    auto const_m = pattern::wrap_const();
    auto pre_convert_m = pattern::optional<v0::Convert>({const_m});
    auto bcast_2in_m = pattern::wrap_type<ov::op::util::BroadcastBase>({pre_convert_m, pattern::any_input()});
    auto bcast_3in_m =
        pattern::wrap_type<ov::op::util::BroadcastBase>({pre_convert_m, pattern::any_input(), pattern::any_input()});
    auto bcast_or_const_m = pre_convert_m | bcast_2in_m | bcast_3in_m;
    auto post_convert_m = pattern::optional<v0::Convert>({bcast_or_const_m});

    auto sdpa_4_m =
        pattern::wrap_type<v13::ScaledDotProductAttention>({q_m, k_m, v_m, post_convert_m}, {{"causal", false}});
    auto sdpa_5_m =
        pattern::wrap_type<v13::ScaledDotProductAttention>({q_m, k_m, v_m, post_convert_m, pattern::any_input()},
                                                           {{"causal", false}});
    auto sdpa_6_m = pattern::wrap_type<v13::ScaledDotProductAttention>(
        {q_m, k_m, v_m, post_convert_m, pattern::any_input(), pattern::any_input()},
        {{"causal", false}});
    auto sdpa_m = sdpa_4_m | sdpa_5_m | sdpa_6_m;

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(m.get_match_root());
        OPENVINO_ASSERT(sdpa, "EliminateNopSDPAMask: matched root is expected to be v13::ScaledDotProductAttention");

        if (transformation_callback(sdpa)) {
            return false;
        }

        const auto mask_out = sdpa->input_value(3);
        const auto& mask_ps = mask_out.get_partial_shape();
        if (mask_ps.rank().is_dynamic()) {
            return false;
        }

        const auto& mask_et = mask_out.get_element_type();
        if (mask_et != element::boolean && !mask_et.is_real()) {
            return false;
        }

        if (pattern_map.count(pre_convert_m)) {
            const auto& pre_et = pattern_map.at(pre_convert_m).get_element_type();
            if (mask_et == element::boolean ? pre_et != element::boolean : !pre_et.is_real()) {
                return false;
            }
        }

        const size_t input_size = sdpa->get_input_size();
        const auto target_et = sdpa->get_output_element_type(0);
        if (input_size >= 5) {
            if (target_et.is_dynamic() || !target_et.is_real()) {
                return false;
            }
            // Already canonical scalar 0.0 constant of the matching floating-point type: keep pass idempotent.
            if (ov::is_type<v0::Constant>(mask_out.get_node_shared_ptr()) && mask_et == target_et &&
                mask_ps == PartialShape{}) {
                return false;
            }
        }

        if (!is_mask_shape_non_broadcasting(sdpa->get_input_partial_shape(0),
                                            sdpa->get_input_partial_shape(1),
                                            sdpa->get_input_partial_shape(2),
                                            mask_ps)) {
            return false;
        }

        const auto mask_const = ov::as_type_ptr<v0::Constant>(pattern_map.at(const_m).get_node_shared_ptr());
        OPENVINO_ASSERT(mask_const, "EliminateNopSDPAMask: matched constant is expected to be v0::Constant");
        if (!is_nop_mask_constant(*mask_const, mask_et)) {
            return false;
        }

        if (input_size == 4) {
            auto new_sdpa = std::make_shared<v13::ScaledDotProductAttention>(sdpa->input_value(0),
                                                                             sdpa->input_value(1),
                                                                             sdpa->input_value(2),
                                                                             false);
            new_sdpa->set_friendly_name(sdpa->get_friendly_name());
            ov::copy_runtime_info(sdpa, new_sdpa);
            ov::replace_node(sdpa, new_sdpa);
            return true;
        }

        auto zero_mask = v0::Constant::create(target_et, Shape{}, {0});
        ov::copy_runtime_info(sdpa, zero_mask);
        sdpa->input(3).replace_source_output(zero_mask);
        sdpa->validate_and_infer_types();
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(sdpa_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass

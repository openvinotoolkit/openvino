// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/rms_fusion.hpp"

#include <algorithm>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace op_util = ov::op::util;

namespace ov::pass {

namespace {

bool is_valid_last_axis_denom(const ov::PartialShape& x_shape,
                              const ov::PartialShape& denom_shape,
                              bool keep_dims,
                              const std::shared_ptr<ov::Node>& reshape_node) {
    if (x_shape.rank().is_dynamic()) {
        return keep_dims && !reshape_node;
    }

    const auto rank = static_cast<size_t>(x_shape.rank().get_length());
    if (rank == 0 || denom_shape.rank().is_dynamic()) {
        return false;
    }

    // Right-align the denominator against x (NumPy broadcast rules) and require the trailing
    // (normalized) dimension to be 1 so row-wise normalization is preserved.
    if (denom_shape.size() > rank) {
        return false;
    }

    const size_t align = rank - denom_shape.size();
    auto aligned_denom_dim = [&](size_t idx) -> ov::Dimension {
        return idx < align ? ov::Dimension(1) : denom_shape[idx - align];
    };

    const auto trailing_dim = aligned_denom_dim(rank - 1);
    if (!trailing_dim.is_static() || trailing_dim.get_length() != 1) {
        return false;
    }

    if (!reshape_node && keep_dims && align == 0) {
        return true;
    }

    // Verify right-aligned leading dimensions [0 .. rank - 2] match x_shape[0 .. rank - 2]
    // so lower-rank denominators or Reshape only preserve/restore the reduced trailing
    // singleton dimension without broadcasting, reordering, splitting, or merging outer axes.
    const auto reshape = ov::as_type_ptr<v1::Reshape>(reshape_node);
    const auto reshape_in_shape = reshape ? reshape->get_input_partial_shape(0) : ov::PartialShape{};
    const auto reshape_out_shape = reshape ? reshape->get_output_partial_shape(0) : ov::PartialShape{};
    const auto reshape_pattern =
        reshape ? ov::as_type_ptr<v0::Constant>(reshape->get_input_node_shared_ptr(1)) : nullptr;
    std::vector<int64_t> pattern_vals;
    const bool has_special_zero_pattern = align == 0 && reshape && reshape->get_special_zero() &&
                                          reshape_pattern != nullptr && reshape_in_shape.rank().is_static() &&
                                          reshape_in_shape.size() == (keep_dims ? rank : rank - 1) &&
                                          reshape_out_shape.rank().is_static() && reshape_out_shape.size() == rank &&
                                          ov::shape_size(reshape_pattern->get_shape()) == rank;
    if (has_special_zero_pattern) {
        pattern_vals = reshape_pattern->cast_vector<int64_t>();
    }

    size_t unmatched_dynamic_dims = 0;
    bool all_other_leading_dims_positive = true;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const auto& x_dim = x_shape[i];
        const auto denom_dim = aligned_denom_dim(i);

        if (x_dim.is_static() && denom_dim.is_static()) {
            if (x_dim != denom_dim) {
                return false;
            }
            if (x_dim.get_length() <= 0) {
                all_other_leading_dims_positive = false;
            }
            continue;
        }

        const bool copied_by_special_zero = has_special_zero_pattern && pattern_vals[i] == 0;
        if (copied_by_special_zero || ov::symbol::are_equal(x_dim.get_symbol(), denom_dim.get_symbol())) {
            all_other_leading_dims_positive = false;
            continue;
        }

        if (!x_dim.compatible(denom_dim)) {
            return false;
        }
        ++unmatched_dynamic_dims;
    }

    return unmatched_dynamic_dims == 0 || (unmatched_dynamic_dims == 1 && all_other_leading_dims_positive);
}

}  // namespace

RMSFusionMatcher::RMSFusionMatcher(bool force_tail_convert, bool enable_without_gamma, bool enable_feature_axis)
    : RMSFusionMatcher(force_tail_convert, enable_without_gamma, enable_feature_axis, false) {}

RMSFusionMatcher::RMSFusionMatcher(bool force_tail_convert,
                                   bool enable_without_gamma,
                                   bool enable_feature_axis,
                                   bool restrict_last_axis_gamma) {
    // Detect RMS decomposition pattern
    //  x * 1/Sqrt(ReduceMean(x^2,axes)+eps) * gamma
    auto x = pattern::any_input();

    // x^2
    auto const_power = pattern::wrap_type<v0::Constant>(pattern::value_matches("2"));
    auto const_power_convert = pattern::optional<v0::Convert>(const_power);
    auto power = pattern::wrap_type<v1::Power>({x, const_power_convert});

    // x^2 via Multiply(x, x) — used by TFLite RMS norm decomposition
    auto mul_square = pattern::wrap_type<v1::Multiply>({x, x});

    // Either Power(x, 2) or Multiply(x, x)
    auto square = std::make_shared<pattern::op::Or>(OutputVector{power, mul_square});

    // ReduceMean(x^2,axes)
    auto mean_axes = pattern::wrap_type<v0::Constant>([](const ov::Output<ov::Node>& output) {
        auto const_node = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
        if (!const_node) {
            return false;
        }
        const auto& axes_shape = const_node->get_output_shape(0);
        const auto num_elems = ov::shape_size(axes_shape);
        // RMS fusion is only valid when ReduceMean has exactly one axis.
        return num_elems == 1;
    });
    auto mean = pattern::wrap_type<v1::ReduceMean>({square, mean_axes});

    // ReduceMean(x^2,axes)+eps
    auto eps = pattern::wrap_type<v0::Constant>();
    auto eps_convert = pattern::optional<v0::Convert>(eps);
    auto add_eps = pattern::wrap_type<v1::Add>({mean, eps_convert});

    // Optional Reshape between add_eps and sqrt/rsqrt (e.g., TFLite decomposition with keepdims=false)
    auto add_eps_opt_reshape = pattern::optional<v1::Reshape>({add_eps, pattern::any_input()});

    // Sqrt(ReduceMean(x^2,axes)+eps)
    auto sqrt = pattern::wrap_type<v0::Sqrt>({add_eps_opt_reshape});

    // 1/Sqrt(ReduceMean(x^2,axes)+eps)
    auto const_pow = pattern::wrap_type<v0::Constant>(pattern::value_matches("-1"));
    auto const_pow_convert = pattern::optional<v0::Convert>(const_pow);
    auto pow = pattern::wrap_type<v1::Power>({sqrt, const_pow_convert});

    auto const_div = pattern::wrap_type<v0::Constant>(pattern::value_matches("1"));
    auto const_div_convert = pattern::optional<v0::Convert>(const_div);
    auto div = pattern::wrap_type<v1::Divide>({const_div_convert, sqrt});

    // Power(ReduceMean(x^2,axes)+eps, -0.5) — direct rsqrt without Sqrt node
    auto const_neg_half = pattern::wrap_type<v0::Constant>(pattern::value_matches("-0.5"));
    auto const_neg_half_convert = pattern::optional<v0::Convert>(const_neg_half);
    auto pow_direct = pattern::wrap_type<v1::Power>({add_eps_opt_reshape, const_neg_half_convert});

    std::shared_ptr<pattern::op::Or> div_or_pow = std::make_shared<pattern::op::Or>(OutputVector{div, pow, pow_direct});

    // x * 1/Sqrt(ReduceMean(x^2,axes)+eps)
    auto mul1 = pattern::wrap_type<v1::Multiply>({x, div_or_pow});

    // x / Sqrt(ReduceMean(x^2,axes)+eps)
    auto div_x = pattern::wrap_type<v1::Divide>({x, sqrt});
    auto mul_or_div = std::make_shared<pattern::op::Or>(OutputVector{mul1, div_x});

    // x * 1/Sqrt(ReduceMean(x^2,axes)+eps) * gamma (gamma is constant)
    auto gamma = pattern::wrap_type<v0::Constant>();
    auto gamma_convert = pattern::optional<v0::Convert>(gamma);

    std::shared_ptr<ov::Node> rms_mul;
    if (enable_without_gamma) {
        // When enable_without_gamma is true, the trailing gamma Multiply is optional:
        // - If present (gamma is Constant): fuse gamma into RMS
        // - If absent: create RMS without gamma (e.g., Gemma v_norm, LTX-Video)
        // Requires BackwardGraphRewrite to ensure gamma Multiply is visited first.
        rms_mul = pattern::optional<v1::Multiply>({mul_or_div, gamma_convert});
    } else {
        rms_mul = pattern::wrap_type<v1::Multiply>({gamma_convert, mul_or_div});
    }

    std::shared_ptr<ov::Node> comp = rms_mul;
    if (force_tail_convert) {
        // compress RMS result
        comp = pattern::wrap_type<v0::Convert>({rms_mul});
    }

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto node = m.get_match_root();
        if (transformation_callback(node)) {
            return false;
        }

        const auto& x_output = pattern_map.at(x);

        auto const_eps_node = ov::as_type_ptr<v0::Constant>(pattern_map.at(eps).get_node_shared_ptr());
        float eps_value;
        if (!op_util::get_single_value(const_eps_node, eps_value)) {
            return false;
        }

        auto mul_or_div_node = pattern_map.at(mul_or_div).get_node_shared_ptr();
        bool elementwise_affine = pattern_map.count(rms_mul);

        std::shared_ptr<ov::Node> gamma_node;
        if (elementwise_affine) {
            gamma_node = pattern_map.at(gamma).get_node_shared_ptr();
            if (pattern_map.count(gamma_convert)) {
                gamma_node = pattern_map.at(gamma_convert).get_node_shared_ptr();
            }
        }

        const auto& mean_node = pattern_map.at(mean).get_node_shared_ptr();
        const auto reduce_mean = ov::as_type_ptr<v1::ReduceMean>(mean_node);
        const bool keep_dims = reduce_mean->get_keep_dims();
        std::shared_ptr<ov::Node> reshape_node;
        if (pattern_map.count(add_eps_opt_reshape) != 0U) {
            reshape_node = pattern_map.at(add_eps_opt_reshape).get_node_shared_ptr();
        }
        const auto& denom_output = pattern_map.count(div_x) != 0U ? pattern_map.at(sqrt) : pattern_map.at(div_or_pow);
        const auto& denom_shape = denom_output.get_partial_shape();
        const auto& x_shape = x_output.get_partial_shape();
        const auto& axes = pattern_map.at(mean_axes).get_node_shared_ptr();
        auto axes_constant = ov::as_type_ptr<v0::Constant>(axes);
        auto axes_val = axes_constant->cast_vector<int64_t>();
        int64_t rms_axis = -1;
        const auto input_rank = mean_node->get_input_partial_shape(0).rank();
        if (x_shape.rank() != input_rank) {
            return false;
        }
        if (input_rank.is_dynamic()) {
            if (axes_val[0] != -1 || !is_valid_last_axis_denom(x_shape, denom_shape, keep_dims, reshape_node)) {
                return false;
            }
        } else {
            const auto rank = input_rank.get_length();
            if (axes_val[0] < -rank || axes_val[0] >= rank) {
                return false;
            }

            const auto normalized_axis = ov::util::normalize_axis(axes_val[0], rank);
            const bool is_last_axis = normalized_axis == static_cast<size_t>(rank - 1);
            const bool is_feature_axis = enable_feature_axis && normalized_axis == 1 && (rank == 4 || rank == 5);
            if (!is_last_axis && !is_feature_axis) {
                return false;
            }
            if (is_feature_axis) {
                if (!keep_dims || reshape_node || denom_shape.rank().is_dynamic() ||
                    denom_shape.size() != static_cast<size_t>(rank) || denom_shape[normalized_axis] != 1) {
                    return false;
                }

                if (elementwise_affine) {
                    const auto gamma_shape = pattern_map.at(gamma).get_shape();
                    if (ov::shape_size(gamma_shape) != 1) {
                        if (gamma_shape.size() > static_cast<size_t>(rank)) {
                            return false;
                        }

                        const auto rank_offset = static_cast<size_t>(rank) - gamma_shape.size();
                        for (size_t i = 0; i < gamma_shape.size(); ++i) {
                            if (i + rank_offset != normalized_axis && gamma_shape[i] != 1) {
                                return false;
                            }
                        }
                    }
                }
                rms_axis = 1;
            } else if (!is_valid_last_axis_denom(x_shape, denom_shape, keep_dims, reshape_node)) {
                return false;
            }
        }

        if (restrict_last_axis_gamma && rms_axis == -1 && elementwise_affine) {
            const auto& gamma_shape = pattern_map.at(gamma).get_shape();
            if ((input_rank.is_static() && gamma_shape.size() > static_cast<size_t>(input_rank.get_length())) ||
                (!gamma_shape.empty() && std::any_of(gamma_shape.begin(), gamma_shape.end() - 1, [](size_t dim) {
                    return dim != 1;
                }))) {
                // Leave the broadcast Multiply intact; the backward rewrite can still fuse its RMS input.
                return false;
            }
        }

        // ov::op::internal::RMS preserves the shape of its data input x. Reject fusion when the
        // replaced output expands x's shape (e.g., gamma broadcasts the normalized axis or raises
        // rank) so BackwardGraphRewrite can still fuse the inner gamma-less RMS while leaving the
        // broadcasting Multiply outside.
        const auto& replaced_node = elementwise_affine ? m.get_match_root() : mul_or_div_node;
        if (replaced_node->get_output_partial_shape(0) != x_shape) {
            return false;
        }

        auto output_type = replaced_node->get_output_element_type(0);
        std::shared_ptr<ov::op::internal::RMS> rms =
            elementwise_affine
                ? std::make_shared<ov::op::internal::RMS>(x_output, gamma_node, eps_value, output_type, rms_axis)
                : std::make_shared<ov::op::internal::RMS>(x_output, eps_value, output_type, rms_axis);
        rms->set_friendly_name(replaced_node->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), rms);
        ov::replace_node(replaced_node, rms);

        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(comp, "RMSFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::pass

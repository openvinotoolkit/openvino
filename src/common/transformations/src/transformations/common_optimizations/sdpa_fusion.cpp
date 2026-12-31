// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/sdpa_fusion.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"
#include "transformations/utils/utils.hpp"

using ov::pass::pattern::any_input;
using ov::pass::pattern::consumers_count;
using ov::pass::pattern::Matcher;
using ov::pass::pattern::rank_equals;
using ov::pass::pattern::wrap_type;
using ov::pass::pattern::wrap_type_strict_index;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;
namespace op_util = ov::op::util;
namespace {

std::vector<size_t> get_order(const ov::pass::pattern::PatternSymbolValue& any_layout_sym,
                              const std::vector<ov::pass::pattern::PatternSymbolValue>& to_find) {
    std::vector<size_t> order;
    const auto& layout = any_layout_sym.g();

    // the ranks have to be equal
    if (layout.size() != to_find.size()) {
        return {};
    }

    std::set<size_t> already_matched;

    for (const auto& target_sym : to_find) {
        bool found = false;
        for (size_t i = 0; i < layout.size(); ++i) {
            if (layout[i] == target_sym && already_matched.find(i) == already_matched.end()) {
                already_matched.insert(i);
                order.push_back(i);
                found = true;
                ++i;
                break;
            }
        }
        if (!found) {
            return {};  // not all symbols present
        }
    }
    return order;
}

ov::pass::pattern::op::Predicate check_layout(const std::string& layout) {
    return ov::pass::pattern::op::Predicate(
        [=](ov::pass::pattern::PatternSymbolMap& sm, const ov::Output<ov::Node>& output) -> bool {
            if (!sm.count("D") || !sm.count("S_kv") || !sm.count("Batches") || !sm.count("AnyLayout")) {
                return false;
            }

            // checks that AnyLayout contains everything from Batches, S_kv and D and returns order
            auto symbols_to_find = sm.at("Batches").g();
            auto d_sym = sm.at("D");
            auto s_kv_sym = sm.at("S_kv");
            symbols_to_find.push_back(s_kv_sym);
            symbols_to_find.push_back(d_sym);

            auto any_layout_sym = sm.at("AnyLayout");
            auto order = get_order(any_layout_sym, symbols_to_find);

            return !order.empty();
        });
};

// Returns true if `reshape` yields its current output shape for an input of `src_shape` as well. Unless the target
// shape copies input dims by position (0 entries with special_zero), a static output shape depends only on the input
// element count, so it is enough that `src_shape` has the same element count.
bool reshape_restores_shape(const v1::Reshape& reshape, const ov::PartialShape& src_shape) {
    const auto& out_shape = reshape.get_output_partial_shape(0);
    if (src_shape.is_dynamic() || out_shape.is_dynamic() ||
        ov::shape_size(src_shape.to_shape()) != ov::shape_size(out_shape.to_shape())) {
        return false;
    }
    if (!reshape.get_special_zero()) {
        return true;
    }
    const auto target = ov::util::get_constant_from_source(reshape.input_value(1));
    if (!target) {
        return false;
    }
    const auto target_dims = target->cast_vector<int64_t>();
    return std::none_of(target_dims.begin(), target_dims.end(), [](int64_t dim) {
        return dim == 0;
    });
}

// Returns true if slicing an axis of size `dim` keeps the whole axis: it starts at 0 with step 1 and stops at or beyond
// the end of the axis (masked bounds are ignored). INT32_MAX and above are the usual "to the end" values of frameworks.
bool slice_keeps_whole_axis(const ov::Dimension& dim,
                            int64_t start,
                            int64_t stop,
                            int64_t step,
                            bool start_masked,
                            bool stop_masked) {
    if (step != 1 || (!start_masked && start != 0)) {
        return false;
    }
    return stop_masked || stop >= std::numeric_limits<int32_t>::max() || (dim.is_static() && stop >= dim.get_length());
}

std::shared_ptr<ov::Node> try_align_outputs(const std::shared_ptr<ov::Node>& src,
                                            const std::shared_ptr<ov::Node>& dst) {
    auto src_shape = src->get_output_partial_shape(0);
    auto dst_shape = dst->get_output_partial_shape(0);
    if (src_shape.compatible(dst_shape)) {
        return src;
    }

    // skip alignment if the only consumer is a Reshape that restores the original shape by itself
    auto dst_inputs = dst->get_output_target_inputs(0);
    if (dst_inputs.size() == 1) {
        const auto consumer_reshape = ov::as_type<v1::Reshape>(dst_inputs.begin()->get_node());
        if (consumer_reshape && reshape_restores_shape(*consumer_reshape, src_shape)) {
            return src;
        }
    }

    // if shapes are not compatible, we can try to insert an Unsqueeze/Squeeze to align them
    std::shared_ptr<ov::Node> reshape = nullptr;
    auto src_rank = src_shape.rank();
    auto dst_rank = dst_shape.rank();

    int64_t rank_diff = dst_rank.get_length() - src_rank.get_length();
    std::vector<int64_t> axes(std::abs(rank_diff));
    std::iota(axes.begin(), axes.end(), 0);
    auto axes_const = v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);

    if (rank_diff > 0) {
        for (auto axis : axes) {
            if (dst_shape[axis].is_dynamic() || dst_shape[axis] != 1) {
                return nullptr;
            }
        }
        reshape = std::make_shared<v0::Unsqueeze>(src, axes_const);
    } else if (rank_diff < 0) {
        for (auto axis : axes) {
            if (src_shape[axis].is_dynamic() || src_shape[axis] != 1) {
                return nullptr;
            }
        }
        reshape = std::make_shared<v0::Squeeze>(src, axes_const);
    }

    if (!reshape) {
        return nullptr;
    }

    // the leading 1s match, the remaining dims still have to
    if (!reshape->get_output_partial_shape(0).compatible(dst_shape)) {
        return nullptr;
    }

    reshape->set_friendly_name(src->get_friendly_name() + "/Reshape");
    ov::copy_runtime_info(src, {axes_const, reshape});

    return reshape;
}

}  // namespace

namespace ov::pass {

bool SDPAFusion::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(SDPAFusion);
    ov::pass::SymbolicOptimizations symbolic_optimizations(false, get_pass_config());
    auto symbolic_ctx_manager = symbolic_optimizations.get_manager();
    symbolic_ctx_manager->register_pass<ov::pass::SDPAFusionMatcher>();
    symbolic_ctx_manager->register_pass<ov::pass::SDPASplitAttentionFusionMatcher>();
    symbolic_ctx_manager->register_pass<ov::pass::SDPAFusionMatcherSinks>();
    symbolic_ctx_manager->register_pass<ov::pass::SDPAReshapeFusion>();
    return symbolic_optimizations.run_on_model(model);
}

SDPAReshapeFusion::SDPAReshapeFusion() {
    MATCHER_SCOPE(SDPAReshapeFusion);
    auto q = any_input(ov::pass::pattern::shape_matches("Batches..., S_q, D"));
    auto k = any_input(ov::pass::pattern::shape_matches("AnyLayout...") && ov::pass::pattern::rank_more_than(2));
    auto v = any_input(ov::pass::pattern::shape_matches("Batches..., S_kv, D") && check_layout("AnyLayout"));
    auto mask = any_input(ov::pass::pattern::has_static_rank());

    // these Reshape/Unsqueeze may already exist in the graph
    auto unsq_q = wrap_type<v1::Reshape, v0::Unsqueeze>({q, any_input()});
    auto unsq_k = wrap_type<v1::Reshape, v0::Unsqueeze>({k, any_input()});
    auto unsq_v = wrap_type<v1::Reshape, v0::Unsqueeze>({v, any_input()});

    // this Transpose may already exist in the graph
    auto opt_original_transpose_k = ov::pass::pattern::optional<v1::Transpose>({unsq_k, any_input()});

    // these Reshape/Unsqueeze may be inserted by SDPAFusionMatcher
    auto opt_unsq_q = ov::pass::pattern::optional<v1::Reshape, v0::Unsqueeze>({unsq_q, any_input()});
    auto opt_unsq_k = ov::pass::pattern::optional<v1::Reshape, v0::Unsqueeze>({opt_original_transpose_k, any_input()});
    auto opt_unsq_v = ov::pass::pattern::optional<v1::Reshape, v0::Unsqueeze>({unsq_v, any_input()});

    // this Transpose may be inserted by SDPAFusionMatcher
    auto opt_transpose_k = ov::pass::pattern::optional<v1::Transpose>({opt_unsq_k, any_input()},
                                                                      ov::pass::pattern::shape_matches("..., S_kv, D"));

    auto sdpa_pattern = wrap_type<v13::ScaledDotProductAttention>({
        opt_unsq_q,
        opt_transpose_k,
        opt_unsq_v,
        mask,
        any_input(),
    });

    auto opt_sdpa_reshape = ov::pass::pattern::optional<v1::Reshape, v0::Unsqueeze>({sdpa_pattern, any_input()});
    auto post_sdpa = wrap_type<v1::Reshape, v0::Unsqueeze>({opt_sdpa_reshape, any_input()},
                                                           ov::pass::pattern::shape_matches("Batches..., S_q, D"));

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();

        const auto& q_node = pm.at(q);
        auto k_node = pm.at(k);
        const auto& v_node = pm.at(v);
        const auto& mask_node = pm.at(mask);
        auto post_sdpa_node = pm.at(post_sdpa).get_node_shared_ptr();

        auto sdpa = ov::as_type_ptr<v13::ScaledDotProductAttention>(pm.at(sdpa_pattern).get_node_shared_ptr());
        if (!sdpa) {
            return false;
        }

        // The mask will be ignored if causal is true; otherwise, the mask rank should be less than or equal to the SDPA
        // input rank.
        if (!sdpa->get_causal() &&
            mask_node.get_partial_shape().rank().get_length() > q_node.get_partial_shape().rank().get_length()) {
            return false;
        }

        const auto& sm = m.get_symbols();

        auto symbols_to_find = sm.at("Batches").g();
        auto d_sym = sm.at("D");
        auto s_kv_sym = sm.at("S_kv");
        symbols_to_find.push_back(s_kv_sym);
        symbols_to_find.push_back(d_sym);

        auto any_layout_sym = sm.at("AnyLayout");

        // checks that AnyLayout contains everything from Batches, S_kv and D and returns order
        auto order = get_order(any_layout_sym, symbols_to_find);
        size_t idx = 0;
        auto is_ascending_order = std::all_of(order.begin(), order.end(), [&idx](size_t x) {
            return x == idx++;
        });
        if (pm.count(opt_transpose_k)) {
            auto transpose = pm.at(opt_transpose_k).get_node_shared_ptr();
            if (order.empty()) {
                k_node = transpose;
            } else {
                if (!is_ascending_order) {
                    auto transpose_order = v0::Constant::create(ov::element::i64, {order.size()}, order);
                    k_node = std::make_shared<v1::Transpose>(k_node, transpose_order);
                    ov::copy_runtime_info(m.get_matched_nodes(), {transpose_order, k_node.get_node_shared_ptr()});
                }
            }
        } else {
            if (!is_ascending_order) {
                auto shape_of_v = op_util::make_try_fold<v3::ShapeOf>(v_node);
                k_node = std::make_shared<v1::Reshape>(k_node, shape_of_v, false);
                ov::copy_runtime_info(m.get_matched_nodes(), {shape_of_v, k_node.get_node_shared_ptr()});
            }
        }

        auto new_sdpa_node = sdpa->clone_with_new_inputs(
            {q_node, k_node, v_node, sdpa->input(3).get_source_output(), sdpa->input(4).get_source_output()});

        new_sdpa_node->set_friendly_name(post_sdpa_node->get_friendly_name());
        ov::copy_runtime_info(post_sdpa_node, new_sdpa_node);
        ov::replace_node(post_sdpa_node, new_sdpa_node);

        return true;
    };

    auto m = std::make_shared<Matcher>(post_sdpa, "SDPAReshapeFusion");
    this->register_matcher(m, callback);
}

static std::shared_ptr<ov::Node> get_scale(std::shared_ptr<ov::Node> scale_pattern,
                                           element::Type default_scale_type,
                                           Matcher& matcher) {
    auto& pm = matcher.get_pattern_value_map();
    if (pm.count(scale_pattern)) {
        auto scale_node = pm.at(scale_pattern);

        // According to the spec, scale should be a scalar or 1D with 1 element
        const auto& pshape = scale_node.get_partial_shape();
        auto rank = pshape.rank();
        if (rank.is_dynamic()) {
            return nullptr;
        }

        if (pshape.is_static() && ov::shape_size(pshape.get_shape()) != 1) {
            return nullptr;
        } else {
            if (rank.get_length() > 1) {
                scale_node = op_util::make_try_fold<v1::Reshape>(scale_node,
                                                                 v0::Constant::create(ov::element::i64, {1}, {1}),
                                                                 false);
            }
            return scale_node.get_node_shared_ptr();
        }
    } else {
        return v0::Constant::create(default_scale_type, ov::Shape{}, {1.0});
    }
}

static std::shared_ptr<ov::Node> get_mask(std::shared_ptr<ov::Node> mask_pattern,
                                          std::shared_ptr<ov::Node> opt_mask_add,
                                          element::Type default_mask_type,
                                          bool mask_present,
                                          Matcher& matcher) {
    auto& pm = matcher.get_pattern_value_map();
    if (mask_present && pm.count(opt_mask_add)) {
        const auto& qk_out = pm.at(opt_mask_add);
        // Get shape of the first input
        const auto& qk_out_ps = qk_out.get_target_inputs().begin()->get_partial_shape();

        auto mask_node = pm.at(mask_pattern);
        auto mask_input_ps = mask_node.get_partial_shape();

        if (!qk_out_ps.rank().is_static() || !mask_input_ps.rank().is_static())
            return nullptr;
        if (qk_out_ps.size() > 4)
            return nullptr;
        // mask should be broadcastable to qk shape
        // Create temporary copy for broadcast_merge_into as it modifies the first argument
        auto qk_out_ps_temp = qk_out_ps;
        if (!ov::PartialShape::broadcast_merge_into(qk_out_ps_temp, mask_input_ps, ov::op::AutoBroadcastType::NUMPY))
            return nullptr;

        if (mask_input_ps.size() < 2) {
            // OpenVINO SDPA specification requires the attention mask to have rank >= 2.
            auto diff = 2 - mask_input_ps.size();
            std::vector<int64_t> axes(diff);
            std::iota(axes.begin(), axes.end(), 0);
            auto axes_const = v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
            auto mask_unsqueeze = std::make_shared<v0::Unsqueeze>(mask_node, axes_const);
            mask_unsqueeze->set_friendly_name(mask_node.get_node_shared_ptr()->get_friendly_name() + "/Squeeze");
            ov::copy_runtime_info(matcher.get_matched_nodes(), mask_unsqueeze);
            mask_node = mask_unsqueeze;
        } else {
            std::vector<int64_t> axes;
            // -2 because OpenVINO SDPA specification requires the attention mask to have rank >= 2.
            for (size_t i = 0; i < (mask_input_ps.size() - 2); ++i) {
                if (mask_input_ps[i].is_static() && mask_input_ps[i].get_length() == 1) {
                    axes.push_back(i);
                } else {
                    break;
                }
            }
            if (!axes.empty()) {
                auto axes_const = v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
                auto mask_squeeze = std::make_shared<v0::Squeeze>(mask_node, axes_const);
                mask_squeeze->set_friendly_name(mask_node.get_node_shared_ptr()->get_friendly_name() + "/Squeeze");
                ov::copy_runtime_info(matcher.get_matched_nodes(), mask_squeeze);
                mask_node = mask_squeeze;
            }
        }
        return mask_node.get_node_shared_ptr();
    } else {
        return v0::Constant::create(default_mask_type, ov::Shape{}, {0});
    }
}

static ov::OutputVector get_qkv(ov::OutputVector qkv,
                                Output<ov::Node> mask_node,
                                element::Type default_mask_type,
                                bool matmul_transposes_k,
                                Matcher& matcher) {
    // 3 is the min supported rank according to the SDPA spec
    int64_t supported_rank = std::max(mask_node.get_partial_shape().rank().get_length(), static_cast<int64_t>(3));
    for (size_t i = 0; i < qkv.size(); ++i) {
        const auto& pshape = qkv[i].get_partial_shape();
        if (pshape.rank().is_dynamic())
            return {};
        // align all inputs
        supported_rank = std::max(static_cast<int64_t>(pshape.size()), supported_rank);
    }

    for (size_t i = 0; i < qkv.size(); ++i) {
        auto pshape = qkv[i].get_partial_shape();
        int64_t diff = supported_rank - static_cast<int64_t>(pshape.size());
        if (diff > 0) {
            std::vector<size_t> axes(diff, 0);
            std::iota(axes.begin(), axes.end(), 0);
            auto axes_node = v0::Constant::create(ov::element::i64, ov::Shape{static_cast<size_t>(diff)}, axes);
            auto reshape = std::make_shared<v0::Unsqueeze>(qkv[i], axes_node);
            qkv[i] = reshape;
            ov::copy_runtime_info(matcher.get_matched_nodes(), {reshape, axes_node});
        }

        if (i == 1 && !matmul_transposes_k) {
            // Transpose k
            pshape = qkv[i].get_partial_shape();
            std::vector<int> axes_values(pshape.size());
            std::iota(axes_values.begin(), axes_values.end(), 0);
            std::swap(axes_values[axes_values.size() - 1], axes_values[axes_values.size() - 2]);
            auto axes = v0::Constant::create(ov::element::i64, {axes_values.size()}, axes_values);
            qkv[i] = std::make_shared<v1::Transpose>(qkv[i], axes);
            ov::copy_runtime_info(matcher.get_matched_nodes(), {axes, qkv[i].get_node_shared_ptr()});
        }
    }
    return qkv;
}

SDPAFusionMatcher::SDPAFusionMatcher() {
    MATCHER_SCOPE(SDPAFusionMatcher);
    /*
     * Corner Case: Dynamic Mask and Attention Scores
     * When the mask and the attention scores (after MatMul) have [..., -1, -1] shapes,
     * we cannot automatically determine symbols and propogate them.
     * To support pattern matching and avoid false negatives, we treat such cases as if these axes are
     * equal—binding their symbolic names together in the symbol engine accroding to the SDPA specification.
     */
    auto corner_case_check = [](const Output<Node>& out) {
        auto add = out.get_node_shared_ptr();
        auto in0_pshape = add->input(0).get_partial_shape();
        auto out_pshape = add->output(0).get_partial_shape();

        auto corner_case = in0_pshape.rank().get_length() > 1 && out_pshape.rank().get_length() > 1 &&
                           in0_pshape[-1].is_dynamic() && in0_pshape[-2].is_dynamic() && out_pshape[-1].is_dynamic() &&
                           out_pshape[-2].is_dynamic();

        if (corner_case) {
            ov::symbol::set_equal(in0_pshape[-1].get_symbol(), out_pshape[-1].get_symbol());
            ov::symbol::set_equal(in0_pshape[-2].get_symbol(), out_pshape[-2].get_symbol());
        }
        return true;
    };

    auto q =
        any_input(ov::pass::pattern::shape_matches("..., H, S_q, E") || ov::pass::pattern::shape_matches("S_q, E"));
    auto k =
        any_input(ov::pass::pattern::shape_matches("..., H, S_kv, E") || ov::pass::pattern::shape_matches("S_kv, E"));
    auto kT =
        any_input(ov::pass::pattern::shape_matches("..., H, E, S_kv") || ov::pass::pattern::shape_matches("E, S_kv"));
    auto v =
        any_input(ov::pass::pattern::shape_matches("..., H, S_kv, Ev") || ov::pass::pattern::shape_matches("S_kv, Ev"));

    auto attn_scale = any_input();

    auto opt_k_scale = ov::pass::pattern::optional<v1::Multiply>({k, attn_scale});
    auto opt_kT_scale = ov::pass::pattern::optional<v1::Multiply>({kT, attn_scale});

    auto qk_pred =
        (ov::pass::pattern::shape_matches("..., H, S_q, S_kv") || ov::pass::pattern::shape_matches("S_q, S_kv")) &&
        consumers_count(1);
    auto qk = wrap_type<v0::MatMul>({q, opt_kT_scale}, qk_pred, {{"transpose_a", false}, {"transpose_b", false}});
    auto qk_transpose_b =
        wrap_type<v0::MatMul>({q, opt_k_scale}, qk_pred, {{"transpose_a", false}, {"transpose_b", true}});
    auto qk_alternatives = qk | qk_transpose_b;

    // Optional unsqueeze that is converted to Reshape
    auto unsqueeze_axis = wrap_type<v0::Constant>();
    auto qk_opt_unsqueeze = ov::pass::pattern::optional<v1::Reshape>({qk_alternatives, unsqueeze_axis});

    auto qk_scaled = wrap_type<v1::Multiply>({qk_opt_unsqueeze, attn_scale});
    auto qk_opt_scaled = qk_scaled | qk_opt_unsqueeze;

    // Optional nodes:
    // 1. Mask add, there are patterns where before or/and after mask add buffer is reshaped
    // 2. Reshape before adding mask
    // 3. Mask add
    // 4. Reshape after adding mask
    auto mask = any_input(ov::pass::pattern::has_static_rank());
    auto qk_opt_scaled_pre_mask_opt_reshaped = ov::pass::pattern::optional<v1::Reshape>({qk_opt_scaled, any_input()});

    auto add_pred = consumers_count(1) && corner_case_check;
    auto qk_opt_scaled_opt_mask_added =
        ov::pass::pattern::optional<v1::Add>({qk_opt_scaled_pre_mask_opt_reshaped, mask}, add_pred);
    auto qk_post_mask_opt_reshaped =
        ov::pass::pattern::optional<v1::Reshape>({qk_opt_scaled_opt_mask_added, any_input()});

    // Softmax axis can be:
    // Pattern 1: axis = -1 (last axis)
    // Pattern 2: axis = rank size - 1 (also means last axis for static rank inputs)
    auto axis_predicate = ([](const ov::Output<ov::Node>& node) {
        auto softmax = std::dynamic_pointer_cast<v8::Softmax>(node.get_node_shared_ptr());
        if (!softmax)
            return false;
        auto input_rank = node.get_partial_shape().rank();
        if (input_rank.is_dynamic())
            return false;
        auto axis = ov::util::try_normalize_axis(softmax->get_axis(), input_rank, *softmax);
        return static_cast<size_t>(input_rank.get_length() - 1) == axis;
    });
    auto softmax_pred =
        consumers_count(1) && axis_predicate &&
        (ov::pass::pattern::shape_matches("..., H, S_q, S_kv") || ov::pass::pattern::shape_matches("S_q, S_kv"));
    auto softmax = wrap_type<v8::Softmax>({qk_post_mask_opt_reshaped}, softmax_pred);
    auto softmax_opt_reshaped = ov::pass::pattern::optional<v1::Reshape>({softmax, any_input()});

    auto qkv_shape = ov::pass::pattern::shape_matches("..., H, S_q, Ev") || ov::pass::pattern::shape_matches("S_q, Ev");
    auto qkv =
        wrap_type<v0::MatMul>({softmax_opt_reshaped, v}, qkv_shape, {{"transpose_a", false}, {"transpose_b", false}});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        // 2 scales detected
        if (pm.count(qk_scaled) && (pm.count(opt_k_scale) || pm.count(opt_kT_scale)))
            return false;

        bool mask_present = pm.count(mask);
        bool matmul_transposes_k = pm.count(qk_transpose_b);

        const auto& q_node = pm.at(q);
        auto k_node = pm.count(k) ? pm.at(k) : pm.at(kT);
        const auto& v_node = pm.at(v);

        if (mask_present && pm.at(mask).get_partial_shape().size() > 4)
            return false;

        auto T = q_node.get_element_type();
        std::shared_ptr<ov::Node> scale_node;
        if (!(scale_node = get_scale(attn_scale, T, m)))
            return false;

        std::shared_ptr<ov::Node> mask_input;
        if (!(mask_input = get_mask(mask, qk_opt_scaled_opt_mask_added, T, mask_present, m)))
            return false;

        ov::OutputVector qkv = get_qkv({q_node, k_node, v_node}, mask_input, T, matmul_transposes_k, m);
        if (qkv.size() == 0)
            return false;

        std::shared_ptr<ov::Node> sdpa =
            std::make_shared<v13::ScaledDotProductAttention>(qkv[0], qkv[1], qkv[2], mask_input, scale_node, false);
        sdpa->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), sdpa);

        // Align output shapes by inserting Squeeze/Unsqueeze nodes as needed when the fused SDPA output rank
        // differs from the original output rank.

        const auto aligned_output = try_align_outputs(sdpa, m.get_match_root());
        if (!aligned_output) {
            return false;
        }

        ov::replace_node(m.get_match_root(), aligned_output);

        return true;
    };

    auto m = std::make_shared<Matcher>(qkv, "SDPAFusionMatcher");
    this->register_matcher(m, callback);
}

SDPAFusionMatcherSinks::SDPAFusionMatcherSinks() {
    MATCHER_SCOPE(SDPAFusionMatcherSinks);
    auto v = any_input(rank_equals(4));
    auto k = any_input(rank_equals(4));
    auto q = any_input(rank_equals(4));

    auto qk_transpose_b =
        wrap_type<v0::MatMul>({q, k}, consumers_count(1), {{"transpose_a", false}, {"transpose_b", true}});

    auto attn_scale = any_input();
    auto opt_qk_scaled = ov::pass::pattern::optional<v1::Multiply>({qk_transpose_b, attn_scale});

    auto mask = any_input(ov::pass::pattern::has_static_rank());
    auto add_pred = consumers_count(1);
    auto opt_mask_add = ov::pass::pattern::optional<v1::Add>({opt_qk_scaled, mask}, add_pred);

    // The sinks column is appended to the last axis of the scores, the scores are normalized over that axis and
    // the column is sliced off again (the slice keeps the scores from the first element with step 1), so all of these
    // ops have to work on the last axis only.
    auto is_last_axis = [](int64_t axis, const ov::Rank& rank, const ov::Node& node) {
        return rank.is_static() &&
               ov::util::try_normalize_axis(axis, rank, node) == static_cast<size_t>(rank.get_length() - 1);
    };
    auto concat_last_axis = [=](const ov::Output<ov::Node>& output) {
        const auto concat = ov::as_type<v0::Concat>(output.get_node());
        return concat && is_last_axis(concat->get_axis(), output.get_partial_shape().rank(), *concat);
    };
    auto reduce_last_axis = [=](const ov::Output<ov::Node>& output) {
        const auto reduce = ov::as_type<v1::ReduceMax>(output.get_node());
        if (!reduce || !reduce->reduction_axes_constant()) {
            return false;
        }
        const auto rank = reduce->get_input_partial_shape(0).rank();
        const auto axes = reduce->get_reduction_axes();
        return axes.size() == 1 && is_last_axis(static_cast<int64_t>(*axes.begin()), rank, *reduce);
    };
    auto slice_last_axis = [](const ov::Output<ov::Node>& output) {
        const auto& slice = *output.get_node();
        const auto& shape = slice.get_input_partial_shape(0);
        const auto start = ov::util::get_constant_from_source(slice.input_value(1));
        const auto stop = ov::util::get_constant_from_source(slice.input_value(2));
        const auto step = ov::util::get_constant_from_source(slice.input_value(3));
        const auto axes = ov::util::get_constant_from_source(slice.input_value(4));
        if (shape.rank().is_dynamic() || !start || !stop || !step || !axes) {
            return false;
        }
        const auto start_values = start->cast_vector<int64_t>();
        const auto stop_values = stop->cast_vector<int64_t>();
        const auto step_values = step->cast_vector<int64_t>();
        const auto axes_values = axes->cast_vector<int64_t>();
        const auto last = shape.size() - 1;
        for (size_t i = 0; i < axes_values.size(); ++i) {
            const auto axis = ov::util::try_normalize_axis(axes_values[i], shape.rank(), slice);
            const bool expected_bounds = axis == last ? start_values[i] == 0 && step_values[i] == 1
                                                      : slice_keeps_whole_axis(shape[axis],
                                                                               start_values[i],
                                                                               stop_values[i],
                                                                               step_values[i],
                                                                               false,
                                                                               false);
            if (!expected_bounds) {
                return false;
            }
        }
        return true;
    };
    auto strided_slice_last_axis = [](const ov::Output<ov::Node>& output) {
        const auto strided_slice = ov::as_type<v1::StridedSlice>(output.get_node());
        if (!strided_slice) {
            return false;
        }
        const auto& shape = strided_slice->get_input_partial_shape(0);
        const auto begin = ov::util::get_constant_from_source(strided_slice->input_value(1));
        const auto end = ov::util::get_constant_from_source(strided_slice->input_value(2));
        const auto strides = ov::util::get_constant_from_source(strided_slice->input_value(3));
        if (shape.rank().is_dynamic() || !begin || !end || !strides) {
            return false;
        }
        auto is_set = [](const std::vector<int64_t>& mask, size_t axis) {
            return axis < mask.size() && mask[axis] != 0;
        };
        auto none_set = [](const std::vector<int64_t>& mask) {
            return std::all_of(mask.begin(), mask.end(), [](int64_t bit) {
                return bit == 0;
            });
        };
        if (!none_set(strided_slice->get_new_axis_mask()) || !none_set(strided_slice->get_shrink_axis_mask()) ||
            !none_set(strided_slice->get_ellipsis_mask())) {
            return false;
        }
        const auto begin_values = begin->cast_vector<int64_t>();
        const auto end_values = end->cast_vector<int64_t>();
        const auto stride_values = strides->cast_vector<int64_t>();
        const auto last = shape.size() - 1;
        // axes beyond the bounds are taken as a whole
        for (size_t axis = 0; axis < std::min(begin_values.size(), shape.size()); ++axis) {
            const bool begin_masked = is_set(strided_slice->get_begin_mask(), axis);
            const bool end_masked = is_set(strided_slice->get_end_mask(), axis);
            const bool expected_bounds = axis == last
                                             ? (begin_masked || begin_values[axis] == 0) && stride_values[axis] == 1
                                             : slice_keeps_whole_axis(shape[axis],
                                                                      begin_values[axis],
                                                                      end_values[axis],
                                                                      stride_values[axis],
                                                                      begin_masked,
                                                                      end_masked);
            if (!expected_bounds) {
                return false;
            }
        }
        return true;
    };

    auto sinks = any_input();
    auto sinks_broadcast = wrap_type<v3::Broadcast>({sinks, any_input()});
    auto sinks_concat = wrap_type<v0::Concat>({opt_mask_add, sinks_broadcast}, concat_last_axis);
    auto sinks_rm = wrap_type<v1::ReduceMax>({sinks_concat, any_input()}, reduce_last_axis, {{"keep_dims", true}});
    auto sinks_sub = wrap_type<v1::Subtract>({sinks_concat, sinks_rm});

    // Softmax axis can be:
    // Pattern 1: axis = -1 (last axis)
    // Pattern 2: axis = rank size - 1 (also means last axis for static rank inputs)
    auto axis_predicate = ([](const ov::Output<ov::Node>& node) {
        auto softmax = ov::as_type_ptr<v8::Softmax>(node.get_node_shared_ptr());
        if (!softmax)
            return false;
        auto input_rank = node.get_partial_shape().rank();
        if (input_rank.is_dynamic())
            return false;
        auto axis = ov::util::try_normalize_axis(softmax->get_axis(), input_rank, *softmax);
        return static_cast<size_t>(input_rank.get_length() - 1) == axis;
    });
    auto softmax_pred = consumers_count(1) && axis_predicate;
    auto softmax = wrap_type<v8::Softmax>({sinks_sub}, softmax_pred);

    auto sinks_slice =
        wrap_type<v1::StridedSlice>({softmax, any_input(), any_input(), any_input()}, strided_slice_last_axis) |
        wrap_type<v8::Slice>({softmax, any_input(), any_input(), any_input(), any_input()}, slice_last_axis);
    auto qkv = wrap_type<v0::MatMul>({sinks_slice, v}, {{"transpose_a", false}, {"transpose_b", false}});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        if (transformation_callback(m.get_match_root()))
            return false;

        bool mask_present = pm.count(mask);
        bool matmul_transposes_k = pm.count(qk_transpose_b);

        const auto& q_node = pm.at(q);
        const auto& k_node = pm.at(k);
        const auto& v_node = pm.at(v);

        if (pm.at(mask).get_partial_shape().rank().get_length() > 4)
            return false;

        auto T = q_node.get_element_type();
        std::shared_ptr<ov::Node> scale_node;
        if (!(scale_node = get_scale(attn_scale, T, m)))
            return false;

        std::shared_ptr<ov::Node> mask_input;
        if (!(mask_input = get_mask(mask, opt_mask_add, T, mask_present, m)))
            return false;

        ov::OutputVector qkv = get_qkv({q_node, k_node, v_node}, mask_input, T, matmul_transposes_k, m);
        if (qkv.size() == 0)
            return false;

        bool sinks_present = pm.count(sinks);
        std::shared_ptr<ov::Node> sdpa;
        if (sinks_present) {
            const auto& sinks_node = pm.at(sinks);
            sdpa = std::make_shared<v13::ScaledDotProductAttention>(qkv[0],
                                                                    qkv[1],
                                                                    qkv[2],
                                                                    mask_input,
                                                                    scale_node,
                                                                    sinks_node,
                                                                    false);
        } else {
            sdpa =
                std::make_shared<v13::ScaledDotProductAttention>(qkv[0], qkv[1], qkv[2], mask_input, scale_node, false);
        }
        sdpa->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), sdpa);

        // The pattern does not pin the batch dims, which may broadcast differently in SDPA than in the original MatMuls
        const auto aligned_output = try_align_outputs(sdpa, m.get_match_root());
        if (!aligned_output) {
            return false;
        }

        ov::replace_node(m.get_match_root(), aligned_output);
        return true;
    };

    auto m = std::make_shared<Matcher>(qkv, "SDPAFusionMatcherSinks");
    this->register_matcher(m, callback);
}

SDPASplitAttentionFusionMatcher::SDPASplitAttentionFusionMatcher() {
    MATCHER_SCOPE(SDPASplitAttentionFusionMatcher);

    auto q_input = any_input(rank_equals(4));
    auto k_cache_input = any_input(rank_equals(4));
    auto k_new_input = any_input(rank_equals(4));
    auto v_cache_input = any_input(rank_equals(4));
    auto v_new_input = any_input(rank_equals(4));
    auto mask_input = any_input();

    auto qk_cache = wrap_type<v0::MatMul>({q_input, k_cache_input}, consumers_count(1));
    auto qk_new = wrap_type<v0::MatMul>({q_input, k_new_input}, consumers_count(1));

    auto scores_concat = wrap_type<v0::Concat>({qk_cache, qk_new}, consumers_count(1));
    auto masked_scores = wrap_type<v1::Add>({scores_concat, mask_input}, consumers_count(1));
    auto softmax = wrap_type<v8::Softmax>({masked_scores}, consumers_count(1));

    auto split_axis = any_input();
    auto split_sizes = any_input();
    auto vsplit = wrap_type_strict_index<v1::VariadicSplit>({softmax, split_axis, split_sizes});

    auto attn_cache = wrap_type<v0::MatMul>({vsplit->output(0), v_cache_input}, consumers_count(1));
    auto attn_new = wrap_type<v0::MatMul>({vsplit->output(1), v_new_input}, consumers_count(1));
    auto output_add = wrap_type<v1::Add>({attn_cache, attn_new});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }

        const auto& pattern_map = m.get_pattern_value_map();
        auto add_node = pattern_map.at(output_add).get_node_shared_ptr();
        auto matmul_cache = ov::as_type_ptr<v0::MatMul>(pattern_map.at(attn_cache).get_node_shared_ptr());
        auto matmul_new = ov::as_type_ptr<v0::MatMul>(pattern_map.at(attn_new).get_node_shared_ptr());
        auto vsplit_node = ov::as_type_ptr<v1::VariadicSplit>(m.get_pattern_map().at(vsplit));
        auto softmax_node = ov::as_type_ptr<v8::Softmax>(pattern_map.at(softmax).get_node_shared_ptr());
        auto concat_node = ov::as_type_ptr<v0::Concat>(pattern_map.at(scores_concat).get_node_shared_ptr());
        auto qk_cache_node = ov::as_type_ptr<v0::MatMul>(pattern_map.at(qk_cache).get_node_shared_ptr());
        auto qk_new_node = ov::as_type_ptr<v0::MatMul>(pattern_map.at(qk_new).get_node_shared_ptr());
        if (!matmul_cache || !matmul_new || !vsplit_node || !softmax_node || !concat_node || !qk_cache_node ||
            !qk_new_node) {
            return false;
        }
        if (vsplit_node->get_output_size() != 2) {
            return false;
        }
        // VariadicSplit must split along the last axis (i.e. undo the Concat on attention scores).
        auto split_rank = vsplit_node->get_input_partial_shape(0).rank();
        if (split_rank.is_dynamic()) {
            return false;
        }
        auto axis_const = ov::as_type_ptr<v0::Constant>(vsplit_node->input_value(1).get_node_shared_ptr());
        if (!axis_const) {
            return false;
        }
        const auto axis_vec = axis_const->cast_vector<int64_t>();
        if (axis_vec.size() != 1) {
            return false;
        }
        const auto split_axis_value = ov::util::try_normalize_axis(axis_vec[0], split_rank, *vsplit_node);
        if (split_axis_value != static_cast<size_t>(split_rank.get_length() - 1)) {
            return false;
        }
        const auto sizes_pshape = vsplit_node->input_value(2).get_partial_shape();
        if (sizes_pshape.rank().is_dynamic() || sizes_pshape.rank().get_length() != 1 || sizes_pshape[0].is_dynamic() ||
            sizes_pshape[0].get_length() != 2) {
            return false;
        }

        // Softmax must be on the last axis.
        auto sm_rank = softmax_node->get_output_partial_shape(0).rank();
        if (sm_rank.is_dynamic()) {
            return false;
        }
        const auto sm_axis = ov::util::try_normalize_axis(softmax_node->get_axis(), sm_rank, *softmax_node);
        if (sm_axis != static_cast<size_t>(sm_rank.get_length() - 1)) {
            return false;
        }

        auto concat_rank = concat_node->get_output_partial_shape(0).rank();
        if (concat_rank.is_dynamic()) {
            return false;
        }
        const auto concat_axis = ov::util::try_normalize_axis(concat_node->get_axis(), concat_rank, *concat_node);
        if (concat_axis != static_cast<size_t>(concat_rank.get_length() - 1)) {
            return false;
        }

        // Both QK matmuls must agree on transpose flags.
        if (qk_cache_node->get_transpose_a() || qk_new_node->get_transpose_a() ||
            qk_cache_node->get_transpose_b() != qk_new_node->get_transpose_b() || matmul_cache->get_transpose_a() ||
            matmul_new->get_transpose_a() || matmul_cache->get_transpose_b() != matmul_new->get_transpose_b()) {
            return false;
        }

        auto Q = pattern_map.at(q_input);
        auto K_cache = pattern_map.at(k_cache_input);
        auto K_new = pattern_map.at(k_new_input);
        auto V_cache = pattern_map.at(v_cache_input);
        auto V_new = pattern_map.at(v_new_input);
        auto mask_value = pattern_map.at(mask_input);

        // Interpret MatMul transpose flags as a physical-layout hint:
        //   qk transpose_b == true -> K stored as [B,H,S,D] (standard); MatMul performs Q * K^T.
        //   qk transpose_b == false -> K stored as [B,H,D,S] (already K^T in memory).
        //   attn transpose_b == true -> V stored as [B,H,D,S]; MatMul performs probs * V^T.
        //   attn transpose_b == false -> V stored as [B,H,S,D] (standard).
        const bool k_is_transposed = !qk_cache_node->get_transpose_b();
        const bool v_is_transposed = matmul_cache->get_transpose_b();

        // Concat along the physical sequence axis of each input, then add an explicit
        // Transpose to bring it to the [B,H,S,D] layout expected by v13::SDPA.
        auto k_concat = std::make_shared<v0::Concat>(ov::OutputVector{K_cache, K_new}, k_is_transposed ? 3 : 2);
        auto v_concat = std::make_shared<v0::Concat>(ov::OutputVector{V_cache, V_new}, v_is_transposed ? 3 : 2);

        ov::NodeVector new_nodes{k_concat, v_concat};
        auto transpose_if_needed = [&new_nodes](const std::shared_ptr<ov::Node>& input, bool transpose_needed) {
            if (!transpose_needed) {
                return input;
            }
            auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
            auto transpose = std::make_shared<v1::Transpose>(input, perm);
            new_nodes.push_back(perm);
            new_nodes.push_back(transpose);
            return std::shared_ptr<ov::Node>{transpose};
        };
        auto k_input = transpose_if_needed(k_concat, k_is_transposed);
        auto v_input = transpose_if_needed(v_concat, v_is_transposed);

        // Scale = 1.0: the matched pattern has no explicit scale node; any scaling is
        // assumed to be baked into Q by the model (e.g. Gemma's query_pre_attn_scalar).
        auto scale_const = v0::Constant::create(Q.get_element_type(), ov::Shape{}, {1.0f});
        new_nodes.push_back(scale_const);

        auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(Q,
                                                                     k_input,
                                                                     v_input,
                                                                     mask_value,
                                                                     scale_const,
                                                                     /*is_causal=*/false);
        new_nodes.push_back(sdpa);

        sdpa->set_friendly_name(add_node->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), new_nodes);
        ov::replace_node(add_node, sdpa);

        return true;
    };

    auto m = std::make_shared<Matcher>(output_add, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::pass

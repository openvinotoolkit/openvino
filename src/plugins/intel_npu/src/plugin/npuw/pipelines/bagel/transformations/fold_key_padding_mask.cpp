// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fold_key_padding_mask.hpp"

#include <cmath>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::npuw::bagel {

namespace {

// Half of the fp16 maximum: the largest magnitude of the mask term added to Q.K^T inside the folded attention
constexpr double kMaxFoldedTerm = 32752.0;

}  // namespace

FoldKeyPaddingMask::FoldKeyPaddingMask(double bias_limit) {
    MATCHER_SCOPE(FoldKeyPaddingMask);
    using namespace ov::pass::pattern;

    // Enlarging narrow floats such as fp16 Q by sqrt((E + 1) / E) > 1 can overflow finite values near the
    // type maximum to infinity (e.g. 65504 * 1.00390625), turning zero keys into NaN in Q.K^T. Keep the
    // unfolded SDPA when Q or K is narrower than f32.
    const auto qk_wide_real = type_matches_any({ov::element::f32, ov::element::f64});
    const auto q_fits_folded_scale = ov::pass::pattern::op::Predicate(
        [bias_limit](const ov::Output<ov::Node>& out) {
            const auto E = out.get_shape()[3];
            return E > 0 && bias_limit * std::sqrt(double(E)) <= kMaxFoldedTerm;
        },
        "q_head_dim_fits_folded_scale");
    // Runtime checks apply only to the external real-typed attention mask.
    const auto external_real_mask = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            return port_has_name(out, "attention_mask") && out.get_element_type().is_real();
        },
        "external_real_attention_mask");
    const auto four_inputs = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_node()->get_input_size() == 4;
        },
        "inputs_count_4");

    auto q_m = any_input(has_static_shape() && rank_equals(4) && qk_wide_real && q_fits_folded_scale);
    auto k_m = any_input(has_static_shape() && rank_equals(4) && qk_wide_real);
    auto v_m = any_input();
    auto mask_m =
        wrap_type<ov::op::v0::Parameter>(has_static_shape() && shape_matches("1, 1, ?, ?") && external_real_mask);
    auto sdpa_m = wrap_type<ov::op::v13::ScaledDotProductAttention>({q_m, k_m, v_m, mask_m},
                                                                    attrs_match({{"causal", false}}) && four_inputs);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto sdpa =
            ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(pattern_map.at(sdpa_m).get_node_shared_ptr());
        OPENVINO_ASSERT(sdpa, "FoldKeyPaddingMask: matched node is expected to be ScaledDotProductAttention");
        if (transformation_callback(sdpa)) {
            return false;
        }

        const auto q = pattern_map.at(q_m);
        const auto k = pattern_map.at(k_m);
        const auto mask = pattern_map.at(mask_m);

        const auto qs = q.get_shape();
        const auto ks = k.get_shape();
        const auto ms = mask.get_shape();
        if (ms[3] != ks[2]) {
            return false;
        }

        const auto E = qs[3];
        const auto S = ks[2];
        const auto sqrt_e = std::sqrt(double(E));
        const auto q_type = q.get_element_type();
        const auto k_type = k.get_element_type();

        const auto i64_const = [](const std::vector<std::size_t>& v) {
            return ov::op::v0::Constant::create(ov::element::i64, {v.size()}, v);
        };

        const auto ones = ov::op::v0::Constant::create(q_type, {qs[0], qs[1], qs[2], 1}, {1});
        const auto q_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{q, ones}, 3);

        const auto row = std::make_shared<ov::op::v8::Slice>(mask,
                                                             i64_const({0, 0, 0, 0}),
                                                             i64_const({1, 1, 1, S}),
                                                             i64_const({1, 1, 1, 1}));
        ov::Output<ov::Node> column = std::make_shared<ov::op::v1::Reshape>(row, i64_const({1, 1, S, 1}), false);
        ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        if (mask.get_element_type() != k_type) {
            column = std::make_shared<ov::op::v0::Convert>(column, k_type);
            ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        }
        // The column is multiplied by sqrt(E) to undo the explicit 1 / sqrt(E) scale. It is clamped first so that
        // the product stays within fp16 range; mask_can_be_folded() only admits masks the clamp leaves unchanged
        column = std::make_shared<ov::op::v0::Clamp>(column, -bias_limit, bias_limit);
        ov::copy_runtime_info(sdpa, column.get_node_shared_ptr());
        column = std::make_shared<ov::op::v1::Multiply>(column, ov::op::v0::Constant::create(k_type, {}, {sqrt_e}));
        const auto column_b = std::make_shared<ov::op::v3::Broadcast>(column, i64_const({ks[0], ks[1], S, 1}));
        const auto k_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{k, column_b}, 3);

        const auto zero_mask = ov::op::v0::Constant::create(q_type, {}, {0});
        const auto scale = ov::op::v0::Constant::create(q_type, {}, {1.0 / sqrt_e});
        const auto folded = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q_new,
                                                                                     k_new,
                                                                                     sdpa->input_value(2),
                                                                                     zero_mask,
                                                                                     scale,
                                                                                     false);
        folded->set_friendly_name(sdpa->get_friendly_name());
        ov::copy_runtime_info(
            sdpa,
            {ones, q_new, row, column.get_node_shared_ptr(), column_b, k_new, zero_mask, scale, folded});
        ov::replace_node(sdpa, folded);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(sdpa_m, matcher_name), callback);
}

}  // namespace ov::npuw::bagel

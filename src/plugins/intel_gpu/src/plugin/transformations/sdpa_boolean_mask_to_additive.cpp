// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sdpa_boolean_mask_to_additive.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;
using ov::pass::operator|;

SDPABooleanMaskToAdditive::SDPABooleanMaskToAdditive() {
    // The kernels skip a mask of rank below 2 (a placeholder), so such a mask is not taken.
    const auto mask_m = any_input(type_matches(ov::element::boolean) && rank_more_than(1));
    // The GPU SDPA takes the output shape from the query, so a mask that broadcasts the scores to more rows is not taken.
    const auto mask_keeps_query_rows = ov::pass::pattern::op::Predicate([](const ov::Output<ov::Node>& out) {
        const auto& query_ps = out.get_node_shared_ptr()->get_input_partial_shape(0);
        const auto& out_ps = out.get_partial_shape();
        if (query_ps.rank().is_dynamic() || out_ps.rank() != query_ps.rank()) {
            return false;
        }
        for (size_t i = 0; i + 1 < query_ps.size(); ++i) {
            if (out_ps[i] != query_ps[i]) {
                return false;
            }
        }
        return true;
    });
    const auto scores_et_m = type_matches_any({ov::element::f16, ov::element::bf16}) && mask_keeps_query_rows;
    // The kernels divide the mask by the scale, so only a constant positive scale with a finite inverse is taken.
    const auto scale_m = any_input([](const ov::Output<ov::Node>& out) {
        const auto scale = ov::util::get_constant_from_source(out);
        if (!scale) {
            return false;
        }
        const auto values = scale->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float v) {
            return v > 0.F && std::isfinite(1.F / v);
        });
    });

    // The kernels index the sink by head and read bf16 as raw bits, so only an f16 {1,H,1,1} sink is taken.
    const auto sink_m = any_input(has_static_shape());
    const auto per_head_sink = ov::pass::pattern::op::Predicate([](const ov::Output<ov::Node>& out) {
        const auto node = out.get_node_shared_ptr();
        const auto& query_ps = node->get_input_partial_shape(0);
        const auto& sink_ps = node->get_input_partial_shape(5);
        if (query_ps.rank().is_dynamic() || query_ps.size() != 4 || !query_ps[1].is_static() || !sink_ps.is_static()) {
            return false;
        }
        const auto heads = query_ps[1].get_length();
        return sink_ps.to_shape() == ov::Shape{1, static_cast<size_t>(heads), 1, 1};
    });

    // wrap_type matches only nodes with the same input count: one alternative per arity with a mask.
    const auto sdpa_m_for = [](const ov::OutputVector& inputs, const ov::pass::pattern::op::Predicate& pred) {
        return wrap_type<ov::op::v13::ScaledDotProductAttention>(inputs, pred, {{"causal", false}});
    };

    const auto sdpa_m = sdpa_m_for({any_input(), any_input(), any_input(), mask_m}, scores_et_m) |
                        sdpa_m_for({any_input(), any_input(), any_input(), mask_m, scale_m}, scores_et_m) |
                        sdpa_m_for({any_input(), any_input(), any_input(), mask_m, scale_m, sink_m},
                                   type_matches(ov::element::f16) && mask_keeps_query_rows && per_head_sink);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& matcher) {
        const auto& pattern_map = matcher.get_pattern_value_map();
        const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(pattern_map.at(sdpa_m).get_node_shared_ptr());
        OPENVINO_ASSERT(sdpa, "SDPABooleanMaskToAdditive: matched node is expected to be v13::ScaledDotProductAttention");

        if (transformation_callback(sdpa)) {
            return false;
        }

        const auto scores_et = sdpa->get_output_element_type(0);
        // Constant rejects -inf for f16/bf16, so it is folded from an f32 Convert.
        const auto minus_inf = ov::util::get_constant_from_source(ov::op::util::make_try_fold<ov::op::v0::Convert>(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{-std::numeric_limits<float>::infinity()}),
            scores_et));
        OPENVINO_ASSERT(minus_inf, "SDPABooleanMaskToAdditive: the -inf Convert is expected to fold to a Constant");

        const auto zero = std::make_shared<ov::op::v0::Constant>(scores_et, ov::Shape{}, std::vector<float>{0.F});
        const auto additive_mask = ov::op::util::make_try_fold<ov::op::v1::Select>(sdpa->input_value(3), zero, minus_inf);
        additive_mask->set_friendly_name(sdpa->get_friendly_name() + "/additive_mask");
        ov::copy_runtime_info(sdpa, {additive_mask, zero, minus_inf});

        sdpa->input(3).replace_source_output(additive_mask);
        return true;
    };

    auto m = std::make_shared<Matcher>(sdpa_m, "SDPABooleanMaskToAdditive");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

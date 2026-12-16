// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_l2_norm_rms.hpp"

#include <memory>

#include "l2_norm_to_rms.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_gpu {

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
using ov::pass::pattern::op::Predicate;

// Whether node is already marked to stay in FP32, also only for its own source type (disable_conversion(node, f32, f16)).
bool is_kept_in_fp32(const ov::Node* node) {
    return ov::is_conversion_disabled(node->shared_from_this(), node->get_output_element_type(0), ov::element::f16);
}

Predicate not_kept_in_fp32() {
    return Predicate(
        [](const ov::Output<ov::Node>& out) {
            return !is_kept_in_fp32(out.get_node());
        },
        "not_kept_in_fp32");
}

// The input of a q/k norm: a MatMul output, optionally split, viewed as heads, transposed and with one part selected.
// Every node must satisfy pred.
std::shared_ptr<ov::Node> projection_output(const Predicate& pred) {
    using namespace ov::pass::pattern;
    auto matmul_m = wrap_type<v0::MatMul>(pred);
    auto split_m = optional<v1::VariadicSplit>({matmul_m, any_input(), any_input()}, pred);
    auto view_m = optional<v1::Reshape, v0::Squeeze, v0::Unsqueeze>({split_m, any_input()}, pred);
    auto transpose_m = optional<v1::Transpose>({view_m, any_input()}, pred);
    auto select_m = optional<ov::op::util::GatherBase>({transpose_m, any_input(), any_input()}, pred);
    // A Label binds the matched output of the whole chain, whichever optional node it ends with.
    return std::make_shared<ov::pass::pattern::op::Label>(ov::element::dynamic, ov::PartialShape::dynamic(), nullptr, ov::OutputVector{select_m});
}

bool is_projection_output(const ov::Output<ov::Node>& x) {
    ov::pass::pattern::Matcher m(projection_output(not_kept_in_fp32()), "projection_output");
    return m.match(x);
}

}  // namespace

DisableFP16CompForL2NormRMS::DisableFP16CompForL2NormRMS() {
    using namespace ov::pass::pattern;
    const auto is_fused_l2_norm = Predicate(
        [](const ov::Output<ov::Node>& out) {
            return out.get_node()->get_rt_info().count(fused_l2_norm_key) != 0;
        },
        "is_fused_l2_norm");
    auto rms_m = wrap_type<ov::op::internal::RMS>({any_input(), any_input()}, is_fused_l2_norm);

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto rms = ov::as_type_ptr<ov::op::internal::RMS>(m.get_match_root());
        rms->get_rt_info().erase(fused_l2_norm_key);
        if (transformation_callback(rms)) {
            return false;
        }
        // A gamma computed at run time (e.g. from a weight shared as a model input) is not known to fit f16.
        const bool runs_in_f16 = ov::util::get_constant_from_source(rms->input_value(1)) != nullptr && is_projection_output(rms->input_value(0));
        if (!runs_in_f16) {
            ov::disable_conversion(rms, ov::element::f16);
        }
        // Only rt_info changed, not the graph.
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(rms_m, "DisableFP16CompForL2NormRMS");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
template <typename Op>
void apply_clamp_bound(const NodeContext& context, Output<Node>& x, bool& x_is_scalar, size_t idx, bool inplace) {
    if (context.input_is_none(idx)) {
        return;
    }
    auto bound = context.get_input(static_cast<int>(idx));
    if (inplace) {
        // In-place ops must preserve x's dtype.
        bound = context.mark_node(std::make_shared<v1::ConvertLike>(bound, x));
    } else {
        const bool bound_is_scalar = is_python_scalar_input(context, idx);
        align_eltwise_input_types(context, x, bound, x_is_scalar, bound_is_scalar);
        x_is_scalar = x_is_scalar && bound_is_scalar;
    }
    x = context.mark_node(std::make_shared<Op>(x, bound));
}
}  // namespace

OutputVector translate_clamp(const NodeContext& context) {
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    const auto op_type = normalize_op_type(context.get_op_type());
    const bool inplace = op_type == "aten::clamp_" || op_type == "aten::clip_";
    bool x_is_scalar = is_python_scalar_input(context, 0);
    apply_clamp_bound<v1::Maximum>(context, x, x_is_scalar, 1, inplace);
    apply_clamp_bound<v1::Minimum>(context, x, x_is_scalar, 2, inplace);
    OutputVector res{std::move(x)};
    if (!inplace) {
        align_output_types(context, res);
    }
    return res;
};

}  // namespace ov::frontend::pytorch::op
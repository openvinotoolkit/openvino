// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/avg_pool_to_reduce.hpp"

#include <numeric>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::pass {

namespace {
bool is_single_window_with_oversized_kernel(const Output<Node>& output) {
    const auto pool = ov::as_type<const ov::op::util::AvgPoolBase>(output.get_node());
    OPENVINO_ASSERT(pool, "AvgPoolToReduce: matched node is expected to be an AvgPool");
    // ReduceMean casts its divisor to integer input types and has no f64 reference evaluator.
    const auto& type = pool->get_input_element_type(0);
    if (type != element::f32 && type != element::f16 && type != element::bf16) {
        return false;
    }
    const auto auto_pad = pool->get_auto_pad();
    if (auto_pad == ov::op::PadType::SAME_UPPER || auto_pad == ov::op::PadType::SAME_LOWER) {
        return false;
    }
    const auto& in_shape = pool->get_input_partial_shape(0);
    const auto& out_shape = output.get_partial_shape();
    const auto& kernel = pool->get_kernel();
    const auto& pads_begin = pool->get_pads_begin();
    const auto spatial = kernel.size();
    if (in_shape.rank().is_dynamic() || out_shape.rank().is_dynamic() || in_shape.size() != spatial + 2 ||
        out_shape.size() != spatial + 2 || pads_begin.size() != spatial) {
        return false;
    }
    bool oversized = false;
    for (size_t i = 0; i < spatial; ++i) {
        const auto& dim = in_shape[i + 2];
        if (dim.is_dynamic() || out_shape[i + 2] != Dimension(1) ||
            static_cast<int64_t>(kernel[i]) < static_cast<int64_t>(pads_begin[i]) + dim.get_length()) {
            return false;
        }
        oversized = oversized || static_cast<int64_t>(kernel[i]) > dim.get_length();
    }
    return oversized;
}
}  // namespace

AvgPoolToReduce::AvgPoolToReduce() {
    MATCHER_SCOPE(AvgPoolToReduce);
    auto pool_m = pattern::wrap_type<ov::op::v1::AvgPool, ov::op::v14::AvgPool>({pattern::any_input()},
                                                                                is_single_window_with_oversized_kernel,
                                                                                {{"exclude-pad", true}});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto pool = m.get_match_root();
        if (transformation_callback(pool)) {
            return false;
        }
        std::vector<int64_t> axes(pool->get_input_partial_shape(0).size() - 2);
        std::iota(axes.begin(), axes.end(), 2);
        const auto axes_const = ov::op::v0::Constant::create(element::i64, Shape{axes.size()}, axes);
        const auto reduce = ov::op::util::make_try_fold<ov::op::v1::ReduceMean>(pool->input_value(0), axes_const, true);
        reduce->set_friendly_name(pool->get_friendly_name());
        copy_runtime_info(pool, {axes_const, reduce});
        replace_node(pool, reduce);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(pool_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass

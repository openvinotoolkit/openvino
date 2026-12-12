// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_gaussian_topk.hpp"

#include <memory>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

DisableFP16CompForGaussianTopK::DisableFP16CompForGaussianTopK() {
    using namespace ov::pass::pattern;

    // Both means and the variance ReduceMean must share keep_dims, so that their results broadcast against the same data.
    const ov::pass::pattern::op::Predicate same_keep_dims([](PatternSymbolMap& symbols, const ov::Output<ov::Node>& output) {
        const auto reduce_mean = ov::as_type_ptr<ov::op::v1::ReduceMean>(output.get_node_shared_ptr());
        if (!reduce_mean) {
            return false;
        }
        const PatternSymbolValue keep_dims(static_cast<int64_t>(reduce_mean->get_keep_dims()));
        return symbols.emplace("keep_dims", keep_dims).first->second == keep_dims;
    });

    auto data = any_input();
    auto mean = wrap_type<ov::op::v1::ReduceMean>({data, wrap_type<ov::op::v0::Constant>()}, type_matches(element::f32) && same_keep_dims);
    auto deviation = wrap_type<ov::op::v1::Subtract>({data, mean}, type_matches(element::f32));
    auto squared_deviation = wrap_type<ov::op::v1::Multiply>({deviation, deviation}, type_matches(element::f32));
    auto variance = wrap_type<ov::op::v1::ReduceMean>({squared_deviation, wrap_type<ov::op::v0::Constant>()},
                                                      type_matches(element::f32) && same_keep_dims);
    auto std_dev = wrap_type<ov::op::v0::Sqrt>({variance}, type_matches(element::f32));
    auto scaled_std_dev = wrap_type<ov::op::v1::Multiply>({std_dev, any_input()}, type_matches(element::f32));
    auto threshold = wrap_type<ov::op::v1::Add>({mean, scaled_std_dev}, type_matches(element::f32));
    auto sparsified = wrap_type<ov::op::v1::Subtract>({data, threshold}, type_matches(element::f32));

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto sparsified_node = pattern_map.at(sparsified).get_node_shared_ptr();
        if (transformation_callback(sparsified_node)) {
            return false;
        }

        const auto deviation_node = pattern_map.at(deviation).get_node_shared_ptr();
        const auto squared_deviation_node = pattern_map.at(squared_deviation).get_node_shared_ptr();
        const auto variance_node = ov::as_type_ptr<ov::op::v1::ReduceMean>(pattern_map.at(variance).get_node_shared_ptr());
        const auto threshold_node = pattern_map.at(threshold).get_node_shared_ptr();

        // data (any_input) binds once, so both means read the same tensor. The repeated wrap_type label mean may still bind to
        // two ReduceMean nodes: SharedOpOptimization runs after ConvertPrecision, so equivalent means may not be merged yet.
        const auto deviation_mean = ov::as_type_ptr<ov::op::v1::ReduceMean>(deviation_node->get_input_node_shared_ptr(1));
        const auto is_deviation_mean = [&](const ov::Output<ov::Node>& output) {
            const auto reduce_mean = ov::as_type_ptr<ov::op::v1::ReduceMean>(output.get_node_shared_ptr());
            return reduce_mean && (reduce_mean == deviation_mean || (reduce_mean->get_keep_dims() == deviation_mean->get_keep_dims() &&
                                                                     reduce_mean->get_reduction_axes() == deviation_mean->get_reduction_axes()));
        };
        const bool is_gaussian_topk = squared_deviation_node->input_value(0) == squared_deviation_node->input_value(1) &&
                                      (is_deviation_mean(threshold_node->input_value(0)) || is_deviation_mean(threshold_node->input_value(1))) &&
                                      deviation_mean->get_reduction_axes() == variance_node->get_reduction_axes();
        if (!is_gaussian_topk) {
            return false;
        }

        // mean and deviation cannot overflow; ConvertPrecision propagates the fp32 mark up to them from the nodes below.
        for (const auto& pattern : {squared_deviation, variance, std_dev, scaled_std_dev, threshold}) {
            ov::disable_conversion(pattern_map.at(pattern).get_node_shared_ptr(), element::f16);
        }
        return false;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(sparsified, "DisableFP16CompForGaussianTopK");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_scalar_multiply_into_rms.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"

namespace ov::intel_gpu {

FuseScalarMultiplyIntoRMS::FuseScalarMultiplyIntoRMS() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    // RMS(c * x) = c * x / sqrt(mean(c^2 * x^2) + eps) = x / sqrt(mean(x^2) + eps / c^2) holds for c > 0 only.
    auto positive_scalar = [](const ov::Output<ov::Node>& output) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
        if (!constant || ov::shape_size(constant->get_shape()) != 1) {
            return false;
        }
        const auto value = constant->cast_vector<double>()[0];
        return std::isfinite(value) && value > 0.0;
    };
    // Only data with f16 values: their unscaled sum of squares fits the FP32 accumulator of the RMS kernels, while f32
    // values may not. f32 data converted from f16 has f16 values too, e.g. in front of a norm kept in f32.
    auto f16_values = [](const ov::Output<ov::Node>& output) {
        auto* const node = output.get_node();
        if (output.get_element_type() == ov::element::f16) {
            return !ov::is_type<ov::op::v0::Constant>(node);
        }
        return output.get_element_type() == ov::element::f32 && ov::is_type<ov::op::v0::Convert>(node) && node->get_input_element_type(0) == ov::element::f16;
    };
    // The Multiply must only scale the data: a type-relaxed one may also convert it, and a single-element scale of a
    // higher rank broadcasts it to that rank, so the RMS would get another type or shape without the Multiply.
    auto only_scales = [](const ov::Output<ov::Node>& output) {
        const auto rank = output.get_partial_shape().rank();
        const auto inputs = output.get_node()->input_values();
        return rank.is_static() && std::all_of(inputs.begin(), inputs.end(), [&output, &rank](const ov::Output<ov::Node>& input) {
                   return ov::is_type<ov::op::v0::Constant>(input.get_node()) ||
                          (input.get_element_type() == output.get_element_type() && input.get_partial_shape().rank() == rank);
               });
    };

    auto data_m = any_input(f16_values);
    auto scale_m = wrap_type<ov::op::v0::Constant>(positive_scalar);
    auto mul_m = wrap_type<ov::op::v1::Multiply>({data_m, scale_m}, consumers_count(1) && only_scales);
    auto rms_m = wrap_type<ov::op::internal::RMS>({mul_m, any_input()}) | wrap_type<ov::op::internal::RMS>({mul_m});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto rms = ov::as_type_ptr<ov::op::internal::RMS>(m.get_match_root());
        OPENVINO_ASSERT(rms, "FuseScalarMultiplyIntoRMS: matched node is expected to be RMS");
        if (transformation_callback(rms)) {
            return false;
        }

        const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(scale_m).get_node_shared_ptr())->cast_vector<double>()[0];
        // The GPU RMS primitive takes the epsilon as a float. A positive epsilon must stay a normal float: flushed to
        // zero, it would turn a row of zeros into NaN.
        const double epsilon = rms->get_epsilon() / scale / scale;
        if (!std::isfinite(epsilon) || epsilon > static_cast<double>(std::numeric_limits<float>::max()) ||
            (rms->get_epsilon() > 0.0 && epsilon < static_cast<double>(std::numeric_limits<float>::min()))) {
            return false;
        }

        // The fold also drops the rounding of c * x, so the RMS normalizes the exact product (see the header).
        rms->input(0).replace_source_output(pattern_map.at(data_m));
        rms->set_epsilon(epsilon);
        return true;
    };

    auto m = std::make_shared<Matcher>(rms_m, "FuseScalarMultiplyIntoRMS");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

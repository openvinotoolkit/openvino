// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_scalar_multiply_into_rms.hpp"

#include <cmath>
#include <limits>

#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"

namespace ov::intel_gpu {

FuseScalarMultiplyIntoRMS::FuseScalarMultiplyIntoRMS() {
    using namespace ov::pass::pattern;

    auto data_m = any_input([](const ov::Output<ov::Node>& output) {
        return !ov::is_type<ov::op::v0::Constant>(output.get_node());
    });
    auto scale_m = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return output.get_partial_shape().is_static() && ov::shape_size(output.get_shape()) == 1;
    });
    auto mul_m = wrap_type<ov::op::v1::Multiply>({data_m, scale_m}, consumers_count(1));
    auto rms_gamma_m = wrap_type<ov::op::internal::RMS>({mul_m, any_input()});
    auto rms_m = wrap_type<ov::op::internal::RMS>({mul_m});
    auto rms_any_m = std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{rms_gamma_m, rms_m});

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto rms = ov::as_type_ptr<ov::op::internal::RMS>(m.get_match_root());
        if (!rms || transformation_callback(rms)) {
            return false;
        }

        const auto& data = pattern_map.at(data_m);
        const auto mul = pattern_map.at(mul_m).get_node_shared_ptr();
        // A type-relaxed Multiply may also convert the data; then it is not only a scale.
        if (mul->get_output_element_type(0) != data.get_element_type()) {
            return false;
        }
        // A scale of a higher rank broadcasts the data to that rank, so the RMS would get another shape without it.
        const auto& out_rank = mul->get_output_partial_shape(0).rank();
        if (out_rank.is_dynamic() || out_rank != data.get_partial_shape().rank()) {
            return false;
        }

        const auto scale = ov::as_type_ptr<ov::op::v0::Constant>(pattern_map.at(scale_m).get_node_shared_ptr())->cast_vector<double>()[0];
        // RMS(c * x) = c * x / sqrt(mean(c^2 * x^2) + eps) = x / sqrt(mean(x^2) + eps / c^2) holds for c > 0 only.
        if (!std::isfinite(scale) || scale <= 0.0) {
            return false;
        }
        // The GPU RMS primitive takes the epsilon as a float. A positive epsilon must stay a normal float: flushed to
        // zero, it would turn a row of zeros into NaN.
        const double epsilon = rms->get_epsilon() / scale / scale;
        if (!std::isfinite(epsilon) || epsilon > static_cast<double>(std::numeric_limits<float>::max()) ||
            (rms->get_epsilon() > 0.0 && epsilon < static_cast<double>(std::numeric_limits<float>::min()))) {
            return false;
        }

        rms->input(0).replace_source_output(data);
        rms->set_epsilon(epsilon);
        return true;
    };

    auto m = std::make_shared<Matcher>(rms_any_m, "FuseScalarMultiplyIntoRMS");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision/clamp.hpp"
#include <algorithm>
#include <cmath>
#include <memory>

#include "itt.hpp"
#include "openvino/util/log.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "low_precision/network_helper.hpp"
#include "openvino/op/clamp.hpp"

namespace ov {
namespace pass {
namespace low_precision {

ClampTransformation::ClampTransformation(const Params& params) : LayerTransformation(params) {
    MATCHER_SCOPE(ClampTransformation);
    auto matcher = pattern::wrap_type<ov::opset1::Clamp>({ pattern::wrap_type<ov::opset1::Multiply>() });

    ov::graph_rewrite_callback callback = [this](pattern::Matcher& m) {
        auto op = m.get_match_root();
        if (transformation_callback(op)) {
            return false;
        }
        return transform(m);
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(matcher, matcher_name);
    this->register_matcher(m, callback);
}

bool ClampTransformation::transform(ov::pass::pattern::Matcher& m) {
    if (!canBeTransformed(m.get_match_root())) {
        return false;
    }

    const auto clamp = NetworkHelper::separateInStandaloneBranch(m.get_match_root(), defaultPrecisions);
    const FakeQuantizeDequantization dequantization = NetworkHelper::getDequantization(clamp, defaultPrecisions);

    const bool moveSubtract = dequantization.subtract == nullptr ? false : NetworkHelper::isScalarLike(dequantization.subtractConstant);
    // issue #43136
    if (!moveSubtract && (dequantization.subtract != nullptr)) {
        return false;
    }

    const auto newClamp = ov::as_type_ptr<ov::opset1::Clamp>(moveDequantizationAfter(clamp, dequantization, false, moveSubtract));
    OPENVINO_ASSERT(newClamp != nullptr, "ClampTransformation: failed to move dequantization after Clamp");

    std::shared_ptr<ov::opset1::Clamp> replacement;
    {
        double min = newClamp->get_min();
        double max = newClamp->get_max();

        if (dequantization.multiply != nullptr) {
            double scale = dequantization.multiplyConstant->cast_vector<double>()[0];
            if (scale < 0.0) {
                std::swap(min, max);
            }
            min /= scale;
            max /= scale;
        }

        if (dequantization.subtract != nullptr && moveSubtract) {
            double shift = dequantization.subtractConstant->cast_vector<double>()[0];
            min += shift;
            max += shift;
        }

        if (dequantization.data.get_element_type().is_integral()) {
            // canBeTransformed() has verified the mapped bounds are integral
            // up to floating-point representation error. Snap them to the
            // exact grid values so a bound like 129.9999999 is not truncated
            // to 129 by the integer Clamp.
            min = std::round(min);
            max = std::round(max);
        }

        replacement = std::make_shared<ov::opset1::Clamp>(newClamp->input_value(0), min, max);
    }

    replace_node_update_name(newClamp, replacement);

    OPENVINO_ASSERT(dequantization.multiply != nullptr || dequantization.subtract != nullptr, "incorrect dequantization ops configuration");
    const auto outputClampType = dequantization.multiply ?
        dequantization.multiply->get_output_element_type(0) :
        dequantization.subtract->get_output_element_type(0);
    ov::pass::low_precision::NetworkHelper::setOutDataPrecision(replacement, outputClampType);

    OPENVINO_DEBUG("LPT: done: ", replacement);
    return true;
}

bool ClampTransformation::canBeTransformed(const std::shared_ptr<Node>& op) const {
    if (!LayerTransformation::canBeTransformed(op)) {
        return false;
    }

    const auto dequantization = NetworkHelper::getDequantization(op, defaultPrecisions);
    if (dequantization.multiply == nullptr) {
        return false;
    }

    if (!NetworkHelper::isScalarLike(dequantization.multiplyConstant)) {
        return false;
    }

    // Moving dequantization after Clamp maps the bounds onto the quantized
    // grid (bound / scale + zero point). If the mapped bounds are not
    // integral, an integer Clamp cannot represent them and they get
    // truncated, silently clipping at wrong values (issue #41134).
    // Keep the original floating-point Clamp in that case.
    if (dequantization.data.get_element_type().is_integral()) {
        const auto clamp = ov::as_type_ptr<ov::opset1::Clamp>(op);
        if (clamp == nullptr) {
            return false;
        }
        const double scale = dequantization.multiplyConstant->cast_vector<double>()[0];
        if (scale == 0.0) {
            return false;
        }
        double shift = 0.0;
        if (dequantization.subtract != nullptr && dequantization.subtractConstant != nullptr &&
            NetworkHelper::isScalarLike(dequantization.subtractConstant)) {
            shift = dequantization.subtractConstant->cast_vector<double>()[0];
        }
        // The tolerance must only absorb floating-point representation
        // error. Anything larger lets a fractional bound such as 129.99996
        // (scale 0.25, zero point 128, upper bound 0.49999) through, where
        // truncation in the integer Clamp changes the quantized result;
        // such bounds must keep the floating-point Clamp instead.
        const auto isIntegral = [](double value) {
            return std::abs(value - std::round(value)) <= 1e-6;
        };
        if (!isIntegral(clamp->get_min() / scale + shift) || !isIntegral(clamp->get_max() / scale + shift)) {
            return false;
        }
    }

    return true;
}

bool ClampTransformation::isPrecisionPreserved(std::shared_ptr<Node> layer) const noexcept {
    return false;
}

} // namespace low_precision
} // namespace pass
} // namespace ov

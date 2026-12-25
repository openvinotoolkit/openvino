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
            // canBeTransformed() has verified that the rounded grid values
            // reconstruct the original bounds. Snap to those grid values so
            // a bound like 227.9999985 is not truncated to 227 by the
            // integer Clamp.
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
        // A fixed tolerance in the quantized domain is not scale-invariant:
        // with scale 1e6, zero point 128 and an upper bound of 0.125, the
        // mapped bound 128.000000125 is within 1e-6 of a grid point, but
        // snapping it to 128 moves the bound to 0 and changes the quantized
        // result. Instead, accept a bound only if the rounded grid value
        // reconstructs the original bound in the Clamp input precision.
        // This still absorbs representation error (e.g. bound 10, scale 0.1f
        // maps to 227.9999985, and grid value 228 reconstructs 10 in f32),
        // while bounds that are genuinely off-grid keep the
        // floating-point Clamp.
        const auto boundPrecision = op->get_input_element_type(0);
        const auto reconstructsBound = [&boundPrecision, scale, shift](double bound) {
            if (!std::isfinite(bound)) {
                // An infinite bound stays infinite on the grid; NaN does not
                // reconstruct and must not be transformed.
                return !std::isnan(bound);
            }
            const double gridValue = std::round(bound / scale + shift);
            const double reconstructed = (gridValue - shift) * scale;
            if (boundPrecision == ov::element::f32) {
                return static_cast<float>(reconstructed) == static_cast<float>(bound);
            }
            return reconstructed == bound;
        };
        if (!reconstructsBound(clamp->get_min()) || !reconstructsBound(clamp->get_max())) {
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

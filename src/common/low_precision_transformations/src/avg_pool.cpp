// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision/avg_pool.hpp"

#include <algorithm>
#include <memory>

#include "itt.hpp"
#include "openvino/util/log.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

#include "low_precision/network_helper.hpp"
#include "low_precision/rt_info/precision_preserved_attribute.hpp"
#include "openvino/op/avg_pool.hpp"

namespace ov {
namespace pass {
namespace low_precision {

AvgPoolTransformation::AvgPoolTransformation(const Params& params) : LayerTransformation(params) {
    MATCHER_SCOPE(AvgPoolTransformation);
    auto matcher = pattern::wrap_type<opset1::AvgPool>({ pattern::wrap_type<opset1::Multiply>() });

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

bool AvgPoolTransformation::transform(ov::pass::pattern::Matcher &m) {
    if (!canBeTransformed(m.get_match_root())) {
        return false;
    }

    const std::shared_ptr<Node> pooling = NetworkHelper::separateInStandaloneBranch(m.get_match_root(), defaultPrecisions);
    const bool updatePrecision = isPrecisionPreserved(pooling);
    const auto newOperation = moveDequantizationAfter(pooling, NetworkHelper::getDequantization(pooling, defaultPrecisions), updatePrecision);

    OPENVINO_DEBUG("LPT: done: ", newOperation);
    return true;
}

bool AvgPoolTransformation::canBeTransformed(const std::shared_ptr<Node>& operation) const {
    if (!LayerTransformation::canBeTransformed(operation)) {
        return false;
    }

    auto dequantization = NetworkHelper::getDequantization(operation, defaultPrecisions);

    if (dequantization.empty()) {
        return false;
    }

    const auto pooling = ov::as_type_ptr<opset1::AvgPool>(operation);
    if (pooling && !pooling->get_exclude_pad() && dequantization.subtract) {
        const auto has_padding = [](const Shape& pads) {
            return std::any_of(pads.begin(), pads.end(), [](size_t pad) {
                return pad != 0;
            });
        };
        const auto auto_pad = pooling->get_auto_pad();
        const bool may_include_padding =
            auto_pad == op::PadType::SAME_UPPER || auto_pad == op::PadType::SAME_LOWER ||
            has_padding(pooling->get_pads_begin()) || has_padding(pooling->get_pads_end()) ||
            pooling->get_rounding_type() != op::RoundingType::FLOOR;
        if (may_include_padding) {
            // Moving a nonzero shift after pooling would apply it to padding that is zero in real space.
            if (!dequantization.subtractConstant) {
                return false;
            }
            const auto shifts = dequantization.subtractConstant->cast_vector<float>();
            if (std::any_of(shifts.begin(), shifts.end(), [](float shift) {
                    return shift != 0.0f;
                })) {
                return false;
            }
        }
    }
    return true;
}

bool AvgPoolTransformation::isPrecisionPreserved(std::shared_ptr<Node> layer) const {
    return NetworkHelper::isPrecisionPreserved(layer);
}

} // namespace low_precision
} // namespace pass
} // namespace ov

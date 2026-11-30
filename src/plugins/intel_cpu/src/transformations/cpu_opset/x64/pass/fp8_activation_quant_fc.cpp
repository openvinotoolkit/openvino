// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fp8_activation_quant_fc.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape_util.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

bool isFp8(const ov::element::Type& type) {
    return any_of(type, ov::element::f8e4m3, ov::element::f8e5m2);
}

std::optional<double> scalarConstant(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    if (!constant || ov::shape_size(constant->get_shape()) != 1 || !constant->get_element_type().is_real()) {
        return std::nullopt;
    }
    return constant->cast_vector<double>()[0];
}

// For Multiply(data, scalar constant) returns {data, scalar}
std::optional<std::pair<ov::Output<ov::Node>, double>> scalarMultiply(const ov::Output<ov::Node>& output) {
    const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(output.get_node_shared_ptr());
    if (!multiply) {
        return std::nullopt;
    }
    for (size_t i = 0; i < 2; i++) {
        if (const auto value = scalarConstant(multiply->input_value(i))) {
            return std::make_pair(multiply->input_value(1 - i), *value);
        }
    }
    return std::nullopt;
}

constexpr double f16MinNormal = 6.103515625e-05;
constexpr double f16Max = 65504.0;

// The value must survive as a scalar constant of the given precision without losing its range.
bool isRepresentable(double value, const ov::element::Type& type) {
    if (!std::isfinite(value) || value == 0.0) {
        return false;
    }
    if (type == ov::element::f16) {
        // normal f16 range: [2^-14, 65504]
        const double a = std::fabs(value);
        return a >= f16MinNormal && a <= f16Max;
    }
    return std::fabs(value) <= static_cast<double>(std::numeric_limits<float>::max()) &&
           std::fabs(value) >= static_cast<double>(std::numeric_limits<float>::min());
}

}  // namespace

Fp8ActivationQuantizationFC::Fp8ActivationQuantizationFC(bool useStaticScale) {
    MATCHER_SCOPE(Fp8ActivationQuantizationFC);
    auto fc_m = ov::pass::pattern::wrap_type<ov::op::internal::FullyConnectedCompressed>();

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto fc = ov::as_type_ptr<ov::op::internal::FullyConnectedCompressed>(m.get_match_root());
        if (!fc || transformation_callback(fc) || !isFp8(fc->get_input_element_type(1))) {
            return false;
        }

        // Walk up from the FC src through the dequantization: scalar Multiplies and float Converts, up to the
        // Convert from fp8 that ends the decomposed FakeConvert.
        ov::Output<ov::Node> current = fc->input_value(0);
        double dequantScale = 1.0;
        std::vector<std::shared_ptr<ov::Node>> dequantOps;
        std::optional<ov::Output<ov::Node>> fp8Tensor;
        constexpr size_t maxDepth = 8;
        for (size_t i = 0; i < maxDepth && !fp8Tensor; i++) {
            const auto node = current.get_node_shared_ptr();
            if (const auto mul = scalarMultiply(current)) {
                dequantScale *= mul->second;
                current = mul->first;
            } else if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
                const auto inType = convert->get_input_element_type(0);
                if (isFp8(inType)) {
                    fp8Tensor = convert->input_value(0);
                } else if (inType.is_real() && convert->get_destination_type().is_real()) {
                    current = convert->input_value(0);
                } else {
                    return false;
                }
            } else {
                return false;
            }
            dequantOps.push_back(node);
        }
        if (!fp8Tensor) {
            return false;
        }

        if (useStaticScale) {
            // FC(q * d) == FC(q) * d with the bias divided by d
            const auto outType = fc->get_output_element_type(0);
            if (!isRepresentable(dequantScale, outType)) {
                return false;
            }
            auto args = fc->input_values();
            args[0] = *fp8Tensor;
            const auto& bias = fc->input_value(2);
            if (bias.get_element_type() != ov::element::dynamic && ov::shape_size(bias.get_shape()) != 0) {
                const auto biasConst = ov::as_type_ptr<ov::op::v0::Constant>(bias.get_node_shared_ptr());
                if (!biasConst) {
                    return false;
                }
                auto values = biasConst->cast_vector<double>();
                for (auto& v : values) {
                    v /= dequantScale;
                    // neither overflow nor underflow (a non-zero bias must not become zero or subnormal)
                    if (!std::isfinite(v) || (v != 0.0 && !isRepresentable(v, bias.get_element_type()))) {
                        return false;
                    }
                }
                args[2] = ov::op::v0::Constant::create(bias.get_element_type(), bias.get_shape(), values);
            }
            const auto newFc = fc->clone_with_new_inputs(args);
            if (newFc->get_output_element_type(0) != outType) {
                return false;
            }
            const auto dequantize = std::make_shared<ov::op::v1::Multiply>(
                newFc,
                ov::op::v0::Constant::create(outType, ov::Shape{}, {dequantScale}));

            // the dequantize Multiply produces the FC output, so it keeps the FC name
            newFc->set_friendly_name(fc->get_friendly_name() + "/fp8");
            dequantize->set_friendly_name(fc->get_friendly_name());
            dequantOps.push_back(fc);
            ov::copy_runtime_info(dequantOps, {newFc, dequantize});
            ov::replace_node(fc, dequantize);
            return true;
        }

        // Dynamic: x -> Multiply(s) -> Clamp -> Convert(f8) is replaced by x * (s * d)
        const auto toFp8 = ov::as_type_ptr<ov::op::v0::Convert>(fp8Tensor->get_node_shared_ptr());
        if (!toFp8) {
            return false;
        }
        const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(toFp8->get_input_node_shared_ptr(0));
        if (!clamp) {
            return false;
        }
        const auto quantize = scalarMultiply(clamp->input_value(0));
        if (!quantize) {
            return false;
        }
        ov::Output<ov::Node> src = quantize->first;
        const double scale = quantize->second * dequantScale;
        NodeVector newOps;
        if (std::fabs(scale - 1.0) > 1e-6) {
            if (!src.get_element_type().is_real() || !isRepresentable(scale, src.get_element_type())) {
                return false;
            }
            src = std::make_shared<ov::op::v1::Multiply>(
                src,
                ov::op::v0::Constant::create(src.get_element_type(), ov::Shape{}, {scale}));
            newOps.push_back(src.get_node_shared_ptr());
        }
        if (src.get_element_type() != fc->get_input_element_type(0)) {
            src = std::make_shared<ov::op::v0::Convert>(src, fc->get_input_element_type(0));
            newOps.push_back(src.get_node_shared_ptr());
        }
        if (!newOps.empty()) {
            ov::copy_runtime_info(dequantOps, newOps);
        }
        fc->input(0).replace_source_output(src);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(fc_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu

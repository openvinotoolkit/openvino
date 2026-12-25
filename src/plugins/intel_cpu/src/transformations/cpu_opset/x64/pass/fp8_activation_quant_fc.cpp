// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fp8_activation_quant_fc.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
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

// For Multiply(data, scalar constant) returns {data, scalar}. The constant must not broadcast the data to a higher rank
// (e.g. [M, K] * [1, 1, 1] is [1, M, K]): the Multiply is removed.
std::optional<std::pair<ov::Output<ov::Node>, double>> scalarMultiply(const ov::Output<ov::Node>& output) {
    const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(output.get_node_shared_ptr());
    if (!multiply) {
        return std::nullopt;
    }
    for (size_t i = 0; i < 2; i++) {
        const auto value = scalarConstant(multiply->input_value(i));
        const auto& data = multiply->input_value(1 - i);
        if (!value) {
            continue;
        }
        const auto dataRank = data.get_partial_shape().rank();
        if (dataRank.is_dynamic() ||
            static_cast<int64_t>(multiply->input_value(i).get_shape().size()) > dataRank.get_length()) {
            return std::nullopt;
        }
        return std::make_pair(data, *value);
    }
    return std::nullopt;
}

// A real-to-real Convert that keeps every value: same type, f64, or f16 / bf16 to f32. A narrowing Convert may round,
// underflow or overflow, which the FC would not reproduce once the chain is removed.
bool isValuePreservingConvert(const ov::element::Type& from, const ov::element::Type& to) {
    return from.is_real() && (to == from || to == ov::element::f64 ||
                              (any_of(from, ov::element::f16, ov::element::bf16) && to == ov::element::f32));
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

// A pattern node of type T with the given number of inputs: `first`, then any
template <typename T>
std::shared_ptr<ov::Node> withInputs(const ov::Output<ov::Node>& first,
                                     size_t inputs,
                                     const ov::pass::pattern::op::Predicate& predicate) {
    ov::OutputVector args{first};
    for (size_t i = 1; i < inputs; i++) {
        args.emplace_back(ov::pass::pattern::any_input());
    }
    return ov::pass::pattern::wrap_type<T>(args, predicate);
}

// The "user_data" prefix makes the IR serializer keep a custom rt_info entry (as a string): the model cache keeps it
constexpr const char* fp8StaticSrcQuantizationKey = "user_data_fp8_static_src_quantization";

}  // namespace

namespace {

// The IEEE bits of a float as a hexadecimal integer: an exact round trip that does not depend on the locale
std::string floatBitsToHex(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::array<char, 16> buffer{};
    const auto [end, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), bits, 16);
    OPENVINO_ASSERT(ec == std::errc(), "fp8 static src quantization: can't encode a scale");
    return {buffer.data(), end};
}

std::optional<float> hexToFloatBits(const std::string& text) {
    uint32_t bits = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), bits, 16);
    if (ec != std::errc() || end != text.data() + text.size() || text.empty()) {
        return std::nullopt;
    }
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

// "<type>;<scale>;<dequantScale>", the floats as the hexadecimal integers of their IEEE bits
void setFp8StaticSrcQuantization(const std::shared_ptr<ov::Node>& fc, const Fp8StaticSrcQuantization& quantization) {
    fc->get_rt_info()[fp8StaticSrcQuantizationKey] = quantization.type.get_type_name() + ";" +
                                                     floatBitsToHex(quantization.scale) + ";" +
                                                     floatBitsToHex(quantization.dequantScale);
}

std::optional<Fp8StaticSrcQuantization> getFp8StaticSrcQuantization(const std::shared_ptr<const ov::Node>& fc) {
    const auto& rtInfo = fc->get_rt_info();
    const auto it = rtInfo.find(fp8StaticSrcQuantizationKey);
    if (it == rtInfo.end()) {
        return std::nullopt;
    }
    std::istringstream stream(it->second.as<std::string>());
    std::string type;
    std::string scale;
    std::string dequantScale;
    if (!std::getline(stream, type, ';') || !std::getline(stream, scale, ';') || !std::getline(stream, dequantScale)) {
        return std::nullopt;
    }
    const auto scaleValue = hexToFloatBits(scale);
    const auto dequantScaleValue = hexToFloatBits(dequantScale);
    if (!scaleValue || !dequantScaleValue) {
        return std::nullopt;
    }
    Fp8StaticSrcQuantization quantization{ov::element::dynamic, *scaleValue, *dequantScaleValue};
    try {
        quantization.type = ov::element::Type(type);
    } catch (const ov::AssertFailure&) {
        // not an element type name
        return std::nullopt;
    }
    if (!isFp8(quantization.type) || !std::isfinite(quantization.scale) || quantization.scale == 0.0F ||
        !std::isfinite(quantization.dequantScale) || quantization.dequantScale == 0.0F) {
        return std::nullopt;
    }
    return quantization;
}

Fp8ActivationQuantizationFC::Fp8ActivationQuantizationFC(bool useStaticScale) {
    MATCHER_SCOPE(Fp8ActivationQuantizationFC);
    using namespace ov::pass::pattern;

    // The quantization part of the decomposed FakeConvert, up to the Convert from fp8:
    //   x -> Multiply(s) -> Clamp -> Convert(f8) -> Convert
    auto x_m = any_input();
    auto s_m = wrap_type<ov::op::v0::Constant>([](const Output<Node>& output) {
        return scalarConstant(output).has_value();
    });
    auto quantize_m = wrap_type<ov::op::v1::Multiply>({x_m, s_m}, [](const Output<Node>& output) {
        return scalarMultiply(output).has_value();
    });
    auto clamp_m = wrap_type<ov::op::v0::Clamp>({quantize_m});
    auto toFp8_m =
        wrap_type<ov::op::v0::Convert>({clamp_m}, type_matches_any({ov::element::f8e4m3, ov::element::f8e5m2}));
    auto fromFp8_m = wrap_type<ov::op::v0::Convert>({toFp8_m});

    // FC with fp8 weights (its 5 inputs: src, weights, bias, weights scales and zero points). A Slice between the
    // dequantization and the FC (e.g. the last token slice of GenAI before lm_head) is kept on the unquantized src,
    // only when neither the Slice nor its src is shared. The dequantization between the Convert from fp8 and the FC is
    // walked in the callback: the number and the order of its scalar Multiplies / Converts vary (ActivationsScaling
    // scale-down, precision Converts).
    auto sliceSrc_m = any_input(consumers_count(1));
    const auto sliceConsumers = consumers_count(1);
    auto fcSrc_m = std::make_shared<ov::pass::pattern::op::Or>(
        OutputVector{withInputs<ov::op::v8::Slice>(sliceSrc_m, 4, sliceConsumers),
                     withInputs<ov::op::v8::Slice>(sliceSrc_m, 5, sliceConsumers),
                     withInputs<ov::op::v1::StridedSlice>(sliceSrc_m, 3, sliceConsumers),
                     withInputs<ov::op::v1::StridedSlice>(sliceSrc_m, 4, sliceConsumers),
                     any_input()});
    const ov::pass::pattern::op::Predicate fp8Weights([](const Output<Node>& output) {
        return isFp8(output.get_node()->get_input_element_type(1));
    });
    auto fc_m = withInputs<ov::op::internal::FullyConnectedCompressed>(fcSrc_m, 5, fp8Weights);

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto fc = ov::as_type_ptr<ov::op::internal::FullyConnectedCompressed>(m.get_match_root());
        if (!fc || transformation_callback(fc)) {
            return false;
        }
        const auto& pm = m.get_pattern_value_map();
        // the input whose source is replaced by the unquantized src: the src of the Slice, or of the FC
        const auto srcInput = pm.count(sliceSrc_m) ? fc->get_input_node_shared_ptr(0)->input(0) : fc->input(0);

        // Walk up from the FC src through the dequantization (scalar Multiplies, value preserving Converts) to the
        // Convert from fp8. maxDepth only bounds the walk.
        ov::Output<ov::Node> current = srcInput.get_source_output();
        double dequantScale = 1.0;
        std::vector<std::shared_ptr<ov::Node>> dequantOps;
        std::optional<ov::Output<ov::Node>> fromFp8;
        constexpr size_t maxDepth = 8;
        for (size_t i = 0; i < maxDepth && !fromFp8; i++) {
            const auto node = current.get_node_shared_ptr();
            if (const auto mul = scalarMultiply(current)) {
                dequantScale *= mul->second;
                current = mul->first;
            } else if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
                const auto inType = convert->get_input_element_type(0);
                if (isFp8(inType)) {
                    fromFp8 = current;
                } else if (isValuePreservingConvert(inType, convert->get_destination_type())) {
                    current = convert->input_value(0);
                } else {
                    return false;
                }
            } else {
                return false;
            }
            dequantOps.push_back(node);
        }
        if (!fromFp8) {
            return false;
        }
        Matcher quantization_m(fromFp8_m);
        if (!quantization_m.match(*fromFp8)) {
            return false;
        }
        const auto& qpm = quantization_m.get_pattern_value_map();
        // the dequantization starts in the x precision (as FakeConvertDecomposition makes it): a Convert of x to a
        // narrower type, without the Clamp of x * s, could overflow
        if (fromFp8->get_element_type() != qpm.at(x_m).get_element_type()) {
            return false;
        }

        // x -> Multiply(s) -> Clamp -> Convert(f8): the quantization part of the decomposed FakeConvert
        struct Quantization {
            ov::Output<ov::Node> x;
            double scale;
            ov::element::Type type;
            // The Clamp of the decomposed FakeConvert is the fp8 range: the saturation, which the quantization by the
            // FC does itself (empty). A Clamp inside the fp8 range also clips outliers: it is kept on x, as
            // Clamp(x * s, lo, hi) == Clamp(x, lo / s, hi / s) * s for s > 0.
            std::optional<std::pair<double, double>> xClamp;
        };
        const auto quantization = [&]() -> std::optional<Quantization> {
            const auto& x = qpm.at(x_m);
            const double scale = *scalarConstant(qpm.at(s_m));
            const auto type = qpm.at(toFp8_m).get_element_type();
            const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(qpm.at(clamp_m).get_node_shared_ptr());
            const double fp8Max = type == ov::element::f8e4m3 ? 448.0 : 57344.0;
            const double eps = fp8Max * 1e-6;
            const double lo = clamp->get_min();
            const double hi = clamp->get_max();
            // beyond the fp8 range the Convert to fp8 is not a saturation the FC could reproduce
            if (lo < -fp8Max - eps || hi > fp8Max + eps) {
                return std::nullopt;
            }
            if (lo <= -fp8Max + eps && hi >= fp8Max - eps) {
                return Quantization{x, scale, type, std::nullopt};
            }
            // the bounds of the Clamp on x must keep their value in the x precision
            const auto xType = x.get_element_type();
            const auto representable = [&](double v) {
                return v == 0.0 || isRepresentable(v, xType);
            };
            if (!(scale > 0.0) || !xType.is_real() || !representable(lo / scale) || !representable(hi / scale)) {
                return std::nullopt;
            }
            return Quantization{x, scale, type, std::make_pair(lo / scale, hi / scale)};
        }();
        if (!quantization) {
            return false;
        }

        // x -> Multiply(s) -> Clamp -> Convert(f8) -> ... -> FC is replaced by x [-> Clamp] [* (s * d)] -> FC. With
        // rescale, the Multiply is added unless s * d == 1 up to the rounding of the src precision (the usual case
        // without ActivationsScaling). Returns false if nothing changed.
        const auto rewireToUnquantizedSrc = [&](const Quantization& q, bool rescale) {
            ov::Output<ov::Node> src = q.x;
            const double scale = q.scale * dequantScale;
            NodeVector newOps;
            const auto srcType = src.get_element_type();
            // e.g. f16: 1 / s rounded to f16 makes s * d differ from 1 by up to 2^-11
            double tolerance = 1e-6;
            if (srcType == ov::element::f16) {
                tolerance = 0x1p-10;
            } else if (srcType == ov::element::bf16) {
                tolerance = 0x1p-7;
            }
            const bool multiply = rescale && std::fabs(scale - 1.0) > tolerance;
            if (multiply && (!srcType.is_real() || !isRepresentable(scale, srcType))) {
                return false;
            }
            if (q.xClamp) {
                src = std::make_shared<ov::op::v0::Clamp>(src, q.xClamp->first, q.xClamp->second);
                newOps.push_back(src.get_node_shared_ptr());
            }
            if (multiply) {
                src =
                    std::make_shared<ov::op::v1::Multiply>(src,
                                                           ov::op::v0::Constant::create(srcType, ov::Shape{}, {scale}));
                newOps.push_back(src.get_node_shared_ptr());
            }
            if (src.get_element_type() != srcInput.get_element_type()) {
                src = std::make_shared<ov::op::v0::Convert>(src, srcInput.get_element_type());
                newOps.push_back(src.get_node_shared_ptr());
            }
            if (!newOps.empty()) {
                ov::copy_runtime_info(dequantOps, newOps);
            }
            srcInput.replace_source_output(src);
            return true;
        };

        // Static: the FC src is x, the FC quantizes it with the fixed multiplier s and dequantizes the matmul result
        // with d (which includes the scale-down Multiplies, if any), both kept as f32 in its rt_info.
        if (useStaticScale && isRepresentable(dequantScale, ov::element::f32) &&
            isRepresentable(quantization->scale, ov::element::f32)) {
            rewireToUnquantizedSrc(*quantization, false);
            setFp8StaticSrcQuantization(
                fc,
                {quantization->type, static_cast<float>(quantization->scale), static_cast<float>(dequantScale)});
            return true;
        }

        // Dynamic, or static scales the FC can't keep: the FakeConvert is removed, the FC quantizes per token
        return rewireToUnquantizedSrc(*quantization, true);
    };

    auto m = std::make_shared<Matcher>(fc_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "kv_cache_compressed.hpp"

#include <limits>

#include "../util.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/dynamic_quantize.hpp"

namespace opp = ov::pass::pattern;
namespace {
constexpr auto g_key_cache_name = "key";
constexpr auto g_value_cache_name = "value";
constexpr auto g_past_name = "past_key_values";
constexpr auto g_present_name = "present";

size_t get_kv_embedding_index(bool is_key, bool v_tensors_transposed) {
    if (is_key) {
        return 3u;
    }
    return v_tensors_transposed ? 2u : 3u;
}

bool isKey(const std::string& n) {
    return n.find(g_key_cache_name) != std::string::npos;
}

std::string cacheName(bool is_key) {
    return is_key ? g_key_cache_name : g_value_cache_name;
}

// ── V2 helper functions (ONNX DynamicQuantizeLinear style) ────────────────────

std::shared_ptr<ov::Node> find_min_value(const ov::Output<ov::Node>& input, size_t reduce_axes) {
    const auto& input_min = std::make_shared<ov::op::v1::ReduceMin>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {reduce_axes}),
        true);
    const auto& zero_node = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0});
    return std::make_shared<ov::op::v1::Minimum>(zero_node, input_min);
}

std::shared_ptr<ov::Node> find_max_value(const ov::Output<ov::Node>& input, size_t reduce_axes) {
    const auto& input_max = std::make_shared<ov::op::v1::ReduceMax>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {reduce_axes}),
        true);
    const auto& zero_node = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0});
    return std::make_shared<ov::op::v1::Maximum>(zero_node, input_max);
}

std::shared_ptr<ov::Node> quantize_linear(ov::Output<ov::Node> x,
                                          ov::Output<ov::Node> x_span,
                                          ov::Output<ov::Node> quant_range_span,
                                          ov::Output<ov::Node> y_zero_point) {
    const auto& x_scaled =
        std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v1::Multiply>(x, quant_range_span), x_span);
    const auto& x_rounded = std::make_shared<ov::op::v5::Round>(x_scaled, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
    const auto& y_zero_point_f32 = std::make_shared<ov::op::v0::Convert>(y_zero_point, ov::element::f32);
    const auto& result_shifted = std::make_shared<ov::op::v1::Add>(x_rounded, y_zero_point_f32);
    const auto& result_clamped = std::make_shared<ov::op::v0::Clamp>(result_shifted, 0, 255);
    return std::make_shared<ov::op::v0::Convert>(result_clamped, ov::element::u8);
}

ov::OutputVector dynamic_quantize_linear(std::shared_ptr<ov::Node> input, size_t reduction_axe) {
    const auto& x = input;
    // quantization range for uint8 is [0, 255] per ONNX DynamicQuantizeLinear spec
    const auto& quant_range_min = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0});
    const auto& quant_range_max = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {255});
    const auto& quant_range_span = std::make_shared<ov::op::v1::Subtract>(quant_range_max, quant_range_min);

    const auto& x_max = find_max_value(x, reduction_axe);
    const auto& x_min = find_min_value(x, reduction_axe);
    const auto& x_span = std::make_shared<ov::op::v1::Subtract>(x_max, x_min);
    const auto& y_scale = std::make_shared<ov::op::v1::Divide>(x_span, quant_range_span);
    // ONNX spec: intermediate_zero_point = qmin - min(x) / y_scale
    // Note: this is qmin - (x_min / y_scale), NOT (qmin - x_min) / y_scale
    const auto& x_min_div_scale = std::make_shared<ov::op::v1::Divide>(x_min, y_scale);
    const auto& intermediate_zero_point =
        std::make_shared<ov::op::v5::Round>(std::make_shared<ov::op::v1::Subtract>(quant_range_min, x_min_div_scale),
                                            ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
    const auto& y_zero_point =
        std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v0::Clamp>(intermediate_zero_point, 0, 255),
                                              ov::element::u8);

    const auto& y = quantize_linear(x, x_span, quant_range_span, y_zero_point);
    return {y, y_scale, y_zero_point};
}

// ── V3 helper function (compiler pattern style) ──────────────────────────────

ov::OutputVector dynamic_quantize_linear_v3(const ov::Output<ov::Node>& input,
                                            size_t reduction_axis,
                                            const std::string& name_prefix,
                                            const ov::npuw::util::DynamicQuantStorageTypes& storage_types) {
    auto make_name = [&name_prefix](const std::string& suffix) {
        return name_prefix + "/" + suffix;
    };

    auto reduceAxis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {reduction_axis});
    auto cst_255 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {255.0f});
    auto cst_inv255 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f / 255.0f});
    auto cst_zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.0f});

    auto reduceMin = std::make_shared<ov::op::v1::ReduceMin>(input, reduceAxis, true);
    reduceMin->set_friendly_name(make_name("ReduceMin"));

    auto reduceMax = std::make_shared<ov::op::v1::ReduceMax>(input, reduceAxis, true);
    reduceMax->set_friendly_name(make_name("ReduceMax"));

    auto minClamped = std::make_shared<ov::op::v0::Clamp>(reduceMin, std::numeric_limits<float>::lowest(), 0.0);
    minClamped->set_friendly_name(make_name("Clamp_min"));

    auto maxClamped = std::make_shared<ov::op::v0::Clamp>(reduceMax, 0.0, std::numeric_limits<float>::max());
    maxClamped->set_friendly_name(make_name("Clamp_max"));

    auto subtractSpan = std::make_shared<ov::op::v1::Subtract>(maxClamped, minClamped);
    subtractSpan->set_friendly_name(make_name("Subtract_span"));

    auto multiplyScale = std::make_shared<ov::op::v1::Multiply>(subtractSpan, cst_inv255);
    multiplyScale->set_friendly_name(make_name("Multiply_scale"));

    auto multiplyInput = std::make_shared<ov::op::v1::Multiply>(input, cst_255);
    multiplyInput->set_friendly_name(make_name("Multiply_input_255"));

    auto minNegated = std::make_shared<ov::op::v1::Subtract>(cst_zero, minClamped);
    minNegated->set_friendly_name(make_name("Negate_min"));

    auto zpFloat = std::make_shared<ov::op::v1::Divide>(minNegated, multiplyScale);
    zpFloat->set_friendly_name(make_name("Divide_min_by_scale"));

    auto divideSpan = std::make_shared<ov::op::v1::Divide>(multiplyInput, subtractSpan);
    divideSpan->set_friendly_name(make_name("Divide_span"));

    auto roundZp = std::make_shared<ov::op::v5::Round>(zpFloat, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
    roundZp->set_friendly_name(make_name("Round_zp"));

    auto roundSpan = std::make_shared<ov::op::v5::Round>(divideSpan, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
    roundSpan->set_friendly_name(make_name("Round_span"));

    auto clampZp = std::make_shared<ov::op::v0::Clamp>(roundZp, 0.0, 255.0);
    clampZp->set_friendly_name(make_name("Clamp_zp"));

    auto addQuant = std::make_shared<ov::op::v1::Add>(roundSpan, clampZp);
    addQuant->set_friendly_name(make_name("Add_quant"));

    auto clampOutput = std::make_shared<ov::op::v0::Clamp>(addQuant, 0.0, 255.0);
    clampOutput->set_friendly_name(make_name("Clamp_output"));

    auto convertZp = std::make_shared<ov::op::v0::Convert>(clampZp, storage_types.zero_point_type);
    convertZp->set_friendly_name(make_name("Convert_zp"));

    auto convertOutput = std::make_shared<ov::op::v0::Convert>(clampOutput, storage_types.quantized_data_type);
    convertOutput->set_friendly_name(make_name("Convert_output"));

    std::shared_ptr<ov::Node> scaleOutput = multiplyScale;
    if (storage_types.scale_type != ov::element::f32) {
        auto convertScale = std::make_shared<ov::op::v0::Convert>(multiplyScale, storage_types.scale_type);
        convertScale->set_friendly_name(make_name("Convert_scale"));
        scaleOutput = convertScale;
    }

    return {convertOutput->output(0), scaleOutput->output(0), convertZp->output(0)};
}

}  // anonymous namespace

// ── V2: ONNX DynamicQuantizeLinear style, u8 [0, 255] ────────────────────────

ov::npuw::DecomposeDynamicQuantize2::DecomposeDynamicQuantize2(bool v_tensors_transposed) {
    auto dynamic_quantize = opp::wrap_type<ov::op::internal::DynamicQuantize>({opp::any_input()});
    auto callback = [=](opp::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto dq_ptr = node_to_output.at(dynamic_quantize).get_node_shared_ptr();

        // This pass only handles asymmetric u8 (ONNX DynamicQuantizeLinear style).
        // Symmetric or non-u8 nodes are handled by other passes.
        auto dq_node = ov::as_type_ptr<ov::op::internal::DynamicQuantize>(dq_ptr);
        const auto& attrs = dq_node->get_attrs();
        if (attrs.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric ||
            attrs.quantization_dt != ov::element::u8)
            return false;

        LOG_DEBUG("Found DynamicQuantize : " << dq_ptr->get_friendly_name() << " decomposing");
        LOG_BLOCK();

        const auto reduction_axis = get_kv_embedding_index(isKey(dq_ptr->get_friendly_name()), v_tensors_transposed);

        auto dq_input = dq_ptr->input_value(0);
        auto has_zp = dq_ptr->outputs().size() == 3;

        auto dq_results = dynamic_quantize_linear(dq_input.get_node_shared_ptr(), reduction_axis);

        dq_ptr->output(0).replace(dq_results[0]);
        dq_ptr->output(1).replace(dq_results[1]);
        if (has_zp) {
            dq_ptr->output(2).replace(dq_results[2]);
        }

        return true;
    };

    register_matcher(std::make_shared<opp::Matcher>(dynamic_quantize, "DecomposeDynamicQuantize"), callback);
}

// ── V3: compiler pattern style, i8 [-128, 127] ───────────────────────────────

ov::npuw::DecomposeDynamicQuantize3::DecomposeDynamicQuantize3(bool v_tensors_transposed) {
    auto dynamic_quantize = opp::wrap_type<ov::op::internal::DynamicQuantize>({opp::any_input()});
    auto callback = [=](opp::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto dq_ptr = node_to_output.at(dynamic_quantize).get_node_shared_ptr();

        auto dq_node = ov::as_type_ptr<ov::op::internal::DynamicQuantize>(dq_ptr);
        const auto& attrs = dq_node->get_attrs();

        if (attrs.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric ||
            attrs.quantization_dt != ov::element::i8) {
            return false;
        }

        const auto storage_types = ov::npuw::util::resolve_dynamic_quant_storage_types(
            ov::npuw::util::DynamicQuantDecomposeMode::CompilerPatternI8,
            false,
            attrs.quantization_dt,
            attrs.scale_dt);

        LOG_DEBUG("Found DynamicQuantize : " << dq_ptr->get_friendly_name() << " decomposing");
        LOG_BLOCK();

        const auto reduction_axis = get_kv_embedding_index(isKey(dq_ptr->get_friendly_name()), v_tensors_transposed);

        auto dq_input = dq_ptr->input_value(0);
        auto has_zp = dq_ptr->outputs().size() == 3;

        auto dq_results =
            dynamic_quantize_linear_v3(dq_input, reduction_axis, dq_ptr->get_friendly_name(), storage_types);

        dq_ptr->output(0).replace(dq_results[0]);
        dq_ptr->output(1).replace(dq_results[1]);
        if (has_zp) {
            dq_ptr->output(2).replace(dq_results[2]);
        }

        return true;
    };

    register_matcher(std::make_shared<opp::Matcher>(dynamic_quantize, "DecomposeDynamicQuantize"), callback);
}

// ── V1: handcrafted, i8 [-127, 127] / i4 [-7, 7], symmetric or asymmetric ──────

ov::npuw::DecomposeDynamicQuantize::DecomposeDynamicQuantize(bool v_tensors_transposed) {
    auto dynamic_quantize = opp::wrap_type<ov::op::internal::DynamicQuantize>({opp::any_input()});

    auto callback = [=](opp::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto dq_ptr = node_to_output.at(dynamic_quantize).get_node_shared_ptr();

        // DecomposeDynamicQuantize2 (asymmetric u8) runs first in the pass manager.
        // This pass handles whatever remains — dispatch on quantization_dt for the output range.
        auto dq_node = ov::as_type_ptr<ov::op::internal::DynamicQuantize>(dq_ptr);
        const auto& attrs = dq_node->get_attrs();

        const auto quant_dt = attrs.quantization_dt;
        float quant_max, quant_min;
        if (quant_dt == ov::element::i8) {
            quant_max = 127.0f;
            quant_min = -127.0f;
        } else if (quant_dt == ov::element::i4) {
            quant_max = 7.0f;
            quant_min = -7.0f;
        } else {
            LOG_WARN("DecomposeDynamicQuantize: unsupported dtype " << quant_dt);
            return false;
        }

        LOG_DEBUG("Found DynamicQuantize : " << dq_ptr->get_friendly_name() << " decomposing");
        LOG_BLOCK();

        // dequantize k and v caches in different layouts
        const auto reduction_axis = get_kv_embedding_index(isKey(dq_ptr->get_friendly_name()), v_tensors_transposed);

        auto dq_input = dq_ptr->input_value(0);
        auto has_zp = dq_ptr->outputs().size() == 3;

        // Asymmetric spans the whole [quant_min, quant_max] grid, symmetric uses [-quant_max, quant_max]
        // around 0 and its scale only has to cover max(|x|).
        const float quant_span = has_zp ? quant_max - quant_min : quant_max;
        auto cst_0 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f / quant_span});

        auto set_friendly_name = [&dq_ptr](auto node, auto name) {
            node->set_friendly_name(dq_ptr->get_friendly_name() + "/" + name);
        };

        // --- Compute min and max per token using reduction dim ---
        auto reduce_min = std::make_shared<ov::op::v1::ReduceMin>(
            dq_input,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {reduction_axis}),  // axis = feature dim D
            true);                                                                           // keepdims

        set_friendly_name(reduce_min, "ReduceMin");

        auto reduce_max = std::make_shared<ov::op::v1::ReduceMax>(
            dq_input,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {reduction_axis}),  // axis = feature dim D
            true);

        set_friendly_name(reduce_max, "ReduceMax");

        // --- Compute range and scale ---
        // Asymmetric: lo = min(x, 0), hi = max(x, 0), scale = (hi - lo) / (quant_max - quant_min) and
        // zp = round(quant_min - lo / scale), so lo maps to quant_min and hi to quant_max (EISW-242001).
        // The range has to contain 0: otherwise zp leaves the integer range for a token whose values are
        // far from 0 relative to their spread, e.g. [10, 11] would need zp = -1270 and clips.
        // Symmetric: no zero-point, values map to [-quant_max, quant_max] around 0, so the scale has to
        // cover the largest magnitude: scale = max(|min|, |max|) / quant_max. With (max - min) a token
        // with values of one sign would clip, e.g. [1, 2] would dequantize to [1, 1].
        // Neither uses min / max clamped to the integer range: that would clip every value beyond
        // +-quant_max (e.g. +-7 for i4, +-127 for i8).
        auto cst_zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
        std::shared_ptr<ov::Node> range, range_lo;
        if (has_zp) {
            range_lo = std::make_shared<ov::op::v1::Minimum>(reduce_min, cst_zero);
            auto range_hi = std::make_shared<ov::op::v1::Maximum>(reduce_max, cst_zero);
            set_friendly_name(range_lo, "range_lo");
            set_friendly_name(range_hi, "range_hi");
            range = std::make_shared<ov::op::v1::Subtract>(range_hi, range_lo);  // hi - lo
            set_friendly_name(range, "subtract_range");
        } else {
            auto abs_min = std::make_shared<ov::op::v0::Abs>(reduce_min);
            auto abs_max = std::make_shared<ov::op::v0::Abs>(reduce_max);
            set_friendly_name(abs_min, "abs_min");
            set_friendly_name(abs_max, "abs_max");
            range = std::make_shared<ov::op::v1::Maximum>(abs_min, abs_max);  // max(|min|, |max|)
            set_friendly_name(range, "max_abs");
        }
        auto scale_raw = std::make_shared<ov::op::v1::Multiply>(range, cst_0);  // scale = range / quant_span
        set_friendly_name(scale_raw, "scale_raw");

        // An all-zero token has range 0: use scale 1 instead of dividing 0 by 0. Any scale restores it
        // exactly, its codes are all equal to the zero-point.
        auto cst_one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
        auto zero_range = std::make_shared<ov::op::v1::Equal>(range, cst_zero);
        set_friendly_name(zero_range, "zero_range");
        auto scale = std::make_shared<ov::op::v1::Select>(zero_range, cst_one, scale_raw);
        set_friendly_name(scale, "scale");

        auto scale_converted = std::make_shared<ov::op::v0::Convert>(scale, ov::element::f32);
        set_friendly_name(scale_converted, "scale_converted");

        std::shared_ptr<ov::Node> zp, zp_clamped;
        if (has_zp) {
            // --- Compute zero-point ---
            // zp = round(quant_min - lo / scale), then clamp to [quant_min, quant_max]
            auto lo_div_scale = std::make_shared<ov::op::v1::Divide>(range_lo, scale);  // lo / scale
            set_friendly_name(lo_div_scale, "Zp/Divide");

            auto cst_quant_min = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {quant_min});
            auto zp_float = std::make_shared<ov::op::v1::Subtract>(cst_quant_min, lo_div_scale);
            set_friendly_name(zp_float, "Zp/Subtract");

            auto zp_rounded = std::make_shared<ov::op::v5::Round>(zp_float, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
            set_friendly_name(zp_rounded, "Zp/Round");

            zp_clamped = std::make_shared<ov::op::v0::Clamp>(zp_rounded, quant_min, quant_max);
            set_friendly_name(zp_clamped, "Zp/Clamp");

            zp = std::make_shared<ov::op::v0::Convert>(zp_clamped, ov::element::i8);  // int8 zero-point
            set_friendly_name(zp, "Zp/Convert");
        }

        // --- Quantize input ---
        auto normalized = std::make_shared<ov::op::v1::Divide>(dq_input, scale);  // input / scale
        set_friendly_name(normalized, "Divide");

        auto rounded = std::make_shared<ov::op::v5::Round>(normalized, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
        set_friendly_name(rounded, "Round");

        std::shared_ptr<ov::Node> with_zp = rounded;
        if (has_zp) {
            with_zp = std::make_shared<ov::op::v1::Add>(rounded, zp_clamped);  // add zero-point
            set_friendly_name(with_zp, "ZP/Add");
        }
        auto quantized_clamped = std::make_shared<ov::op::v0::Clamp>(with_zp, quant_min, quant_max);
        set_friendly_name(quantized_clamped, "Clamp2");

        // TODO: this convert might be optional???
        auto quantized_output = std::make_shared<ov::op::v0::Convert>(quantized_clamped, quant_dt);
        set_friendly_name(quantized_output, "Convert2");

        // --- Optional: expose outputs ---
        // --- Rewire outputs ---
        dq_ptr->output(0).replace(quantized_output->output(0));
        dq_ptr->output(1).replace(scale_converted->output(0));

        if (has_zp) {
            dq_ptr->output(2).replace(zp->output(0));
        }

        return true;
    };

    register_matcher(std::make_shared<opp::Matcher>(dynamic_quantize, "DecomposeDynamicQuantize"), callback);
}

// inject DynamicQuantize/Dynamic dequantize ops on kv-cache passes before matmuls
void ov::npuw::run_kv_cache_dynamic_quantization_passes(const std::shared_ptr<ov::Model>& model,
                                                        const KVCacheCompressionParams& params,
                                                        bool v_tensors_transposed) {
    //  Validate SDPA patterns and extract key nodes
    auto pattern_nodes_list = ov::npuw::util::find_all_sdpa_pattern_nodes(model);

    if (pattern_nodes_list.empty()) {
        LOG_WARN("Failed to find SDPA pattern nodes in model "
                 << model->get_friendly_name()
                 << ". Will skip past-cache dequantization rewiring and keep present-cache quantization only.");
    }

    auto clear_embedding_index = [v_tensors_transposed](auto shape_node, bool k_tensor) {
        constexpr int64_t k_embedding_index = 3;

        auto kv_shape = shape_node->get_output_partial_shape(0);
        auto embedding_index = k_tensor ? k_embedding_index : (v_tensors_transposed ? 2 : 3);

        std::vector<ov::Dimension> new_dims;
        for (int64_t i = 0; i < kv_shape.rank().get_length(); ++i) {
            if (i == embedding_index) {  // head_dim axis → set to 1
                new_dims.push_back(1);
            } else {
                new_dims.push_back(kv_shape[i]);
            }
        }
        return new_dims;
    };

    auto create_parameter_with_name = [&model](auto precision, auto dims, auto name) {
        auto new_param = std::make_shared<ov::op::v0::Parameter>(precision, dims);
        new_param->set_friendly_name(name);
        new_param->output(0).get_tensor().set_names({name});
        model->add_parameters({new_param});
        return new_param;
    };

    auto create_result_with_name = [&model](auto result_node, auto name) {
        auto new_res = std::make_shared<ov::op::v0::Result>(result_node);
        new_res->set_friendly_name(name);
        new_res->output(0).get_tensor().set_names({name});
        model->add_results({new_res});
    };

    size_t pattern_index = 0;
    auto make_name = [&pattern_index](auto base_name) {
        return base_name + std::string("/") + std::to_string(pattern_index);
    };

    // Shared lambda: create DynamicQuantize node on a given input, expose scale/zp as Results.
    // Returns the DynamicQuantize node and the quantized output the caller wires into the present cache.
    auto create_dynamic_quantize =
        [&make_name, &create_result_with_name, v_tensors_transposed](
            const ov::Output<ov::Node>& dq_input,
            bool is_key,
            const KVCacheCompressionConfig& cfg)
        -> std::pair<std::shared_ptr<ov::op::internal::DynamicQuantize>, ov::Output<ov::Node>> {
        const std::string kv_name = cacheName(is_key);
        const bool is_asym = cfg.quantization_type == KVCacheCompressionConfig::QuantizationType::Asymmetric;
        // WA: the NPU compiler kernel computes a wrong zero-point for asymmetric i8 (zp = (qMin - min) / scale),
        // while its u8 path is correct. Quantize to u8 and shift q and zp by -128, which keeps (q - zp) * scale.
        const bool shift_u8_to_i8 = cfg.fused_op && is_asym && cfg.quantization_dt == ov::element::i8;
        const auto storage_types = ov::npuw::util::resolve_dynamic_quant_storage_types(
            ov::npuw::util::DynamicQuantDecomposeMode::HandcraftedSymmetricI8,
            !is_asym,
            cfg.quantization_dt);

        auto rank = dq_input.get_partial_shape().size();
        std::vector<uint64_t> shape_group_size(rank, 1);
        constexpr auto wholeDim = std::numeric_limits<uint64_t>::max();
        const auto reductionAxis = get_kv_embedding_index(is_key, v_tensors_transposed);
        OPENVINO_ASSERT(reductionAxis < rank, "KV cache DynamicQuantize input rank must be at least 4, got {0}", rank);
        shape_group_size[reductionAxis] = wholeDim;

        ov::op::internal::DynamicQuantize::Attributes dq_config;
        dq_config.quantization_dt = shift_u8_to_i8 ? ov::element::u8 : cfg.quantization_dt;
        dq_config.quantization_type = is_asym ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric
                                              : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        dq_config.scale_dt = ov::element::f32;
        dq_config.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        dq_config.group_sizes = shape_group_size;

        if (is_asym) {
            dq_config.zp_dt = shift_u8_to_i8 ? ov::element::u8 : storage_types.zero_point_type;
        }

        auto kv_dyn_quant = std::make_shared<ov::op::internal::DynamicQuantize>(dq_input, dq_config);
        const auto dq_name = make_name("DynamicQuantize") + "/" + kv_name;
        kv_dyn_quant->set_friendly_name(dq_name);

        auto shift_to_i8 = [&dq_name](const ov::Output<ov::Node>& u8_value,
                                      const std::string& suffix) -> ov::Output<ov::Node> {
            auto as_f16 = std::make_shared<ov::op::v0::Convert>(u8_value, ov::element::f16);
            as_f16->set_friendly_name(dq_name + "/" + suffix + "_to_f16");
            auto offset = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {128.0f});
            auto shifted = std::make_shared<ov::op::v1::Subtract>(as_f16, offset);
            shifted->set_friendly_name(dq_name + "/" + suffix + "_shift");
            auto as_i8 = std::make_shared<ov::op::v0::Convert>(shifted, ov::element::i8);
            as_i8->set_friendly_name(dq_name + "/" + suffix + "_to_i8");
            return as_i8;
        };

        ov::Output<ov::Node> quantized = kv_dyn_quant->output(0);
        if (shift_u8_to_i8) {
            quantized = shift_to_i8(quantized, "q");
        }

        create_result_with_name(kv_dyn_quant->output(1),
                                make_name("DynamicQuantize") + "/" + g_present_name + "/" + kv_name + "/scale");

        if (is_asym) {
            ov::Output<ov::Node> zp = kv_dyn_quant->output(2);
            if (shift_u8_to_i8) {
                zp = shift_to_i8(zp, "zp");
            }
            create_result_with_name(zp, make_name("DynamicQuantize") + "/" + g_present_name + "/" + kv_name + "/zp");
        }

        return {kv_dyn_quant, quantized};
    };

    // helper to recreate dequantization nodes - TODO: probably better to insert Dequantize Node, than decompose it or
    // not.
    auto create_dequant_nodes = [&create_parameter_with_name, &clear_embedding_index, &make_name](
                                    std::shared_ptr<ov::Node> start_node,
                                    std::shared_ptr<ov::Node> concat_node,
                                    bool isKey,
                                    const KVCacheCompressionConfig& cfg) {
        const std::string node_name = isKey ? g_key_cache_name : g_value_cache_name;
        const bool is_asym = cfg.quantization_type == KVCacheCompressionConfig::QuantizationType::Asymmetric;
        const auto storage_types = ov::npuw::util::resolve_dynamic_quant_storage_types(
            ov::npuw::util::DynamicQuantDecomposeMode::HandcraftedSymmetricI8,
            !is_asym,
            cfg.quantization_dt);

        // TODO: adding back slash here kills partitioning - fix that
        auto make_dq_name = [&make_name, &node_name](auto base_name) {
            return make_name("DynamicQuantize") + node_name + "/" + base_name;
        };
        auto make_dq_param_name = [&make_name, &node_name](auto base_name) {
            return make_name("DynamicQuantize") + "/" + g_past_name + "/" + node_name + "/" + base_name;
        };

        // Take snapshot of the ORIGINAL concat edge BEFORE building new nodes.
        std::vector<ov::Input<ov::Node>> concat_consumers;
        for (auto&& consumer : start_node->output(0).get_target_inputs()) {
            if (consumer.get_node() == concat_node.get()) {
                concat_consumers.push_back(consumer);
            }
        }

        LOG_INFO("Found Dequantize for " << node_name << " insertion point after: " << start_node->get_name()
                                         << ") shape: " << start_node->get_shape());

        // reconstruct k and v caches intgeres values  to matmul using one of Dequantize approach
        // use zp on quant/dequant only in case od assym
        std::shared_ptr<ov::Node> fp_subtracted_zp = start_node;
        if (is_asym) {
            //  Subtract zero-point - TODO: share this memory with DynamicQuantize/read/assign?
            auto zp = create_parameter_with_name(storage_types.zero_point_type,
                                                 clear_embedding_index(start_node, isKey),
                                                 make_dq_param_name("zp"));

            // this probably to be optimized by compiler - but for now we need it to avoid types mismatch
            auto converted_zp = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f32);
            converted_zp->set_friendly_name(make_dq_name("zp_convert"));

            fp_subtracted_zp = std::make_shared<ov::op::v1::Subtract>(start_node, converted_zp);
            fp_subtracted_zp->set_friendly_name(make_dq_name("zp_sub"));
        }

        // Multiply by scale
        auto fp_scale = create_parameter_with_name(ov::element::f32,
                                                   clear_embedding_index(fp_subtracted_zp, isKey),
                                                   make_dq_param_name("scale"));

        auto dequantized = std::make_shared<ov::op::v1::Multiply>(fp_subtracted_zp, fp_scale);
        dequantized->set_friendly_name(make_dq_name("scale"));

        // Rewire only the matched concat input and leave unrelated consumers intact.
        for (auto&& concat_consumer : concat_consumers) {
            concat_consumer.replace_source_output(dequantized);
        }
    };

    for (auto&& pattern_nodes : pattern_nodes_list) {
        if (!pattern_nodes.past_key_concat_node) {
            LOG_INFO("NO k-cache concat node");
        }
        if (!pattern_nodes.past_value_concat_node) {
            LOG_INFO("NO v-cache concat node");
        }
        if (!pattern_nodes.past_value_concat_node || !pattern_nodes.past_key_concat_node) {
            LOG_INFO("skipping Dequantization for this pattern:");
            continue;
        }

        create_dequant_nodes(pattern_nodes.past_key_concat_node->input_value(0).get_node_shared_ptr(),
                             pattern_nodes.past_key_concat_node,
                             true,
                             params.key);
        create_dequant_nodes(pattern_nodes.past_value_concat_node->input_value(0).get_node_shared_ptr(),
                             pattern_nodes.past_value_concat_node,
                             false,
                             params.value);

        pattern_index++;
    }

    model->validate_nodes_and_infer_types();

    // For DynamicQuantize we need just to iterate over present.key/values results and insert DynQuante ops
    std::vector<std::shared_ptr<ov::Node>> dq_to_decompose;
    auto original_results = model->get_results();
    for (const auto& result : original_results) {
        auto result_name = result->get_friendly_name();
        LOG_BLOCK();
        LOG_DEBUG("Probing result  for DynamicQuantize: " << result_name);

        auto is_key = ov::npuw::util::isPresentKeyValuesKey(result_name);
        auto is_value = ov::npuw::util::isPresentKeyValuesValue(result_name);

        if (!is_key && !is_value) {
            LOG_DEBUG("Not a key and not a value - SKIP");
            continue;
        }

        if (is_key && is_value) {
            LOG_WARN("Invalid result name for DynamicQuantize: " << result_name);
            continue;
        }

        auto kv_result = result;
        pattern_index = is_key ? is_key.value() : is_value.value();
        auto kv_name = cacheName(is_key.has_value());

        LOG_DEBUG("is a " << kv_name << ": with index=" << pattern_index << ", shape=" << result->get_input_shape(0));

        auto dq_input_value = kv_result->input_value(0);
        auto dq_input_node = dq_input_value.get_node_shared_ptr();

        //  might be a convert layer - that substitute, if no just insert before it
        if (ov::is_type<ov::op::v0::Convert>(dq_input_node) && dq_input_node->get_users().size() == 1) {
            LOG_DEBUG("Bypassing PPP-inserted Convert: " << dq_input_node->get_friendly_name() << " ("
                                                         << dq_input_node->input_value(0).get_element_type() << " -> "
                                                         << dq_input_node->get_element_type() << ")");
            dq_input_value = dq_input_node->input_value(0);
        }

        const auto& cfg = is_key.has_value() ? params.key : params.value;
        auto [kv_dyn_quant, quantized] = create_dynamic_quantize(dq_input_value, is_key.has_value(), cfg);

        kv_result->input(0).replace_source_output(quantized);
        if (!cfg.fused_op) {
            dq_to_decompose.push_back(kv_dyn_quant);
        }

        LOG_DEBUG("Done");
    }
    model->validate_nodes_and_infer_types();

    // A fused_op cache keeps its DynamicQuantize nodes for the compiler, so only the rest is decomposed
    ov::npuw::DecomposeDynamicQuantize2 decompose_asym_u8(v_tensors_transposed);
    ov::npuw::DecomposeDynamicQuantize decompose_i8_i4(v_tensors_transposed);
    for (const auto& dq : dq_to_decompose) {
        if (!decompose_asym_u8.apply(dq)) {
            decompose_i8_i4.apply(dq);
        }
    }

    model->validate_nodes_and_infer_types();

    LOG_INFO("DynamicQuantize passes complete");
}

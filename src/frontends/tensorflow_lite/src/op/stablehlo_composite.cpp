// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "op_translation_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/decompositions/rms_norm.hpp"
#include "openvino/frontend/tensorflow_lite/decoder.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/node_registry.hpp"
#include "utils.hpp"

namespace ov::frontend::tensorflow_lite::op {

/// \brief Translate odml.rms_norm composite op.
/// Builds the canonical RMSNorm decomposition via ov::decomposition::rms_norm,
/// matched by ov::pass::RMSFusion during plugin compilation.
/// Expected inputs: [data, gamma]
/// Attributes: epsilon (float, default 1e-6)
OutputVector translate_odml_rms_norm(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    FRONT_END_GENERAL_CHECK(inputs.size() == 2,
                            "STABLEHLO_COMPOSITE odml.rms_norm expects 2 inputs (data, gamma), got ",
                            inputs.size());

    ov::frontend::tensorflow_lite::dequantize_inputs(inputs, node.get_decoder());

    const auto& data = inputs[0];
    const auto& gamma = inputs[1];

    auto epsilon = node.get_attribute<float>("epsilon", 1e-6f);
    auto eps_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {epsilon});
    ov::Output<ov::Node> eps = eps_const;
    if (eps.get_element_type() != data.get_element_type())
        eps = std::make_shared<ov::op::v1::ConvertLike>(eps, data);

    // odml.rms_norm normalizes over the last dimension. RMSFusion fuses single
    // last-axis reductions only — see ov::decomposition::rms_norm docstring.
    auto axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});

    ov::pass::NodeRegistry reg;
    auto out = ov::decomposition::rms_norm(reg, data, axes, eps, gamma);

    out.get_node()->set_friendly_name(node.get_decoder()->get_op_name());
    return ov::OutputVector{out};
}

namespace {

Output<Node> reshape_special_zero(const Output<Node>& x, const std::vector<int64_t>& pattern) {
    return std::make_shared<ov::op::v1::Reshape>(
        x,
        ov::op::v0::Constant::create(element::i64, Shape{pattern.size()}, pattern),
        true);
}

Output<Node> convert_like(const Output<Node>& x, const Output<Node>& like) {
    if (x.get_element_type() == like.get_element_type()) {
        return x;
    }
    return std::make_shared<ov::op::v1::ConvertLike>(x, like);
}

/// \brief Scalar constant of the element type of `like`: an f32 constant, converted with ConvertLike when the
/// types differ, so that a dynamic element type is supported too.
Output<Node> scalar_like(float value, const Output<Node>& like) {
    return convert_like(ov::op::v0::Constant::create(element::f32, Shape{}, {value}), like);
}

/// \brief x * rsqrt(mean(x^2, -1) + eps / head_dim) * weight_value, the form litert-torch exports for the q/k L2 norm
/// (`rms_norm_with_hlfb` with a constant weight, i.e. `odml.rms_norm` translated through
/// ov::decomposition::rms_norm). The mean (not the sum) keeps the reduction in range for f16 activations.
Output<Node> l2_normalize_last_dim(ov::pass::NodeRegistry& reg,
                                   const Output<Node>& x,
                                   float eps,
                                   float weight_value,
                                   int64_t head_dim) {
    const auto weight = convert_like(
        ov::op::v0::Constant::create(element::f32, Shape{static_cast<size_t>(head_dim)}, {weight_value}),
        x);
    return ov::decomposition::rms_norm(reg,
                                       x,
                                       ov::op::v0::Constant::create(element::i32, Shape{1}, {-1}),
                                       scalar_like(eps / static_cast<float>(head_dim), x),
                                       weight);
}

}  // namespace

/// \brief Translate odml.gated_delta_block composite op (litert-torch `apply_gated_delta_block`).
/// The whole post-conv GatedDeltaNet block is translated around a single GatedDeltaNet node instead of
/// inlining its decomposition subgraph.
/// Expected inputs: [conv_out [B,T,2*key_dim+value_dim], zba [B,T,value_dim+2*Hv], a_log [Hv], dt_bias [Hv],
///                   norm_weight [Dv], recurrent_state [B,Hv,Dk,Dv], optional valid_mask [B,T]]
/// Outputs: [out [B,T,value_dim], new recurrent_state [B,Hv,Dk,Dv]]
/// Attributes: eps (q/k L2 norm, default 1e-6), norm_eps (gated RMSNorm, default 1e-6),
///             output_gate_type ("silu" (default) or "sigmoid"); `mode` only selects the litert-torch
///             recurrence algorithm and is irrelevant for GatedDeltaNet.
/// Inputs that do not match this contract fail the conversion instead of falling back to the decomposition
/// subgraph: the decomposition is built around the `gated_delta_update` TFLite custom op, which has no
/// translator, so the fallback could only fail later with a less specific error.
OutputVector translate_odml_gated_delta_block(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    FRONT_END_OP_CONVERSION_CHECK(inputs.size() == 6 || inputs.size() == 7,
                                  "STABLEHLO_COMPOSITE odml.gated_delta_block expects 6 or 7 inputs, got ",
                                  inputs.size());
    ov::frontend::tensorflow_lite::dequantize_inputs(inputs, node.get_decoder());

    const auto& conv_out = inputs[0];
    const auto& zba = inputs[1];
    const auto& a_log = inputs[2];
    const auto& dt_bias = inputs[3];
    const auto& norm_weight = inputs[4];
    const auto& state = inputs[5];

    const auto& state_ps = state.get_partial_shape();
    const auto& conv_ps = conv_out.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(state_ps.rank().is_static() && state_ps.rank().get_length() == 4 &&
                                      state_ps[1].is_static() && state_ps[2].is_static() && state_ps[3].is_static(),
                                  "odml.gated_delta_block: recurrent_state must be [B, Hv, Dk, Dv] with static "
                                  "Hv, Dk and Dv, got ",
                                  state_ps);
    FRONT_END_OP_CONVERSION_CHECK(
        conv_ps.rank().is_static() && conv_ps.rank().get_length() == 3 && conv_ps[2].is_static(),
        "odml.gated_delta_block: conv_out must be [B, T, C] with static C, got ",
        conv_ps);

    const int64_t num_v_heads = state_ps[1].get_length();
    const int64_t head_k_dim = state_ps[2].get_length();
    const int64_t head_v_dim = state_ps[3].get_length();
    FRONT_END_OP_CONVERSION_CHECK(num_v_heads > 0 && head_k_dim > 0 && head_v_dim > 0,
                                  "odml.gated_delta_block: recurrent_state dimensions Hv, Dk and Dv must be "
                                  "positive, got ",
                                  state_ps);
    const int64_t value_dim = num_v_heads * head_v_dim;
    const int64_t qk_channels = conv_ps[2].get_length() - value_dim;
    FRONT_END_OP_CONVERSION_CHECK(qk_channels > 0 && qk_channels % 2 == 0 && (qk_channels / 2) % head_k_dim == 0,
                                  "odml.gated_delta_block: conv_out channels ",
                                  conv_ps[2],
                                  " do not match recurrent_state ",
                                  state_ps);
    const int64_t key_dim = qk_channels / 2;
    const int64_t num_k_heads = key_dim / head_k_dim;
    FRONT_END_OP_CONVERSION_CHECK(num_v_heads % num_k_heads == 0,
                                  "odml.gated_delta_block: Hv=",
                                  num_v_heads,
                                  " is not a multiple of Hk=",
                                  num_k_heads);

    // Broadcasting would silently accept mis-shaped inputs, and GatedDeltaNet does not check that its inputs
    // agree on batch and sequence length, so check every input against conv_out and the derived dims.
    const auto& batch = conv_ps[0];
    const auto& seq_len = conv_ps[1];
    FRONT_END_OP_CONVERSION_CHECK(state_ps[0].compatible(batch),
                                  "odml.gated_delta_block: recurrent_state batch ",
                                  state_ps[0],
                                  " does not match conv_out batch ",
                                  batch);
    const auto check_shape = [](const Output<Node>& input, const PartialShape& expected, const char* name) {
        FRONT_END_OP_CONVERSION_CHECK(input.get_partial_shape().compatible(expected),
                                      "odml.gated_delta_block: ",
                                      name,
                                      " must be ",
                                      expected,
                                      ", got ",
                                      input.get_partial_shape());
    };
    check_shape(zba, PartialShape{batch, seq_len, value_dim + 2 * num_v_heads}, "zba");
    check_shape(a_log, PartialShape{num_v_heads}, "a_log");
    check_shape(dt_bias, PartialShape{num_v_heads}, "dt_bias");
    check_shape(norm_weight, PartialShape{head_v_dim}, "norm_weight");
    if (inputs.size() == 7) {
        check_shape(inputs[6], PartialShape{batch, seq_len}, "valid_mask");
    }

    const auto eps = node.get_attribute<float>("eps", 1e-6f);
    const auto norm_eps = node.get_attribute<float>("norm_eps", 1e-6f);
    const auto output_gate_type = node.get_attribute<std::string>("output_gate_type", "silu");
    FRONT_END_OP_CONVERSION_CHECK(output_gate_type == "silu" || output_gate_type == "sigmoid",
                                  "odml.gated_delta_block: unsupported output_gate_type '",
                                  output_gate_type,
                                  "'");

    // This block implements the decomposition of `odml.gated_delta_block` (litert-torch `gated_delta_block`,
    // gated_delta_rule.py) op by op, including the semantics of the `gated_delta_update` recurrence it embeds
    // (sentinel clamps, `valid_len` masking, q used as is). The numerics are kept identical to the decomposition,
    // notably the mean-based L2 norm and the overflow-free softplus, which matter when the graph runs in f16.
    //
    // Padded tokens (valid_mask == 0) become identity steps: zero gate (no decay) and zero beta (no update), and
    // their key/value are zeroed as the recurrence kernel skips them. Their output is zeroed. Select, not a
    // multiplication by the mask, so that non-finite padded values do not leak through.
    Output<Node> valid_bth;
    Output<Node> valid_bthd;
    if (inputs.size() == 7) {
        const auto& valid_mask = inputs[6];
        const auto valid_bt = std::make_shared<ov::op::v1::NotEqual>(valid_mask, scalar_like(0.0f, valid_mask));
        valid_bth = std::make_shared<ov::op::v0::Unsqueeze>(valid_bt,
                                                            ov::op::v0::Constant::create(element::i64, Shape{}, {-1}));
        valid_bthd = std::make_shared<ov::op::v0::Unsqueeze>(
            valid_bt,
            ov::op::v0::Constant::create(element::i64, Shape{2}, std::vector<int64_t>{2, 3}));
    }

    const auto split_axis = ov::op::v0::Constant::create(element::i64, Shape{}, {-1});
    const auto qkv = std::make_shared<ov::op::v1::VariadicSplit>(
        conv_out,
        split_axis,
        ov::op::v0::Constant::create(element::i64, Shape{3}, std::vector<int64_t>{key_dim, key_dim, value_dim}));
    const auto zba_split = std::make_shared<ov::op::v1::VariadicSplit>(
        zba,
        split_axis,
        ov::op::v0::Constant::create(element::i64,
                                     Shape{3},
                                     std::vector<int64_t>{value_dim, num_v_heads, num_v_heads}));

    const auto query = reshape_special_zero(qkv->output(0), {0, 0, num_k_heads, head_k_dim});
    const auto key = reshape_special_zero(qkv->output(1), {0, 0, num_k_heads, head_k_dim});
    const auto value = reshape_special_zero(qkv->output(2), {0, 0, num_v_heads, head_v_dim});
    const auto z = reshape_special_zero(zba_split->output(0), {0, 0, num_v_heads, head_v_dim});

    // beta = sigmoid(b); g = -exp(a_log) * softplus(a + dt_bias), with the overflow-free
    // softplus(x) = relu(x) + log(1 + exp(-|x|)) used by litert-torch (exp(x) overflows in f16 for x > ~11).
    Output<Node> beta = std::make_shared<ov::op::v0::Sigmoid>(zba_split->output(1));
    const auto a_shifted =
        std::make_shared<ov::op::v1::Add>(zba_split->output(2), convert_like(dt_bias, zba_split->output(2)));
    const auto neg_exp_a_log = std::make_shared<ov::op::v0::Negative>(
        std::make_shared<ov::op::v0::Exp>(convert_like(a_log, zba_split->output(2))));
    const auto softplus = std::make_shared<ov::op::v1::Add>(
        std::make_shared<ov::op::v0::Relu>(a_shifted),
        std::make_shared<ov::op::v0::Log>(std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v0::Exp>(
                std::make_shared<ov::op::v0::Negative>(std::make_shared<ov::op::v0::Abs>(a_shifted))),
            scalar_like(1.0f, a_shifted))));
    Output<Node> gate = std::make_shared<ov::op::v1::Multiply>(neg_exp_a_log, softplus);

    // Reference kernel sentinels: gate > 0 does not decay and beta <= 0 does not update.
    gate = std::make_shared<ov::op::v1::Minimum>(gate, scalar_like(0.0f, gate));
    beta = std::make_shared<ov::op::v1::Maximum>(beta, scalar_like(0.0f, beta));
    if (valid_bth.get_node()) {
        beta = std::make_shared<ov::op::v1::Select>(valid_bth, beta, scalar_like(0.0f, beta));
        gate = std::make_shared<ov::op::v1::Select>(valid_bth, gate, scalar_like(0.0f, gate));
    }

    // q carries the folded 1 / sqrt(Dk) scale in the exported norm weight; GatedDeltaNet scales q by
    // 1 / sqrt(Dk) itself, so q is multiplied by sqrt(Dk) to cancel it (as the custom op translator does).
    ov::pass::NodeRegistry l2_reg;
    const float sqrt_dk = std::sqrt(static_cast<float>(head_k_dim));
    const auto query_norm = l2_normalize_last_dim(l2_reg, query, eps, (1.0f / sqrt_dk) / sqrt_dk, head_k_dim);
    const auto query_unscaled =
        std::make_shared<ov::op::v1::Multiply>(query_norm, scalar_like(sqrt_dk, query_norm));
    Output<Node> key_norm = l2_normalize_last_dim(l2_reg, key, eps, 1.0f / sqrt_dk, head_k_dim);
    Output<Node> value_eff = value;
    if (valid_bthd.get_node()) {
        key_norm = std::make_shared<ov::op::v1::Select>(valid_bthd, key_norm, scalar_like(0.0f, key_norm));
        value_eff = std::make_shared<ov::op::v1::Select>(valid_bthd, value, scalar_like(0.0f, value));
    }

    const auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(query_unscaled,
                                                                       key_norm,
                                                                       value_eff,
                                                                       state,
                                                                       gate,
                                                                       beta);
    const auto op_name = node.get_decoder()->get_op_name();
    gdn->set_friendly_name(op_name);

    Output<Node> core_out = gdn->output(0);
    if (valid_bthd.get_node()) {
        core_out = std::make_shared<ov::op::v1::Select>(valid_bthd, core_out, scalar_like(0.0f, core_out));
    }

    // Gated RMSNorm over the head dim: rms_norm(core_out) * weight * act(z)
    ov::pass::NodeRegistry reg;
    const auto rms = ov::decomposition::rms_norm(reg,
                                                 core_out,
                                                 ov::op::v0::Constant::create(element::i32, Shape{1}, {-1}),
                                                 scalar_like(norm_eps, core_out),
                                                 convert_like(norm_weight, core_out));
    const auto z_act = convert_like(z, core_out);
    Output<Node> gate_act;
    if (output_gate_type == "sigmoid") {
        gate_act = std::make_shared<ov::op::v0::Sigmoid>(z_act);
    } else {
        // silu(z) = z * sigmoid(z), as exported by litert-torch.
        gate_act = std::make_shared<ov::op::v1::Multiply>(z_act, std::make_shared<ov::op::v0::Sigmoid>(z_act));
    }
    Output<Node> out = std::make_shared<ov::op::v1::Multiply>(rms, gate_act);
    out = reshape_special_zero(out, {0, 0, value_dim});
    out.get_node()->set_friendly_name(op_name + "/output");
    return {out, gdn->output(1)};
}

/// \brief Fallback that inlines the decomposition_subgraph_index subgraph.
/// Every STABLEHLO_COMPOSITE op carries a TFLite subgraph implementing the
/// composite's math equivalent. When no hand-written translator exists for the
/// composite_name, we materialize that subgraph as an ov::Model and splice it
/// into the parent graph: each Parameter is replaced by the corresponding
/// parent input, and each Result becomes one of this op's outputs.
/// Splicing pattern mirrors the pre-condition inlining in op/while.cpp.
OutputVector translate_decomposition_fallback(const ov::frontend::tensorflow_lite::NodeContext& node,
                                              const std::string& composite_name) {
    const auto decoder = node.get_decoder();
    auto idx_any = decoder->get_attribute("decomposition_subgraph_index");
    FRONT_END_OP_CONVERSION_CHECK(!idx_any.empty(),
                                  "STABLEHLO_COMPOSITE '",
                                  composite_name,
                                  "' has no decomposition_subgraph_index and no hand-written translator");
    auto decomp_idx = idx_any.as<int32_t>();

    auto decomp_model = node.get_subgraph(decomp_idx);
    FRONT_END_GENERAL_CHECK(decomp_model != nullptr,
                            "Failed to materialize decomposition subgraph for STABLEHLO_COMPOSITE '",
                            composite_name,
                            "'");

    auto params = decomp_model->get_parameters();
    auto results = decomp_model->get_results();
    FRONT_END_OP_CONVERSION_CHECK(params.size() == node.get_input_size(),
                                  "STABLEHLO_COMPOSITE '",
                                  composite_name,
                                  "' decomposition subgraph has ",
                                  params.size(),
                                  " parameters but the call site provides ",
                                  node.get_input_size(),
                                  " inputs");

    // Splice parent inputs into the decomposition by replacing each Parameter's
    // single output with the matching call-site input. The Parameter nodes
    // become unreferenced after this and drop out during graph cleanup.
    for (size_t i = 0; i < params.size(); ++i) {
        params[i]->output(0).replace(node.get_input(static_cast<int>(i)));
    }

    OutputVector outputs;
    outputs.reserve(results.size());
    for (const auto& result : results) {
        outputs.push_back(result->input_value(0));
    }
    return outputs;
}

/// \brief Dispatcher for STABLEHLO_COMPOSITE operations.
/// Routes to specific composite translators based on the composite name; if
/// none is registered, falls back to inlining the decomposition subgraph.
OutputVector stablehlo_composite(const ov::frontend::tensorflow_lite::NodeContext& node) {
    const auto decoder = node.get_decoder();
    FRONT_END_GENERAL_CHECK(decoder != nullptr, "Decoder is required for STABLEHLO_COMPOSITE translation");

    auto composite_name = decoder->get_attribute("composite_name").as<std::string>();

    // Dispatch to appropriate translator based on composite name
    if (composite_name == "odml.rms_norm") {
        return translate_odml_rms_norm(node);
    }
    if (composite_name == "odml.gated_delta_block") {
        return translate_odml_gated_delta_block(node);
    }

    // Unknown composite — every well-formed STABLEHLO_COMPOSITE has a
    // decomposition subgraph; inline it instead of failing the conversion.
    return translate_decomposition_fallback(node, composite_name);
}

}  // namespace ov::frontend::tensorflow_lite::op

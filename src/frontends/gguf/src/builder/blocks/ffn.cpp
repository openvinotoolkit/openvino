// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "builder/blocks/ffn.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include "builder/blocks/common.hpp"
#include "helper_ops/gguf_constant.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "transformations/utils/utils.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::blocks {

namespace {

std::string gated_gate_up(GraphEmitter& e,
                          const std::string& glu_op,
                          const std::string& gate_w,
                          const std::string& up_w,
                          const std::string& ffn_norm,
                          const std::string& gate_name,
                          const std::string& up_name,
                          const std::string& glu_name,
                          bool has_bias) {
    e.add_weight(gate_w);
    e.add_weight(up_w);
    const auto& shape = e.value(ffn_norm).get_partial_shape();
    const auto gate_type = e.weight_qtype(gate_w);
    const auto up_type = e.weight_qtype(up_w);
    // Retain Q4_K GeGLU rank 4 for GPU FC selection; u2 weights need rank 3 for fusion.
    const bool rank4_geglu = glu_op == "GGML_GLU_OP_GEGLU" &&
                             (gate_type == GGUF_TYPE_Q4_K || up_type == GGUF_TYPE_Q4_K) &&
                             !gguf_has_u2_weights(gate_type) && !gguf_has_u2_weights(up_type);
    const bool rank3 = !rank4_geglu && shape.rank() == 4 && shape[1] == 1 && shape[3].is_static() &&
                       e.value(gate_w).get_partial_shape().rank() == 2 && e.value(up_w).get_partial_shape().rank() == 2;
    const std::map<std::string, ov::Any> attributes{{"activation_rank", rank3 ? 3 : 4}};
    auto gate = e.add_op("GGML_OP_MUL_MAT", gate_name, {gate_w, ffn_norm}, 0, attributes);
    if (has_bias) {
        gate = add_bias(e, gate, bias_weight_name(gate_w), gate_name + "_b");
    }
    auto up = e.add_op("GGML_OP_MUL_MAT", up_name, {up_w, ffn_norm}, 0, attributes);
    if (has_bias) {
        up = add_bias(e, up, bias_weight_name(up_w), up_name + "_b");
    }
    auto glu = e.add_op(glu_op, glu_name, {gate, up}, 0, {{"swapped", false}});
    if (rank3) {
        glu = e.add_op(
            "GGML_OP_RESHAPE",
            glu_name + "_4d",
            {glu, ffn_norm},
            6,
            {{"reshape_target", std::vector<int64_t>{0, 0, 0, e.value(glu).get_partial_shape().rbegin()->get_length()}},
             {"shape_axes", std::vector<int64_t>{0, 1, 2, -1}}});
    }
    return glu;
}

// Routed experts in the layout of Optimum MoE IRs (see ConvertTiledMoeBlockTo3GatherMatmuls), so
// plugins fuse them as they do for Optimum models. Blocks of another form keep MUL_MAT_ID.
std::optional<std::string> optimum_routed_experts(GraphEmitter& e,
                                                  const DecoderConfig& cfg,
                                                  const std::string& p,
                                                  const std::string& ffn_norm,
                                                  const std::string& selected,
                                                  const std::string& weights) {
    if (cfg.has_moe_expert_bias || cfg.moe_swiglu_oai)
        return std::nullopt;
    using namespace ov::op;
    const auto ints = [](std::vector<int64_t> values) {
        return v0::Constant::create(ov::element::i64, {values.size()}, values);
    };
    std::array<ov::Output<ov::Node>, 3> experts;
    const std::array<std::string, 3> names{p + "ffn_gate_exps.weight",
                                           p + "ffn_up_exps.weight",
                                           p + "ffn_down_exps.weight"};
    const bool separate = e.has_weight(names[0]) && e.has_weight(names[1]);
    const auto joint_name = p + "ffn_gate_up_exps.weight";
    if (!separate && (!e.has_weight(joint_name) || cfg.is_geglu || cfg.moe_rescale_down_input))
        return std::nullopt;
    for (size_t i = separate ? 0 : 2; i < names.size(); ++i) {
        e.add_weight(names[i]);
        auto value = e.value(names[i]);
        const auto& shape = value.get_partial_shape();
        if (!shape.is_static() || shape.size() < 3 || shape.size() > 4 || (shape.size() == 4 && shape[0] != 1) ||
            !ov::op::util::is_on_path<v0::Constant, GGUFConstant>(value))
            return std::nullopt;
        if (shape.size() == 4)
            value = std::make_shared<v1::Reshape>(
                value,
                ints({shape[1].get_length(), shape[2].get_length(), shape[3].get_length()}),
                false);
        experts[i] = value;
    }
    auto ids = e.value(selected);
    if (!has_nonnegative_indices(ids))
        return std::nullopt;
    int64_t joint_width = 0;
    if (!separate) {
        e.add_weight(joint_name);
        const auto joint = ov::as_type_ptr<GGUFConstant>(e.value(joint_name).get_node_shared_ptr());
        if (!joint)
            return std::nullopt;
        const auto& source = joint->source();
        const auto& down = experts[2].get_shape();
        const auto& shape = source.shape;
        const auto is_k_quant = [](GgufTensorType type) {
            return type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q5_K || type == GGUF_TYPE_Q6_K;
        };
        if (!source.native || !is_k_quant(source.qtype) || !is_k_quant(e.weight_qtype(names[2])) ||
            source.data.get_element_type() != ov::element::u8 || shape.size() != 3 || !shape[0] ||
            !shape[1] || !shape[2] || shape[1] % 2 || shape[0] != down[0] || shape[2] != down[1] ||
            shape[1] / 2 != down[2] || shape[2] % 256 || down[2] % 256 ||
            source.data.get_byte_size() != gguf_packed_byte_size(source.qtype, shape))
            return std::nullopt;
        experts[0] = joint;
        joint_width = static_cast<int64_t>(shape[1]);
    }
    const int64_t used = cfg.n_expert_used;
    ids = std::make_shared<v1::Reshape>(ids, ints({-1, used}), false);
    if (ids.get_element_type() != ov::element::i32)
        ids = std::make_shared<v0::Convert>(ids, ov::element::i32);

    ov::Output<ov::Node> x = std::make_shared<v1::Reshape>(e.value(ffn_norm), ints({-1, cfg.n_embd}), false);
    if (x.get_element_type() != ov::element::f32)
        x = std::make_shared<v0::Convert>(x, ov::element::f32);
    const auto tokens = std::make_shared<v0::Unsqueeze>(x, ints({0}));
    const auto gather_gate = std::make_shared<ov::op::internal::GatherMatmul>(tokens, experts[0], ids);
    ov::Output<ov::Node> gate = gather_gate;
    ov::Output<ov::Node> up;
    if (separate) {
        up = std::make_shared<ov::op::internal::GatherMatmul>(tokens, experts[1], ids);
    } else {
        const auto axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
        const auto split = std::make_shared<v1::VariadicSplit>(gather_gate, axis, ints({joint_width / 2, joint_width / 2}));
        gate = split->output(0);
        up = split->output(1);
    }
    ov::Output<ov::Node> up_out = up;
    ov::Output<ov::Node> slot_weights = std::make_shared<v0::Unsqueeze>(
        std::make_shared<v1::Transpose>(std::make_shared<v1::Reshape>(e.value(weights), ints({-1, used}), false),
                                        ints({1, 0})),
        ints({-1}));  // [K, T, 1]
    if (cfg.moe_rescale_down_input) {
        // Same F16 bound as the MUL_MAT_ID form below. The extra ops keep the GPU MoE fusion away, since the fused
        // kernel stores the gate * up product in F16 without this rescale.
        const auto amax = [&](const ov::Output<ov::Node>& value) {
            const auto reduced = std::make_shared<v1::ReduceMax>(std::make_shared<v0::Abs>(value), ints({-1}), true);
            return std::make_shared<v1::Multiply>(reduced, v0::Constant::create(ov::element::f32, {}, {1.0f / 32.0f}));
        };
        const auto factor =
            std::make_shared<v0::Clamp>(std::make_shared<v1::Multiply>(amax(gate), amax(up)), 1.0, 65504.0);
        up_out = std::make_shared<v1::Divide>(up, factor);
        slot_weights = std::make_shared<v1::Multiply>(slot_weights, factor);
    }
    std::shared_ptr<ov::Node> activation;
    if (cfg.is_geglu)
        activation = std::make_shared<v7::Gelu>(gate, ov::op::GeluApproximationMode::TANH);
    else
        activation = std::make_shared<v4::Swish>(gate);
    const auto down =
        std::make_shared<ov::op::internal::GatherMatmul>(std::make_shared<v1::Multiply>(activation, up_out),
                                                         experts[2],
                                                         ids);  // [K, T, n_embd]
    const auto combined =
        std::make_shared<v1::ReduceSum>(std::make_shared<v1::Multiply>(down, slot_weights), ints({0}), false);
    const auto name = p + "moe_out";
    e.add_extra_input_node(name, std::make_shared<v1::Reshape>(combined, ints({1, 1, -1, cfg.n_embd}), false));
    return name;
}

}  // namespace

// GATE/UP projection -> SwiGLU, shared by dense_ffn's non-fused branch and moe_ffn's shared-expert
// branch (deepseek2-ocr, bailingmoe2, exaone-moe): the same shape in both, differing only in
// weight-name prefix and (dense only) an optional per-projection bias. The DOWN projection that
// follows is left to the caller, since its bias/output-merging conventions differ between the two
// (a plain residual-style output for dense_ffn vs an ADD into the routed experts' sum for MoE).
// Callers supply the exact op names so each keeps its own established naming (ffn_* vs shexp_*); a
// bias ADD op, when emitted, is named "<gate_name|up_name>_b" and reads "<weight_name>.bias".
std::string swiglu_gate_up(GraphEmitter& e,
                           const std::string& gate_w,
                           const std::string& up_w,
                           const std::string& ffn_norm,
                           const std::string& gate_name,
                           const std::string& up_name,
                           const std::string& glu_name,
                           bool has_bias) {
    return gated_gate_up(e, "GGML_GLU_OP_SWIGLU", gate_w, up_w, ffn_norm, gate_name, up_name, glu_name, has_bias);
}

std::string geglu_ffn(GraphEmitter& e, const DecoderConfig& cfg, const std::string& p, const std::string& ffn_norm) {
    e.add_weight(p + "ffn_down.weight");
    const auto glu = gated_gate_up(e,
                                   "GGML_GLU_OP_GEGLU",
                                   p + "ffn_gate.weight",
                                   p + "ffn_up.weight",
                                   ffn_norm,
                                   p + "ffn_gate",
                                   p + "ffn_up",
                                   p + "ffn_geglu",
                                   false);
    return e.add_op("GGML_OP_MUL_MAT", p + "ffn_out", {p + "ffn_down.weight", glu});
}

std::string dense_ffn(GraphEmitter& e, const DecoderConfig& cfg, const std::string& p, const std::string& ffn_norm) {
    e.add_weight(p + "ffn_up.weight");
    e.add_weight(p + "ffn_down.weight");
    const bool fused_ffn = !e.has_weight(p + "ffn_gate.weight");  // phi-3: fused gate+up
    const bool has_ffn_bias = e.has_weight(p + "ffn_up.bias");
    std::string glu;
    if (cfg.relu_squared_ffn) {
        auto up = e.add_op("GGML_OP_MUL_MAT", p + "ffn_up", {p + "ffn_up.weight", ffn_norm});
        if (has_ffn_bias)
            up = add_bias(e, up, p + "ffn_up.bias", p + "ffn_up_b");
        auto relu = e.add_op("GGML_UNARY_OP_RELU", p + "ffn_relu", {up});
        glu = e.add_op("GGML_OP_SQR", p + "ffn_relu_squared", {relu});
    } else if (fused_ffn) {
        auto up = e.add_op("GGML_OP_MUL_MAT", p + "ffn_up", {p + "ffn_up.weight", ffn_norm});
        glu = e.add_op("GGML_GLU_OP_SWIGLU", p + "ffn_swiglu", {up}, 0, {{"swapped", false}});
    } else {
        glu = swiglu_gate_up(e,
                             p + "ffn_gate.weight",
                             p + "ffn_up.weight",
                             ffn_norm,
                             p + "ffn_gate",
                             p + "ffn_up",
                             p + "ffn_swiglu",
                             has_ffn_bias);
    }
    auto out = e.add_op("GGML_OP_MUL_MAT", p + "ffn_out", {p + "ffn_down.weight", glu});
    if (has_ffn_bias) {
        out = add_bias(e, out, p + "ffn_down.bias", p + "ffn_out_b");
    }
    return out;
}

std::string moe_ffn(GraphEmitter& e,
                    const DecoderConfig& cfg,
                    const std::string& p,
                    const std::string& input,
                    const std::string& router_input) {
    // Routing uses one flat token axis for both SDPA and PA layouts.
    const auto reshape_to = [&](const std::string& name, const std::string& x, std::vector<int64_t> target) {
        return e.add_op("GGML_OP_RESHAPE",
                        name,
                        {x},
                        6,
                        {{"reshape_target", std::move(target)}, {"special_zero", false}});
    };
    const auto flatten = [&](const std::string& name, const std::string& x) {
        return reshape_to(name, x, {1, 1, -1, cfg.n_embd});
    };
    const auto ffn_norm = flatten(p + "moe_input", input);
    // Softmax routing renormalized over the selected experts takes the weights straight from top-k,
    // on [T, E] rows like the plugins' fused router. The 6.1e-5 floor of the gathered path below
    // cannot bind: the k largest of E softmax values sum to at least k / E.
    const bool topk_weights = !cfg.moe_sigmoid_gating && !cfg.moe_softmax_weight && cfg.expert_weights_norm &&
                              !e.has_weight(p + "exp_probs_b.bias") && cfg.expert_groups <= 1;
    // --- router: logits [1,1,T,E] (or [T,E]) = gate_inp · x ---
    e.add_weight(p + "ffn_gate_inp.weight");
    auto router = router_input.empty() ? ffn_norm : flatten(p + "moe_router_input", router_input);
    if (topk_weights)
        router = reshape_to(p + "moe_router_rows", router, {-1, cfg.n_embd});
    auto logits = e.add_op("GGML_OP_MUL_MAT", p + "moe_logits", {p + "ffn_gate_inp.weight", router});
    if (cfg.has_moe_gate_bias) {
        logits = add_bias(e, logits, p + "ffn_gate_inp.bias", p + "moe_logits_b");
    }

    // GPT-OSS applies softmax after top-k; other routers use softmax or sigmoid here.
    std::string probs = logits;
    if (cfg.moe_sigmoid_gating) {
        probs = e.add_op("GGML_UNARY_OP_SIGMOID", p + "moe_probs", {logits});
    } else if (!cfg.moe_softmax_weight) {
        probs = e.add_op("GGML_OP_SOFT_MAX",
                         p + "moe_probs",
                         {logits},
                         0,
                         {{"softmax_axis", int64_t(-1)}, {"omit_unit_scale", topk_weights}});
    }

    // top-k expert selection -> indices [1,1,T,K] (i32).
    auto selection_probs = probs;
    if (e.has_weight(p + "exp_probs_b.bias"))
        selection_probs = add_bias(e, probs, p + "exp_probs_b.bias", p + "moe_selection_probs");
    std::map<std::string, ov::Any> topk_attrs{{"k", int64_t{cfg.n_expert_used}},
                                              {"expert_groups", cfg.expert_groups},
                                              {"expert_groups_used", cfg.expert_groups_used}};
    std::string selected, weights;
    if (topk_weights) {
        topk_attrs["normalized_weights"] = true;
        const auto indices =
            e.add_op("GGML_OP_TOP_K", p + "moe_topk", {selection_probs}, 0, topk_attrs, {p + "moe_topk_w"});
        selected = reshape_to(p + "moe_selected", indices, {1, 1, -1, cfg.n_expert_used});
        weights = reshape_to(p + "moe_w", p + "moe_topk_w", {1, -1, cfg.n_expert_used, 1});
    } else {
        selected = e.add_op("GGML_OP_TOP_K", p + "moe_topk", {selection_probs}, 0, topk_attrs);
        // weights = gather probs by selected; op_case 10 returns a per-expert column
        // [1,T,K,1] (robust to dynamic T). gpt-oss softmaxes over the K (expert) axis.
        weights = e.add_op("GGML_OP_GET_ROWS", p + "moe_w", {probs, selected}, 10);
        if (cfg.moe_softmax_weight) {
            weights = e.add_op("GGML_OP_SOFT_MAX", p + "moe_w_sm", {weights}, 0, {{"softmax_axis", int64_t(2)}});
        }
        // Renormalize the selected top-K gating weights to sum to 1 (llama.cpp build_moe_ffn's
        // norm_w path, e.g. qwen3moe/glm4moe/bailingmoe2). On the softmax-before-topk path the
        // weights above are a slice of a softmax over all E experts, so the K<E kept values no
        // longer sum to 1 without this; the softmax-after-topk (gpt-oss) path already sums to 1
        // and needs no correction. weights is [1,T,K,1]; transpose K to the last axis, SUM_ROWS,
        // clamp away from 0 (matches llama.cpp's 6.1e-5 floor), then DIV back (broadcasts the
        // [1,T,1,1] sum over K via repeat_input_to_match).
        if (cfg.expert_weights_norm && !cfg.moe_softmax_weight) {
            auto w_tr = e.add_op("GGML_OP_TRANSPOSE", p + "moe_w_tr", {weights});
            auto w_sum = e.add_op("GGML_OP_SUM_ROWS", p + "moe_w_sum", {w_tr});
            w_sum = e.add_op("GGML_OP_CLAMP",
                             p + "moe_w_sum_clamped",
                             {w_sum},
                             0,
                             {{"clamp_min", 6.1e-5f}, {"clamp_max", std::numeric_limits<float>::max()}});
            weights = e.add_op("GGML_OP_DIV", p + "moe_w_norm", {weights, w_sum});
        }
    }

    // gpt-oss expert_weights_scale: optional constant multiplier applied after softmax
    // (mirrors llama.cpp build_moe_ffn w_scale != 0 && w_scale != 1.0 path).
    if (cfg.expert_weights_scale != 0.0f && cfg.expert_weights_scale != 1.0f) {
        weights = scale(e, weights, cfg.expert_weights_scale, p + "moe_w_scaled");
    }

    if (e.has_weight(p + "ffn_down_exps.scale")) {
        e.add_weight(p + "ffn_down_exps.scale");
        auto scales =
            e.add_op("GGML_OP_RESHAPE",
                     p + "moe_scale_row",
                     {p + "ffn_down_exps.scale"},
                     6,
                     {{"reshape_target", std::vector<int64_t>{1, 1, 1, cfg.n_expert}}, {"special_zero", false}});
        scales =
            e.add_op("GGML_OP_GET_ROWS", p + "moe_selected_scales", {scales, selected}, 10, {{"shared_row", true}});
        weights = e.add_op("GGML_OP_MUL", p + "moe_scaled_weights", {weights, scales});
    }

    auto moe_out = optimum_routed_experts(e, cfg, p, ffn_norm, selected, weights).value_or("");
    if (moe_out.empty()) {
        // expert FFN via MUL_MAT_ID. The routed input x is broadcast to K slots; the
        // translator gathers each token's selected expert matrices. gpt-oss adds per-expert
        // biases (ADD_ID gathers the selected experts' bias rows).
        e.add_weight(p + "ffn_down_exps.weight");
        const bool eb = cfg.has_moe_expert_bias;
        std::string gate, up;
        if (e.has_weight(p + "ffn_gate_up_exps.weight")) {
            e.add_weight(p + "ffn_gate_up_exps.weight");
            auto joint =
                e.add_op("GGML_OP_MUL_MAT_ID", p + "moe_gate_up", {p + "ffn_gate_up_exps.weight", ffn_norm, selected});
            const auto width = e.value(joint).get_partial_shape()[3].get_length();
            OPENVINO_ASSERT(width % 2 == 0, "[GGUF] fused expert projection must contain equal gate and up halves");
            gate = e.add_op("GGML_OP_VIEW",
                            p + "moe_gate",
                            {joint},
                            3,
                            {{"view_slice", std::vector<int64_t>{3, 0, width / 2}}});
            up = e.add_op("GGML_OP_VIEW",
                          p + "moe_up",
                          {joint},
                          3,
                          {{"view_slice", std::vector<int64_t>{3, width / 2, width / 2}}});
        } else {
            e.add_weight(p + "ffn_gate_exps.weight");
            e.add_weight(p + "ffn_up_exps.weight");
            gate = e.add_op("GGML_OP_MUL_MAT_ID", p + "moe_gate", {p + "ffn_gate_exps.weight", ffn_norm, selected});
            up = e.add_op("GGML_OP_MUL_MAT_ID", p + "moe_up", {p + "ffn_up_exps.weight", ffn_norm, selected});
        }
        if (eb) {
            e.add_weight(p + "ffn_up_exps.bias");
            up = e.add_op("GGML_OP_ADD_ID", p + "moe_up_b", {up, p + "ffn_up_exps.bias", selected});
            e.add_weight(p + "ffn_gate_exps.bias");
            gate = e.add_op("GGML_OP_ADD_ID", p + "moe_gate_b", {gate, p + "ffn_gate_exps.bias", selected});
        }
        if (cfg.moe_rescale_down_input) {
            OPENVINO_ASSERT(!eb && !cfg.moe_swiglu_oai,
                            "[GGUF] routed activation rescaling requires bias-free SwiGLU or GeGLU experts");
            // Bound each routed row's SwiGLU product by amax|gate| * amax|up| / 1024 and move that factor
            // from the up projection to the routing weight, so F16 inference cannot overflow (llama.cpp
            // build_amax_src1_f16). Every factor fits F16; the rescaled product stays below 18432.
            const auto n_ff = static_cast<int32_t>(e.value(up).get_partial_shape()[3].get_length());
            const auto row_amax = [&](const std::string& x, const std::string& name) {
                auto positive = e.add_op("GGML_UNARY_OP_RELU", name + "_pos", {x});
                auto negative = e.add_op("GGML_UNARY_OP_RELU",
                                         name + "_neg",
                                         {e.add_op("GGML_UNARY_OP_NEG", name + "_negated", {x})});
                auto magnitude = e.add_op("GGML_OP_ADD", name + "_abs", {positive, negative});
                auto amax = e.add_op("GGML_OP_POOL_2D",
                                     name,
                                     {magnitude},
                                     1,
                                     {{"pool_params", std::vector<int32_t>{n_ff, 1, n_ff, 1, 0, 0}}});
                return scale(e, amax, 1.0f / 32.0f, name + "_scaled");
            };
            auto factor = e.add_op("GGML_OP_MUL",
                                   p + "moe_act_bound",
                                   {row_amax(gate, p + "moe_gate_amax"), row_amax(up, p + "moe_up_amax")});
            factor = e.add_op("GGML_OP_CLAMP",
                              p + "moe_act_scale",
                              {factor},
                              0,
                              {{"clamp_min", 1.0f}, {"clamp_max", 65504.0f}});
            up = e.add_op("GGML_OP_DIV", p + "moe_up_rescaled", {up, factor});
            weights = e.add_op("GGML_OP_MUL", p + "moe_w_rescaled", {weights, factor});
        }
        std::string act;
        if (cfg.moe_swiglu_oai) {
            act = e.add_op("GGML_GLU_OP_SWIGLU_OAI",
                           p + "moe_act",
                           {gate, up},
                           0,  // Attribute names must match the cgraph decoder's (ggml-decoder.cpp), which
                               // is the external contract the shared translators read: glu_alpha/glu_limit.
                           {{"swapped", false}, {"glu_alpha", 1.702f}, {"glu_limit", 7.0f}});
        } else {
            act = e.add_op(cfg.is_geglu ? "GGML_GLU_OP_GEGLU" : "GGML_GLU_OP_SWIGLU",
                           p + "moe_act",
                           {gate, up},
                           0,
                           {{"swapped", false}});
        }
        auto experts = e.add_op("GGML_OP_MUL_MAT_ID", p + "moe_down", {p + "ffn_down_exps.weight", act, selected});
        if (eb) {
            e.add_weight(p + "ffn_down_exps.bias");
            experts = e.add_op("GGML_OP_ADD_ID", p + "moe_down_b", {experts, p + "ffn_down_exps.bias", selected});
        }

        // Weighted sum over the K selected experts. weights is [1,T,K,1] (per-expert col).
        //   experts [1,T,K,n_embd] * weights -> [1,T,K,n_embd]
        //   TRANSPOSE last two axes -> [1,T,n_embd,K]; SUM_ROWS over K -> [1,T,n_embd,1]
        //   RESHAPE (dynamic) -> [1,1,T,n_embd].
        auto weighted = e.add_op("GGML_OP_MUL", p + "moe_weighted", {experts, weights});
        auto tr = e.add_op("GGML_OP_TRANSPOSE", p + "moe_tr", {weighted});
        auto summed = e.add_op("GGML_OP_SUM_ROWS", p + "moe_sum", {tr});
        moe_out = e.add_op("GGML_OP_RESHAPE",
                           p + "moe_out",
                           {summed},
                           6,
                           {{"reshape_target", std::vector<int64_t>{1, 1, -1, cfg.n_embd}}, {"special_zero", false}});
    }

    // Shared experts are always active; some checkpoints omit expert_shared_count.
    if (e.has_weight(p + "ffn_gate_shexp.weight")) {
        auto s_act = swiglu_gate_up(e,
                                    p + "ffn_gate_shexp.weight",
                                    p + "ffn_up_shexp.weight",
                                    ffn_norm,
                                    p + "shexp_gate",
                                    p + "shexp_up",
                                    p + "shexp_act",
                                    /*has_bias=*/false);
        e.add_weight(p + "ffn_down_shexp.weight");
        auto s_down = e.add_op("GGML_OP_MUL_MAT", p + "shexp_out", {p + "ffn_down_shexp.weight", s_act});
        if (e.has_weight(p + "ffn_gate_inp_shexp.weight")) {
            e.add_weight(p + "ffn_gate_inp_shexp.weight");
            auto gate_weight =
                e.add_op("GGML_OP_RESHAPE",
                         p + "shexp_router_weight",
                         {p + "ffn_gate_inp_shexp.weight"},
                         6,
                         {{"reshape_target", std::vector<int64_t>{1, 1, 1, cfg.n_embd}}, {"special_zero", false}});
            auto gate = e.add_op("GGML_OP_MUL_MAT", p + "shexp_router", {gate_weight, ffn_norm});
            gate = e.add_op("GGML_UNARY_OP_SIGMOID", p + "shexp_router_sigmoid", {gate});
            s_down = e.add_op("GGML_OP_MUL", p + "shexp_gated", {s_down, gate});
        }
        moe_out = e.add_op("GGML_OP_ADD", p + "moe_shared_out", {moe_out, s_down});
    }
    return e.add_op("GGML_OP_RESHAPE",
                    p + "moe_output_layout",
                    {moe_out, input},
                    0,
                    {{"reshape_target", std::vector<int64_t>{1, 1, -1, cfg.n_embd}},
                     {"shape_axes", std::vector<int64_t>{0, 1, 2, -1}}});
}

std::string gemma4_moe_ffn(GraphEmitter& e,
                           const DecoderConfig& cfg,
                           const std::string& p,
                           const std::string& input,
                           const std::string& dense_norm) {
    auto dense = geglu_ffn(e, cfg, p, dense_norm);
    dense = rms_norm(e, dense, p + "post_ffw_norm_1.weight", p + "dense_post_norm", cfg.rms_eps);
    auto routed_input = rms_norm(e, input, p + "pre_ffw_norm_2.weight", p + "expert_pre_norm", cfg.rms_eps);
    auto router = e.add_op("GGML_OP_RMS_NORM", p + "router_norm", {input}, 0, {{"eps", cfg.rms_eps}});
    router = scale(e, router, 1.f / std::sqrt(float(cfg.n_embd)), p + "router_scale");
    e.add_weight(p + "ffn_gate_inp.scale");
    router = e.add_op("GGML_OP_MUL", p + "router_weighted", {router, p + "ffn_gate_inp.scale"});
    auto routed = moe_ffn(e, cfg, p, routed_input, router);
    routed = rms_norm(e, routed, p + "post_ffw_norm_2.weight", p + "expert_post_norm", cfg.rms_eps);
    return e.add_op("GGML_OP_ADD", p + "combined_experts", {dense, routed});
}

}  // namespace ov::frontend::gguf::blocks

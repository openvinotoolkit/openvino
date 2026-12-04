// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Configuration: Enable loop-based Q@K computation to avoid materialized K/V broadcast
// Set to 1 to enable grouped computation, 0 to use traditional broadcast
// Disabled by default because NPU compiler optimizations are suboptimal
#define ENABLE_HFA_LOOP_BASED_COMPUTATION 0

#include "host_flash_attention.hpp"

#include "host_mask_templates.hpp"
#include "intel_npu/ops/flash_attention_tile.hpp"
#include "logging.hpp"
#include "npuw_transformations/detect_causal_mask.hpp"
#include "npuw_transformations/propagate_slice.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "util.hpp"
#include "variable_state.hpp"

namespace ov {
namespace npuw {

bool has_hfa_host_mask(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ops()) {
        const auto it = node->get_rt_info().find(NPUW_HFA_HOST_MASK_RT_KEY);
        if (it != node->get_rt_info().end() && it->second.as<bool>()) {
            if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(node)) {
                return true;
            }
            // Decomposition copies rt_info to shape and scale operations too.
            if (ov::is_type<ov::op::v1::Add>(node)) {
                const auto rank = node->get_input_partial_shape(1).rank();
                if (rank.is_static() && rank.get_length() >= 2 && node->get_input_element_type(1).is_real()) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool replace_hfa_host_mask(const std::shared_ptr<ov::Model>& model, bool enabled, bool optimize_v_tensors) {
    if (!enabled || !optimize_v_tensors) {
        return false;
    }
    std::shared_ptr<ov::op::v0::Parameter> row;
    for (const auto& param : model->get_parameters()) {
        if (param->output(0).get_names().count("attention_mask") || param->get_friendly_name() == "attention_mask") {
            row = param;
            break;
        }
    }
    const auto shape = row && row->get_partial_shape().is_static() ? row->get_shape() : ov::Shape{};
    const bool valid_row = shape.size() == 2 && shape[0] == 1;
    std::shared_ptr<ov::Node> reshaped;
    std::map<ov::element::Type, std::shared_ptr<ov::Node>> converted;
    std::vector<std::shared_ptr<ov::op::v13::ScaledDotProductAttention>> host_sdpas;
    int64_t host_mask_window = 0;
    size_t seen = 0, replaced = 0, no_annotation = 0, narrow_window = 0, extra_semantics = 0, non_float = 0,
           invalid_row = 0, causal_attribute = 0, window_margin = 0, ineligible = 0;
    for (const auto& node : model->get_ordered_ops()) {
        auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node);
        if (!sdpa) {
            continue;
        }
        ++seen;
        // Sinks decompose through a Slice after Softmax, outside the HFA pattern.
        if (sdpa->get_input_size() > 5) {
            ++ineligible;
            continue;
        }
        if (sdpa->get_causal()) {
            ++causal_attribute;
            continue;
        }
        if (!valid_row) {
            ++invalid_row;
            continue;
        }
        if (sdpa->get_input_size() < 4 || !sdpa->get_input_element_type(3).is_real()) {
            ++non_float;
            continue;
        }
        const auto it = sdpa->get_rt_info().find(NPUW_SDPA_MASK_RT_KEY);
        if (it == sdpa->get_rt_info().end()) {
            ++no_annotation;
            continue;
        }
        const auto kind = it->second.as<int64_t>();
        if (kind >= 0 && static_cast<uint64_t>(kind) < shape[1]) {
            ++narrow_window;
            continue;
        }
        if (kind >= 0 && static_cast<uint64_t>(kind) == shape[1]) {
            ++window_margin;
            continue;
        }
        int64_t f2_window = 0;
        if (!detail::match_host_mask_template(sdpa->input_value(3),
                                              row,
                                              kind,
                                              sdpa->get_input_partial_shape(0),
                                              f2_window)) {
            ++extra_semantics;
            continue;
        }
        if (!reshaped) {
            auto pattern = ov::op::v0::Constant::create<int64_t>(ov::element::i64,
                                                                 ov::Shape{4},
                                                                 {1, 1, 1, static_cast<int64_t>(shape[1])});
            reshaped = std::make_shared<ov::op::v1::Reshape>(row, pattern, false);
        }
        const auto dtype = sdpa->get_input_element_type(3);
        auto& mask = converted[dtype];
        if (!mask) {
            mask = std::make_shared<ov::op::v0::Convert>(reshaped, dtype);
        }
        sdpa->input(3).replace_source_output(mask);
        sdpa->set_causal(false);
        sdpa->get_rt_info()[NPUW_HFA_HOST_MASK_RT_KEY] = true;
        host_sdpas.push_back(sdpa);
        if (f2_window > 0) {
            host_mask_window = host_mask_window ? std::min(host_mask_window, f2_window) : f2_window;
        }
        ++replaced;
    }
    // Repeated functions can merge global and windowed instances. Use the model's strictest F2 bound.
    for (const auto& sdpa : host_sdpas) {
        sdpa->get_rt_info()[NPUW_HFA_HOST_MASK_WINDOW_RT_KEY] = host_mask_window;
    }
    if (replaced != 0) {
        model->validate_nodes_and_infer_types();
    }
    LOG_INFO("NPUW_ATTN_HFA_HOST_MASK: model="
             << model->get_friendly_name() << ", SDPAs seen=" << seen << ", replaced=" << replaced
             << ", skipped (no annotation=" << no_annotation << ", window < C=" << narrow_window
             << ", extra mask semantics=" << extra_semantics << ", non-float/absent mask=" << non_float
             << ", invalid attention_mask row=" << invalid_row << ", causal attribute=" << causal_attribute
             << ", window margin=" << window_margin << ", ineligible SDPA=" << ineligible << ")");
    return replaced != 0;
}

namespace function {

namespace opp = ov::pass::pattern;

// Describes the dequantization of an int8-compressed past KV tile fed to a REGULAR tile model. Key and value
// are quantized independently; a missing zero-point means symmetric quantization. Shapes are those of one
// tile (the sequence dimension is the tile size).
struct KVDequantSpec {
    struct Quantizer {
        ov::element::Type scale_dtype;
        ov::Shape scale_shape;
        std::optional<ov::element::Type> zp_dtype;  // empty for symmetric quantization
        ov::Shape zp_shape;
    };
    std::optional<Quantizer> key;
    std::optional<Quantizer> value;
};

// Helper struct: Holds all input parameter nodes for HFA tile model creation
// Contains 7 parameters: past_acc, past_max, past_d, k_tile, v_tile, q, mask_tile
struct HFATileInputs {
    std::shared_ptr<ov::op::v0::Parameter> past_acc;
    std::shared_ptr<ov::op::v0::Parameter> past_max;
    std::shared_ptr<ov::op::v0::Parameter> past_d;
    std::shared_ptr<ov::op::v0::Parameter> k_tile;
    std::shared_ptr<ov::op::v0::Parameter> v_tile;
    std::shared_ptr<ov::op::v0::Parameter> q;
    std::shared_ptr<ov::op::v0::Parameter> mask_tile;
};

// Helper struct: Holds f32-converted nodes from input parameters for computation
// All computations are performed in f32 for numerical stability
struct HFATileF32Nodes {
    std::shared_ptr<ov::Node> past_acc_f32;
    std::shared_ptr<ov::Node> past_max_f32;
    std::shared_ptr<ov::Node> past_d_f32;
    std::shared_ptr<ov::Node> k_tile_f32;
    std::shared_ptr<ov::Node> v_tile_f32;
    std::shared_ptr<ov::Node> q_f32;
    std::shared_ptr<ov::Node> mask_tile_f32;
};

// Helper struct: Flash attention computation results (all in f32 precision)
// Contains: acc (accumulator), maxx (maximum values), d (normalization denominator)
struct FlashAttentionResults {
    ov::Output<ov::Node> acc;
    ov::Output<ov::Node> maxx;
    ov::Output<ov::Node> d;
};

// ============================================================================
// Helper function: Create input parameters for HFA tile model
// ============================================================================
// state_dtype  : element type for past_acc / past_max / past_d (internal HFA state;
//               typically f16 to match KV-block storage dtype).
// kv_tile_dtype: element type for k_tile / v_tile (the KV slice fed into each tile).
//               May differ from state_dtype — e.g. f32 for the final tile that
//               receives the freshly-computed present-KV from the upstream graph,
//               vs f16 for regular tiles that read stored KV blocks.
// ============================================================================
static HFATileInputs create_hfa_tile_inputs(const ov::Shape& q_shape,
                                            const ov::element::Type& state_dtype,
                                            const ov::element::Type& kv_tile_dtype,
                                            const ov::element::Type& q_dtype,
                                            const ov::element::Type& mask_dtype,
                                            int64_t tile_size,
                                            size_t kv_num_heads,
                                            bool v_transposed = true) {
    auto batch = q_shape[0];
    auto num_heads = q_shape[1];
    auto seq_len = q_shape[2];
    auto head_dim = q_shape[3];

    HFATileInputs inputs;

    auto set_param_name = [](std::shared_ptr<ov::op::v0::Parameter>& param, HFATileInputId id) {
        const char* name = hfa_tile_input_id_to_string(id);
        param->set_friendly_name(name);
        param->output(0).get_tensor().set_names({name});
    };

    // State tensors (acc / max / d) use state_dtype so they stay consistent between
    // the regular tile output and the next tile's input without any conversion.
    // past_acc: [batch, num_heads, seq_len, head_dim]
    inputs.past_acc =
        std::make_shared<ov::op::v0::Parameter>(state_dtype, ov::Shape{batch, num_heads, seq_len, head_dim});
    set_param_name(inputs.past_acc, HFATileInputId::PAST_ACC);

    // past_max: [batch, num_heads, seq_len, 1]
    inputs.past_max = std::make_shared<ov::op::v0::Parameter>(state_dtype, ov::Shape{batch, num_heads, seq_len, 1});
    set_param_name(inputs.past_max, HFATileInputId::PAST_MAX);

    // past_d: [batch, num_heads, seq_len, 1]
    inputs.past_d = std::make_shared<ov::op::v0::Parameter>(state_dtype, ov::Shape{batch, num_heads, seq_len, 1});
    set_param_name(inputs.past_d, HFATileInputId::PAST_D);

    // KV tile tensors use kv_tile_dtype (may differ from state_dtype).
    // k_tile: [batch, kv_num_heads, tile_size, head_dim]
    inputs.k_tile = std::make_shared<ov::op::v0::Parameter>(
        kv_tile_dtype,
        ov::Shape{batch, kv_num_heads, static_cast<size_t>(tile_size), head_dim});
    set_param_name(inputs.k_tile, HFATileInputId::K_TILE);

    // v_tile: [batch, kv_num_heads, head_dim, tile_size] when V is pre-transposed by OptimizeValueTensors,
    //          [batch, kv_num_heads, tile_size, head_dim] when V is in normal (non-transposed) layout.
    if (v_transposed) {
        inputs.v_tile = std::make_shared<ov::op::v0::Parameter>(
            kv_tile_dtype,
            ov::Shape{batch, kv_num_heads, head_dim, static_cast<size_t>(tile_size)});
    } else {
        inputs.v_tile = std::make_shared<ov::op::v0::Parameter>(
            kv_tile_dtype,
            ov::Shape{batch, kv_num_heads, static_cast<size_t>(tile_size), head_dim});
    }
    set_param_name(inputs.v_tile, HFATileInputId::V_TILE);

    // q: [batch, num_heads, seq_len, head_dim]
    // Q may run at a different precision from KV cache (e.g. f32 vs f16); use q_dtype.
    inputs.q = std::make_shared<ov::op::v0::Parameter>(q_dtype, ov::Shape{batch, num_heads, seq_len, head_dim});
    set_param_name(inputs.q, HFATileInputId::Q);

    // mask_tile: [batch, 1, seq_len, tile_size]
    // - seq_len (dim 2): Q sequence length (actual, may be 1 after PropagateSliceUp)
    // - tile_size (dim 3): KV tile length (original query_length, e.g., 1024)
    inputs.mask_tile =
        std::make_shared<ov::op::v0::Parameter>(mask_dtype,
                                                ov::Shape{batch, 1, seq_len, static_cast<size_t>(tile_size)});
    set_param_name(inputs.mask_tile, HFATileInputId::MASK_TILE);

    return inputs;
}

// ============================================================================
// Helper function: Convert input parameters to f32
// ============================================================================
static HFATileF32Nodes convert_inputs_to_f32(const HFATileInputs& inputs,
                                             const ov::element::Type& mask_dtype,
                                             const ov::element::Type& compute_dtype,
                                             bool use_mask = true) {
    HFATileF32Nodes f32_nodes;

    f32_nodes.past_acc_f32 = std::make_shared<ov::op::v0::Convert>(inputs.past_acc, compute_dtype);
    f32_nodes.past_acc_f32->set_friendly_name("past_acc_f32");

    f32_nodes.past_max_f32 = std::make_shared<ov::op::v0::Convert>(inputs.past_max, compute_dtype);
    f32_nodes.past_max_f32->set_friendly_name("past_max_f32");

    f32_nodes.past_d_f32 = std::make_shared<ov::op::v0::Convert>(inputs.past_d, compute_dtype);
    f32_nodes.past_d_f32->set_friendly_name("past_d_f32");

    f32_nodes.k_tile_f32 = std::make_shared<ov::op::v0::Convert>(inputs.k_tile, compute_dtype);
    f32_nodes.k_tile_f32->set_friendly_name("k_tile_f32");

    f32_nodes.v_tile_f32 = std::make_shared<ov::op::v0::Convert>(inputs.v_tile, compute_dtype);
    f32_nodes.v_tile_f32->set_friendly_name("v_tile_f32");

    f32_nodes.q_f32 = std::make_shared<ov::op::v0::Convert>(inputs.q, compute_dtype);
    f32_nodes.q_f32->set_friendly_name("q_f32");

    if (use_mask) {
        // Convert mask to f32 if needed
        if (mask_dtype == compute_dtype) {
            f32_nodes.mask_tile_f32 = inputs.mask_tile;
        } else {
            f32_nodes.mask_tile_f32 = std::make_shared<ov::op::v0::Convert>(inputs.mask_tile, compute_dtype);
            f32_nodes.mask_tile_f32->set_friendly_name("mask_tile_f32");
        }
    }

    return f32_nodes;
}

// ============================================================================
// Helper function: Execute flash attention tile implementation using NPU fused op
// ============================================================================
static FlashAttentionResults execute_fused_flash_attention(const HFATileF32Nodes& f32_nodes,
                                                           const std::shared_ptr<ov::Node>& q_input,
                                                           const std::shared_ptr<ov::Node>& k_input,
                                                           const std::shared_ptr<ov::Node>& v_input,
                                                           bool is_last_tile = false,
                                                           bool is_first_tile = false,
                                                           bool v_transposed = true) {
    ov::intel_npu::op::FlashAttentionTile::Config config;
    config.is_head = is_first_tile;
    config.is_tail = is_last_tile;

    auto v_shape = v_input->get_output_partial_shape(0);
    auto rank = v_shape.rank().get_length();
    if (rank != 4)
        OPENVINO_THROW("v_input rank must be 4 for flash attention");

    // When V is pre-transposed by OptimizeValueTensors, the tile parameter is [B,H,head_dim,tile_size];
    // we transpose it back to [B,H,tile_size,head_dim] before feeding FlashAttentionTile (which expects
    // normal [B,H,seq_len,head_dim] layout).  When V was NOT transposed, the tile parameter already
    // holds normal layout [B,H,tile_size,head_dim] and no transpose is needed.
    std::shared_ptr<ov::Node> v_for_attn;
    if (v_transposed) {
        std::vector<int64_t> transpose_v_order({0, 1, 3, 2});
        auto transpose_order = std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                                                      ov::Shape{static_cast<size_t>(rank)},
                                                                      transpose_v_order);
        auto v_transpose = std::make_shared<ov::op::v1::Transpose>(v_input, transpose_order);
        v_transpose->set_friendly_name("v_input_transposed");
        v_for_attn = v_transpose;
    } else {
        // V is already in [B,H,tile_size,head_dim] — pass directly.
        v_for_attn = v_input;
    }

    auto squeeze = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});

    auto past_max_squeezed = std::make_shared<ov::op::v0::Squeeze>(f32_nodes.past_max_f32, squeeze);
    past_max_squeezed->set_friendly_name("past_max_squeezed");

    auto past_sum_squeezed = std::make_shared<ov::op::v0::Squeeze>(f32_nodes.past_d_f32, squeeze);
    past_sum_squeezed->set_friendly_name("past_sum_squeezed");

    const bool use_mask = is_last_tile || static_cast<bool>(f32_nodes.mask_tile_f32);
    OPENVINO_ASSERT(!is_last_tile || f32_nodes.mask_tile_f32,
                    "Final fused HFA tile requires mask input, but mask_tile_f32 is missing");

    std::shared_ptr<ov::intel_npu::op::FlashAttentionTile> flash_attn_tile;
    if (use_mask) {
        flash_attn_tile = std::make_shared<ov::intel_npu::op::FlashAttentionTile>(q_input,
                                                                                  k_input,
                                                                                  v_for_attn,
                                                                                  f32_nodes.past_acc_f32,
                                                                                  past_max_squeezed,
                                                                                  past_sum_squeezed,
                                                                                  f32_nodes.mask_tile_f32,
                                                                                  config);
    } else {
        flash_attn_tile = std::make_shared<ov::intel_npu::op::FlashAttentionTile>(q_input,
                                                                                  k_input,
                                                                                  v_for_attn,
                                                                                  f32_nodes.past_acc_f32,
                                                                                  past_max_squeezed,
                                                                                  past_sum_squeezed,
                                                                                  config);
    }

    flash_attn_tile->set_friendly_name("npu_op_flash_attention_tile");
    FlashAttentionResults results;
    results.acc = flash_attn_tile->output(0);
    results.maxx = flash_attn_tile->output(1);
    results.d = flash_attn_tile->output(2);
    return results;
}

// ============================================================================
// Helper function: Execute flash attention algorithm (unified implementation)
// Supports both traditional broadcast and loop-based grouped computation
// ============================================================================
// Parameters:
//   use_grouped: If true, uses loop-based grouped computation (Q/P reshape)
//                If false, uses traditional broadcast K/V approach
static FlashAttentionResults execute_host_flash_attention(const HFATileF32Nodes& f32_nodes,
                                                          const std::shared_ptr<ov::Node>& q_input,
                                                          const std::shared_ptr<ov::Node>& k_input,
                                                          const std::shared_ptr<ov::Node>& v_input,
                                                          size_t batch,
                                                          size_t num_heads,
                                                          size_t kv_num_heads,
                                                          size_t seq_len,
                                                          size_t tile_size,
                                                          size_t head_dim,
                                                          bool use_grouped = false) {
    FlashAttentionResults results;

    // ========================================================================
    // Step 1: Compute QK (method differs based on use_grouped flag)
    // ========================================================================
    std::shared_ptr<ov::Node> qk;

    if (use_grouped) {
        // Loop-based grouped computation: Q and K are grouped format
        // Q_input:  [batch, kv_num_heads, factor * seq_len, head_dim]
        // K_input:  [batch, kv_num_heads, tile_size, head_dim]
        // QK_grouped: [batch, kv_num_heads, factor * seq_len, tile_size]
        auto qk_grouped = std::make_shared<ov::op::v0::MatMul>(q_input, k_input, false, true);
        qk_grouped->set_friendly_name("qk_grouped");

        // Reshape QK back: [batch, kv_num_heads, factor * seq_len, tile_size] -> [batch, num_heads, seq_len, tile_size]
        auto qk_reshape_pattern =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                                   ov::Shape{4},
                                                   std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                        static_cast<int64_t>(num_heads),
                                                                        static_cast<int64_t>(seq_len),
                                                                        static_cast<int64_t>(tile_size)});
        qk = std::make_shared<ov::op::v1::Reshape>(qk_grouped, qk_reshape_pattern, false);
        qk->set_friendly_name("qk");
    } else {
        // Traditional broadcast computation: use broadcast K directly
        // Q_input:  [batch, num_heads, seq_len, head_dim]
        // K_input:  [batch, num_heads, tile_size, head_dim] (already broadcast)
        // QK:       [batch, num_heads, seq_len, tile_size]
        qk = std::make_shared<ov::op::v0::MatMul>(q_input, k_input, false, true);
        qk->set_friendly_name("qk");
    }

    // ========================================================================
    // Step 2: Flash Attention core algorithm (same for both methods)
    // ========================================================================

    // qkm = qk + mask
    std::shared_ptr<ov::Node> qkm = qk;
    if (f32_nodes.mask_tile_f32) {
        qkm = std::make_shared<ov::op::v1::Add>(qk, f32_nodes.mask_tile_f32);
        qkm->set_friendly_name("qkm");
    }

    // maxx = max(past_max, reduce_max(qkm, axis=-1, keepdims=True))
    auto axes_const = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto qkm_max = std::make_shared<ov::op::v1::ReduceMax>(qkm, axes_const, true);
    qkm_max->set_friendly_name("qkm_max");

    auto maxx_node = std::make_shared<ov::op::v1::Maximum>(qkm_max, f32_nodes.past_max_f32);
    maxx_node->set_friendly_name("maxx");
    results.maxx = maxx_node->output(0);

    // p = exp(qkm - maxx)
    auto qkm_sub_maxx = std::make_shared<ov::op::v1::Subtract>(qkm, results.maxx);
    auto p = std::make_shared<ov::op::v0::Exp>(qkm_sub_maxx);
    p->set_friendly_name("p");

    // l = reduce_sum(p, axis=-1, keepdims=True)
    auto l = std::make_shared<ov::op::v1::ReduceSum>(p, axes_const, true);
    l->set_friendly_name("l");

    // alpha = exp(past_max - maxx)
    auto past_max_sub_maxx = std::make_shared<ov::op::v1::Subtract>(f32_nodes.past_max_f32, results.maxx);
    auto alpha = std::make_shared<ov::op::v0::Exp>(past_max_sub_maxx);
    alpha->set_friendly_name("alpha");

    // d = past_d * alpha + l
    auto past_d_alpha = std::make_shared<ov::op::v1::Multiply>(f32_nodes.past_d_f32, alpha);
    auto d_node = std::make_shared<ov::op::v1::Add>(past_d_alpha, l);
    d_node->set_friendly_name("d");
    results.d = d_node->output(0);

    // ========================================================================
    // Step 3: Compute PV and final accumulator (method differs based on use_grouped flag)
    // ========================================================================

    auto past_acc_alpha = std::make_shared<ov::op::v1::Multiply>(f32_nodes.past_acc_f32, alpha);
    std::shared_ptr<ov::Node> pv;

    if (use_grouped) {
        // Loop-based grouped computation: reshape P, multiply with V, reshape back
        size_t factor = num_heads / kv_num_heads;

        // Reshape P for grouped V multiplication: [batch, num_heads, seq_len, tile_size]
        //                                      -> [batch, kv_num_heads, factor * seq_len, tile_size]
        auto p_reshape_pattern =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                                   ov::Shape{4},
                                                   std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                        static_cast<int64_t>(kv_num_heads),
                                                                        static_cast<int64_t>(factor * seq_len),
                                                                        static_cast<int64_t>(tile_size)});
        auto p_grouped = std::make_shared<ov::op::v1::Reshape>(p, p_reshape_pattern, false);
        p_grouped->set_friendly_name("p_grouped");

        // pv_grouped = matmul(p_grouped, v^T)
        // P_grouped: [batch, kv_num_heads, factor * seq_len, tile_size]
        // V_input:   [batch, kv_num_heads, head_dim, tile_size]
        // PV_grouped: [batch, kv_num_heads, factor * seq_len, head_dim]
        auto pv_grouped = std::make_shared<ov::op::v0::MatMul>(p_grouped, v_input, false, true);
        pv_grouped->set_friendly_name("pv_grouped");

        // Reshape PV back: [batch, kv_num_heads, factor * seq_len, head_dim] -> [batch, num_heads, seq_len, head_dim]
        auto pv_reshape_pattern =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                                   ov::Shape{4},
                                                   std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                        static_cast<int64_t>(num_heads),
                                                                        static_cast<int64_t>(seq_len),
                                                                        static_cast<int64_t>(head_dim)});
        pv = std::make_shared<ov::op::v1::Reshape>(pv_grouped, pv_reshape_pattern, false);
        pv->set_friendly_name("pv");
    } else {
        // Traditional broadcast computation: use broadcast V directly
        // P:        [batch, num_heads, seq_len, tile_size]
        // V_input:  [batch, num_heads, head_dim, tile_size] (already broadcast)
        // PV:       [batch, num_heads, seq_len, head_dim]
        pv = std::make_shared<ov::op::v0::MatMul>(p, v_input, false, true);
        pv->set_friendly_name("pv");
    }

    // acc = past_acc * alpha + pv
    auto acc_node = std::make_shared<ov::op::v1::Add>(past_acc_alpha, pv);
    acc_node->set_friendly_name("acc");
    results.acc = acc_node->output(0);

    return results;
}

// ============================================================================
// Helper function: Broadcast KV from kv_num_heads to num_heads
// ============================================================================
static std::pair<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>> broadcast_kv_tiles(
    const std::shared_ptr<ov::Node>& k_tile_f32,
    const std::shared_ptr<ov::Node>& v_tile_f32,
    size_t batch,
    size_t num_heads,
    size_t kv_num_heads,
    size_t tile_size,
    size_t head_dim) {
    size_t head_expansion = num_heads / kv_num_heads;

    // Broadcast K: [batch, kv_num_heads, tile_size, head_dim] -> [batch, num_heads, tile_size, head_dim]
    auto unsqueeze_axes_k =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
    auto k_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(k_tile_f32, unsqueeze_axes_k);

    auto repeats_k =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{5},
                                               std::vector<int64_t>{1, 1, static_cast<int64_t>(head_expansion), 1, 1});
    auto k_tiled = std::make_shared<ov::op::v0::Tile>(k_unsqueezed, repeats_k);

    auto k_reshape_pattern =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{4},
                                               std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                    static_cast<int64_t>(num_heads),
                                                                    static_cast<int64_t>(tile_size),
                                                                    static_cast<int64_t>(head_dim)});
    auto k_tile_broadcast = std::make_shared<ov::op::v1::Reshape>(k_tiled, k_reshape_pattern, false);
    k_tile_broadcast->set_friendly_name("k_tile_broadcast");

    // Broadcast V: [batch, kv_num_heads, head_dim, tile_size] -> [batch, num_heads, head_dim, tile_size]
    auto unsqueeze_axes_v =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
    auto v_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(v_tile_f32, unsqueeze_axes_v);

    auto repeats_v =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{5},
                                               std::vector<int64_t>{1, 1, static_cast<int64_t>(head_expansion), 1, 1});
    auto v_tiled = std::make_shared<ov::op::v0::Tile>(v_unsqueezed, repeats_v);

    auto v_reshape_pattern =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{4},
                                               std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                    static_cast<int64_t>(num_heads),
                                                                    static_cast<int64_t>(head_dim),
                                                                    static_cast<int64_t>(tile_size)});
    auto v_tile_broadcast = std::make_shared<ov::op::v1::Reshape>(v_tiled, v_reshape_pattern, false);
    v_tile_broadcast->set_friendly_name("v_tile_broadcast");

    return {k_tile_broadcast, v_tile_broadcast};
}

#if ENABLE_HFA_LOOP_BASED_COMPUTATION
// ============================================================================
// Helper function: Reshape Q for grouped computation (loop-based approach)
// Avoids materializing broadcasted K/V tensors by reshaping Q to match KV heads
// ============================================================================
// Q: [batch, num_heads, seq_len, head_dim] -> [batch, kv_num_heads, factor * seq_len, head_dim]
// where factor = num_heads / kv_num_heads
static std::shared_ptr<ov::Node> reshape_q_for_groups(const std::shared_ptr<ov::Node>& q_f32,
                                                      size_t batch,
                                                      size_t num_heads,
                                                      size_t kv_num_heads,
                                                      size_t seq_len,
                                                      size_t head_dim) {
    size_t factor = num_heads / kv_num_heads;

    // Reshape Q: [batch, num_heads, seq_len, head_dim] -> [batch, kv_num_heads, factor * seq_len, head_dim]
    auto q_reshape_pattern =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{4},
                                               std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                    static_cast<int64_t>(kv_num_heads),
                                                                    static_cast<int64_t>(factor * seq_len),
                                                                    static_cast<int64_t>(head_dim)});
    auto q_grouped = std::make_shared<ov::op::v1::Reshape>(q_f32, q_reshape_pattern, false);
    q_grouped->set_friendly_name("q_grouped");

    return q_grouped;
}
#endif  // ENABLE_HFA_LOOP_BASED_COMPUTATION

// ============================================================================
// Helper function: Create final tile model outputs (division, transpose, reshape)
// ============================================================================
static ov::ResultVector create_final_tile_outputs(const FlashAttentionResults& results,
                                                  const ov::element::Type& output_dtype,
                                                  size_t batch,
                                                  size_t seq_len,
                                                  size_t num_heads,
                                                  size_t head_dim,
                                                  bool fused_flash_attention = false) {
    std::shared_ptr<ov::Node> final_result;
    if (fused_flash_attention) {
        // If using FlashAttentionTile node, the output is already normalized, so skip division
        final_result = results.acc.get_node_shared_ptr();
        final_result->set_friendly_name("final_result");

    } else {
        // Division: result = acc / d
        final_result =
            std::make_shared<ov::op::v1::Divide>(results.acc.get_node_shared_ptr(), results.d.get_node_shared_ptr());
        final_result->set_friendly_name("final_result");
    }
    // Transpose (0,2,1,3): [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, num_heads, head_dim]
    auto transpose_order =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
    auto transposed_result = std::make_shared<ov::op::v1::Transpose>(final_result, transpose_order);
    transposed_result->set_friendly_name("transposed_result");

    // Reshape: [batch, seq_len, num_heads, head_dim] -> [batch, seq_len, num_heads*head_dim]
    auto reshape_pattern =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                               ov::Shape{3},
                                               std::vector<int64_t>{static_cast<int64_t>(batch),
                                                                    static_cast<int64_t>(seq_len),
                                                                    static_cast<int64_t>(num_heads * head_dim)});
    auto reshaped_result = std::make_shared<ov::op::v1::Reshape>(transposed_result, reshape_pattern, false);
    reshaped_result->set_friendly_name("reshaped_result");

    // Convert final output to original SDPA output dtype
    auto final_output = std::make_shared<ov::op::v0::Convert>(reshaped_result, output_dtype);
    final_output->set_friendly_name("final_output");
    final_output->output(0).get_tensor().set_names({"output"});

    // Create result - only ONE output
    auto out_result = std::make_shared<ov::op::v0::Result>(final_output);
    out_result->set_friendly_name("out_result");

    return {out_result};
}

// ============================================================================
// Helper function: Create regular tile model outputs (intermediate states: acc, max, d)
// ============================================================================
static ov::ResultVector create_regular_tile_outputs(const FlashAttentionResults& results,
                                                    const ov::element::Type& input_dtype) {
    // Convert outputs back to input_dtype (f16)
    auto acc_output = std::make_shared<ov::op::v0::Convert>(results.acc, input_dtype);
    acc_output->set_friendly_name("acc_output");
    acc_output->output(0).get_tensor().set_names({"acc"});

    auto maxx_output = std::make_shared<ov::op::v0::Convert>(results.maxx, input_dtype);
    maxx_output->set_friendly_name("maxx_output");
    maxx_output->output(0).get_tensor().set_names({"maxx"});

    auto d_output = std::make_shared<ov::op::v0::Convert>(results.d, input_dtype);
    d_output->set_friendly_name("d_output");
    d_output->output(0).get_tensor().set_names({"d"});

    // Create results
    auto out_acc = std::make_shared<ov::op::v0::Result>(acc_output);
    out_acc->set_friendly_name("out_acc");

    auto out_maxx = std::make_shared<ov::op::v0::Result>(maxx_output);
    out_maxx->set_friendly_name("out_maxx");

    auto out_d = std::make_shared<ov::op::v0::Result>(d_output);
    out_d->set_friendly_name("out_d");

    return {out_acc, out_maxx, out_d};
}

// ============================================================================
// Helper function: Create regular tile model outputs for single flash attention node (intermediate states: acc, max, d)
// ============================================================================
static ov::ResultVector create_regular_tile_outputs_fused(const FlashAttentionResults& results,
                                                          const ov::element::Type& input_dtype) {
    auto acc_output = std::make_shared<ov::op::v0::Convert>(results.acc, input_dtype);
    acc_output->set_friendly_name("acc_output");
    acc_output->output(0).get_tensor().set_names({"acc"});

    auto axes = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});

    auto maxx_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(results.maxx, axes);
    maxx_unsqueezed->set_friendly_name("maxx_unsqueezed");
    auto maxx_output = std::make_shared<ov::op::v0::Convert>(maxx_unsqueezed, input_dtype);
    maxx_output->set_friendly_name("maxx_output");
    maxx_output->output(0).get_tensor().set_names({"maxx"});

    auto d_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(results.d, axes);
    d_unsqueezed->set_friendly_name("d_unsqueezed");
    auto d_output = std::make_shared<ov::op::v0::Convert>(d_unsqueezed, input_dtype);
    d_output->set_friendly_name("d_output");
    d_output->output(0).get_tensor().set_names({"d"});

    // Create results
    auto out_acc = std::make_shared<ov::op::v0::Result>(acc_output);
    out_acc->set_friendly_name("out_acc");

    auto out_maxx = std::make_shared<ov::op::v0::Result>(maxx_output);
    out_maxx->set_friendly_name("out_maxx");

    auto out_d = std::make_shared<ov::op::v0::Result>(d_output);
    out_d->set_friendly_name("out_d");

    return {out_acc, out_maxx, out_d};
}

// ============================================================================
// Helper function: Create individual tile model (regular or final)
// ============================================================================
// Parameters:
//   state_dtype    : element type for past_acc / past_max / past_d state tensors
//                    (shared between regular and final tile — typically f16).
//   kv_tile_dtype  : element type for k_tile / v_tile.
//                    Regular tiles: f16 (KV-block storage dtype).
//                    Final tile:    f32 (present-KV output dtype from upstream graph).
//   is_final_tile  : If true, creates final tile with division/transpose/reshape.
//   output_dtype   : Output data type (only used when is_final_tile=true).
static std::shared_ptr<ov::Model> create_hfa_tile_model(const ov::Shape& q_shape,
                                                        const ov::element::Type& state_dtype,
                                                        const ov::element::Type& kv_tile_dtype,
                                                        const ov::element::Type& q_dtype,
                                                        const ov::element::Type& mask_dtype,
                                                        int64_t tile_size,
                                                        size_t kv_num_heads,
                                                        bool is_final_tile = false,
                                                        bool fused_flash_attention = false,
                                                        bool enable_mask_skipping = false,
                                                        bool v_transposed = true,
                                                        const ov::element::Type& output_dtype = ov::element::f16,
                                                        const KVDequantSpec& dequant = {},
                                                        bool host_no_mask = false) {
    // Only past (stored) KV is compressed; the final tile receives the freshly computed present KV.
    NPUW_ASSERT(!(is_final_tile && (dequant.key || dequant.value)) && "The final HFA tile has no dequantization");
    LOG_DEBUG("Creating HFA " << (is_final_tile ? "FINAL " : "") << "tile model with tile_size=" << tile_size
                              << ", kv_num_heads=" << kv_num_heads << ", state_dtype=" << state_dtype
                              << ", kv_tile_dtype=" << kv_tile_dtype << ", mask_dtype=" << mask_dtype
                              << (is_final_tile ? ", output_dtype=" + output_dtype.get_type_name() : "")
                              << ", fused_flash_attention=" << fused_flash_attention);

    // Extract dimensions
    NPUW_ASSERT(q_shape.size() == 4);
    auto batch = q_shape[0];
    auto num_heads = q_shape[1];
    auto seq_len = q_shape[2];
    auto head_dim = q_shape[3];

    NPUW_ASSERT(num_heads % kv_num_heads == 0 && "Q heads must be divisible by KV heads");

    auto compute_dtype = ov::element::f32;
    LOG_DEBUG("Using compute_dtype=f32 for all operations");

    // Create input parameters
    auto inputs = create_hfa_tile_inputs(q_shape,
                                         state_dtype,
                                         kv_tile_dtype,
                                         q_dtype,
                                         mask_dtype,
                                         tile_size,
                                         kv_num_heads,
                                         v_transposed);

    // Convert all inputs to f32.
    // For the fused operation only the final tile uses a mask, regular tiles skip mask for performance if
    // enable_mask_skipping is true (depending on the model mask type).
    // For the non-fused operation all tiles require mask
    const bool use_mask = !host_no_mask && (is_final_tile || !fused_flash_attention || !enable_mask_skipping);
    auto f32_nodes = convert_inputs_to_f32(inputs, mask_dtype, compute_dtype, use_mask);

    // Dequantization of an int8-compressed past KV tile: a separate subgraph in front of the attention
    // computation, so the attention (including the FlashAttentionTile op) keeps getting the f32 K and V
    // tiles it always does. Asymmetric: (x - zero_point) * scale, symmetric: x * scale.
    ov::ParameterVector quant_params;
    auto dequantize = [&](std::shared_ptr<ov::Node>& tile_f32,
                          const KVDequantSpec::Quantizer& quantizer,
                          HFATileQuantInputId scale_id,
                          HFATileQuantInputId zp_id,
                          const std::string& kv_name) {
        auto make_param = [&](const ov::element::Type& dtype, const ov::Shape& shape, HFATileQuantInputId id) {
            auto param = std::make_shared<ov::op::v0::Parameter>(dtype, shape);
            const char* name = hfa_tile_quant_input_id_to_string(id);
            param->set_friendly_name(name);
            param->output(0).get_tensor().set_names({name});
            quant_params.push_back(param);
            return param;
        };
        auto to_compute = [&](const std::shared_ptr<ov::Node>& node, const std::string& name) {
            if (node->get_output_element_type(0) == compute_dtype) {
                return node;
            }
            auto converted = std::make_shared<ov::op::v0::Convert>(node, compute_dtype);
            converted->set_friendly_name(name);
            return std::static_pointer_cast<ov::Node>(converted);
        };

        std::shared_ptr<ov::Node> dequantized = tile_f32;
        auto scale = make_param(quantizer.scale_dtype, quantizer.scale_shape, scale_id);
        if (quantizer.zp_dtype) {
            auto zp = make_param(*quantizer.zp_dtype, quantizer.zp_shape, zp_id);
            dequantized = std::make_shared<ov::op::v1::Subtract>(dequantized, to_compute(zp, kv_name + "_zp_f32"));
            dequantized->set_friendly_name(kv_name + "_zp_sub");
        }
        dequantized = std::make_shared<ov::op::v1::Multiply>(dequantized, to_compute(scale, kv_name + "_scale_f32"));
        dequantized->set_friendly_name(kv_name + "_dequantized");
        tile_f32 = dequantized;
    };
    if (dequant.key) {
        dequantize(f32_nodes.k_tile_f32,
                   *dequant.key,
                   HFATileQuantInputId::K_SCALE_TILE,
                   HFATileQuantInputId::K_ZP_TILE,
                   "k_tile");
    }
    if (dequant.value) {
        dequantize(f32_nodes.v_tile_f32,
                   *dequant.value,
                   HFATileQuantInputId::V_SCALE_TILE,
                   HFATileQuantInputId::V_ZP_TILE,
                   "v_tile");
    }

    FlashAttentionResults results;

#if ENABLE_HFA_LOOP_BASED_COMPUTATION
    // ========================================================================
    // Loop-based computation: Reshape Q to avoid K/V broadcast materialization
    // ========================================================================
    LOG_DEBUG("Using loop-based grouped computation (ENABLED) - avoids K/V broadcast");

    // Reshape Q for grouped computation
    auto q_grouped = reshape_q_for_groups(f32_nodes.q_f32, batch, num_heads, kv_num_heads, seq_len, head_dim);

    // Execute flash attention with grouped computation (K and V remain 4D, no broadcast)
    results = execute_host_flash_attention(f32_nodes,
                                           q_grouped,             // Q: grouped format
                                           f32_nodes.k_tile_f32,  // K: original 4D
                                           f32_nodes.v_tile_f32,  // V: original 4D
                                           batch,
                                           num_heads,
                                           kv_num_heads,
                                           seq_len,
                                           tile_size,
                                           head_dim,
                                           true);  // use_grouped = true
#else
    // ========================================================================
    // Traditional broadcast-based computation: Materialize K/V broadcast
    // ========================================================================
    LOG_DEBUG("Using traditional broadcast computation (DISABLED loop-based) - materializes K/V broadcast");

    if (fused_flash_attention) {
        // Execute fused flash attention node MHA, GQA
        results = execute_fused_flash_attention(f32_nodes,
                                                f32_nodes.q_f32,
                                                f32_nodes.k_tile_f32,
                                                f32_nodes.v_tile_f32,
                                                is_final_tile,
                                                false,  // is_first_tile
                                                v_transposed);
    } else {
        // Broadcast K and V tiles from kv_num_heads to num_heads
        auto [k_broadcast, v_broadcast] = broadcast_kv_tiles(f32_nodes.k_tile_f32,
                                                             f32_nodes.v_tile_f32,
                                                             batch,
                                                             num_heads,
                                                             kv_num_heads,
                                                             tile_size,
                                                             head_dim);

        // Execute flash attention algorithm with broadcasted K/V
        results = execute_host_flash_attention(f32_nodes,
                                               f32_nodes.q_f32,  // Q: original 4D
                                               k_broadcast,      // K: broadcast to num_heads
                                               v_broadcast,      // V: broadcast to num_heads
                                               batch,
                                               num_heads,
                                               kv_num_heads,
                                               seq_len,
                                               tile_size,
                                               head_dim,
                                               false);  // use_grouped = false
    }
#endif  // ENABLE_HFA_LOOP_BASED_COMPUTATION

    // Create model outputs and name based on tile type
    ov::ResultVector model_results;
    std::string model_name;

    if (is_final_tile) {
        // === FINAL TILE: Add division, transpose and reshape for final output ===
        model_results = create_final_tile_outputs(results,
                                                  output_dtype,
                                                  batch,
                                                  seq_len,
                                                  num_heads,
                                                  head_dim,
                                                  fused_flash_attention);
        model_name = "HFA_Final_Tile";
        LOG_DEBUG("HFA FINAL tile model created: state=" << state_dtype << ", kv_tile=" << kv_tile_dtype << ", compute="
                                                         << compute_dtype << ", output=" << output_dtype);
    } else {
        // === REGULAR TILE: Output intermediate states (acc, max, d) ===
        // State outputs use state_dtype so they can be directly reused as the next
        // tile's state inputs without any type conversion.
        if (fused_flash_attention) {
            LOG_DEBUG("Using fused flash attention implementation - outputs acc, max, d from separate nodes");
            model_results = create_regular_tile_outputs_fused(results, state_dtype);

        } else {
            LOG_DEBUG("Using host flash attention implementation - outputs acc, max, d from the same node");
            model_results = create_regular_tile_outputs(results, state_dtype);
        }
        model_name = "HFA_Tile";
        LOG_DEBUG("HFA tile model created: state=" << state_dtype << ", kv_tile=" << kv_tile_dtype
                                                   << ", compute=" << compute_dtype << ", state_out=" << state_dtype);
    }

    // Create model parameters
    ov::ParameterVector model_params =
        {inputs.past_acc, inputs.past_max, inputs.past_d, inputs.k_tile, inputs.v_tile, inputs.q};
    if (use_mask) {
        model_params.push_back(inputs.mask_tile);
    }
    // The dequantization inputs come last: the leading inputs have to stay in the same order as in the
    // final tile model. They are found by name.
    model_params.insert(model_params.end(), quant_params.begin(), quant_params.end());

    // Create and return model
    return std::make_shared<ov::Model>(model_results, model_params, model_name);
}

// ============================================================================
// Helper function: Extract actual Parameter by skipping Convert nodes
// ============================================================================
static std::shared_ptr<ov::Node> skip_convert_nodes(const std::shared_ptr<ov::Node>& node) {
    auto current = node;
    while (current && ov::is_type<ov::op::v0::Convert>(current.get())) {
        if (current->get_input_size() > 0) {
            current = current->get_input_node_shared_ptr(0);
        } else {
            break;
        }
    }
    return current;
}

static std::shared_ptr<ov::op::v0::Parameter> find_host_mask_parameter(const std::shared_ptr<ov::Node>& add) {
    auto node = add->get_input_node_shared_ptr(1);
    while (!ov::is_type<ov::op::v0::Parameter>(node)) {
        if (!ov::is_type<ov::op::v0::Convert>(node) && !ov::is_type<ov::op::v1::Reshape>(node)) {
            return nullptr;
        }
        node = node->get_input_node_shared_ptr(0);
    }
    return ov::as_type_ptr<ov::op::v0::Parameter>(node);
}

// ============================================================================
// Pattern: dequantization of an int8-compressed past KV block
// ============================================================================
// The KV cache compression (run_kv_cache_dynamic_quantization_passes) puts this subgraph between each past
// KV parameter and the KV Concat:
//   symmetric  : Multiply( Convert(data), scale )
//   asymmetric : Multiply( Subtract( Convert(data), Convert(zero_point) ), scale )
// data, scale and zero_point are Parameters of the attention function (Converts may be omitted, and the
// Multiply operands may come in either order). Anything else is not recognized.
struct KVDequantMatch {
    std::shared_ptr<ov::op::v0::Parameter> data;
    std::shared_ptr<ov::op::v0::Parameter> scale;
    std::shared_ptr<ov::op::v0::Parameter> zero_point;  // empty for symmetric quantization
};

static std::shared_ptr<ov::op::v0::Parameter> as_parameter(const std::shared_ptr<ov::Node>& node) {
    return ov::as_type_ptr<ov::op::v0::Parameter>(skip_convert_nodes(node));
}

static std::optional<KVDequantMatch> match_kv_dequantization(const std::shared_ptr<ov::Node>& node) {
    auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(node);
    if (!multiply) {
        return std::nullopt;
    }
    for (std::size_t scale_input = 0; scale_input < 2; ++scale_input) {
        auto scale = as_parameter(multiply->get_input_node_shared_ptr(scale_input));
        if (!scale || !scale->get_output_element_type(0).is_real()) {
            continue;
        }

        KVDequantMatch match;
        match.scale = scale;
        auto data_node = skip_convert_nodes(multiply->get_input_node_shared_ptr(1 - scale_input));
        if (auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(data_node)) {
            match.data = as_parameter(subtract->get_input_node_shared_ptr(0));
            match.zero_point = as_parameter(subtract->get_input_node_shared_ptr(1));
            if (!match.zero_point || !match.zero_point->get_output_element_type(0).is_integral_number()) {
                continue;
            }
        } else {
            match.data = ov::as_type_ptr<ov::op::v0::Parameter>(data_node);
        }
        if (match.data && match.data->get_output_element_type(0).is_integral_number()) {
            return match;
        }
    }
    return std::nullopt;
}

// What the past inputs of a KV Concat look like: plain (possibly converted) block parameters, or
// dequantized int8 blocks. Taken from the first input; build_sdpa_param_mapping checks that all past
// inputs agree.
struct PastKVLayout {
    bool quantized = false;
    ov::element::Type block_dtype;  // dtype of the past block tensors as the runtime holds them
    ov::Shape data_shape;           // of the first block (quantized layout only)
    ov::element::Type scale_dtype;
    ov::Shape scale_shape;  // of the first block
    std::optional<ov::element::Type> zp_dtype;
    ov::Shape zp_shape;  // of the first block
};

static PastKVLayout analyze_past_kv_layout(const std::shared_ptr<ov::Node>& concat_node) {
    PastKVLayout layout;
    auto first = concat_node->get_input_node_shared_ptr(0);
    if (auto match = match_kv_dequantization(first)) {
        layout.quantized = true;
        layout.block_dtype = match->data->get_output_element_type(0);
        layout.data_shape = match->data->get_output_shape(0);
        layout.scale_dtype = match->scale->get_output_element_type(0);
        layout.scale_shape = match->scale->get_output_shape(0);
        if (match->zero_point) {
            layout.zp_dtype = match->zero_point->get_output_element_type(0);
            layout.zp_shape = match->zero_point->get_output_shape(0);
        }
    } else {
        layout.block_dtype = skip_convert_nodes(first)->get_output_element_type(0);
    }
    return layout;
}

// ============================================================================
// Helper function: Build SDPA parameter index mapping
// ============================================================================
// Returns false when the past KV blocks of a Concat are compressed inconsistently (HFA cannot handle them).
static bool build_sdpa_param_mapping(HostFlashAttention& hfa,
                                     const std::shared_ptr<ov::Model>& model,
                                     const ov::npuw::util::SDPAPatternNodes& pattern_nodes) {
    LOG_INFO("Building SDPA input parameter index mapping...");

    // Helper lambda to safely extract parameter from node (skipping Convert ops)
    auto extract_param = [&](const std::shared_ptr<ov::Node>& node) -> std::shared_ptr<ov::op::v0::Parameter> {
        return ov::as_type_ptr<ov::op::v0::Parameter>(skip_convert_nodes(node));
    };

    // Extract Q (query) parameter - input 0 of MatMul1
    if (auto q_param = extract_param(pattern_nodes.matmul1_node->get_input_node_shared_ptr(0))) {
        hfa._query_param_idx = model->get_parameter_index(q_param);
    }

    // Extract past KV parameters from a Concat node: all inputs except the last are treated as
    // past (one entry in non-block mode, multiple entries in block mode); the last input is
    // the present key/value. Key and value follow identical logic.
    auto extract_kv_params = [&](const std::shared_ptr<ov::Node>& concat_node,
                                 std::vector<std::size_t>& block_indices,
                                 std::vector<std::size_t>& scale_indices,
                                 std::vector<std::size_t>& zp_indices,
                                 std::size_t& present_idx_out,
                                 const char* kv_name) -> bool {
        if (!concat_node)
            return true;
        const size_t n = concat_node->get_input_size();
        block_indices.clear();
        scale_indices.clear();
        zp_indices.clear();
        block_indices.reserve(n - 1);
        for (size_t i = 0; i < n - 1; ++i) {
            auto input = concat_node->get_input_node_shared_ptr(i);
            if (auto param = extract_param(input)) {
                const std::size_t idx = model->get_parameter_index(param);
                block_indices.push_back(idx);
                LOG_DEBUG("  Found " << kv_name << " block[" << i << "] at parameter index " << idx);
            } else if (auto dequant = match_kv_dequantization(input)) {
                // int8-compressed block: the quantized data is the block, the scale and zero-point
                // parameters travel with it.
                const std::size_t idx = model->get_parameter_index(dequant->data);
                block_indices.push_back(idx);
                scale_indices.push_back(model->get_parameter_index(dequant->scale));
                if (dequant->zero_point) {
                    zp_indices.push_back(model->get_parameter_index(dequant->zero_point));
                }
                LOG_DEBUG("  Found int8 " << kv_name << " block[" << i << "] at parameter index " << idx
                                          << (dequant->zero_point ? " (asymmetric)" : " (symmetric)"));
            } else {
                LOG_WARN("Could not extract parameter from " << kv_name << " Concat input[" << i << "]");
            }
        }
        // A past cache is either completely compressed or not at all, and symmetric or asymmetric as a whole.
        const bool consistent =
            (scale_indices.empty() || scale_indices.size() == block_indices.size()) &&
            (zp_indices.empty() || (zp_indices.size() == block_indices.size() && !scale_indices.empty())) &&
            (scale_indices.empty() || block_indices.size() == n - 1);
        if (!consistent) {
            LOG_WARN("Inconsistent compression of the past " << kv_name << " blocks, HFA is not applicable");
            return false;
        }
        if (auto param = extract_param(concat_node->get_input_node_shared_ptr(n - 1))) {
            present_idx_out = model->get_parameter_index(param);
            LOG_DEBUG("  Found " << kv_name << "_present at parameter index " << present_idx_out);
        }
        return true;
    };

    if (!extract_kv_params(pattern_nodes.past_key_concat_node,
                           hfa._past_key_block_indices,
                           hfa._past_key_scale_indices,
                           hfa._past_key_zp_indices,
                           hfa._present_key_param_idx,
                           "past_key") ||
        !extract_kv_params(pattern_nodes.past_value_concat_node,
                           hfa._past_value_block_indices,
                           hfa._past_value_scale_indices,
                           hfa._past_value_zp_indices,
                           hfa._present_value_param_idx,
                           "past_value")) {
        return false;
    }

    // Extract mask parameter - input 1 of add_node
    if (auto add_param = extract_param(pattern_nodes.add_node->get_input_node_shared_ptr(1))) {
        hfa._attention_mask_param_idx = model->get_parameter_index(add_param);
    }
    if (hfa._host_mask) {
        auto param = find_host_mask_parameter(pattern_nodes.add_node);
        OPENVINO_ASSERT(param, "NPUW_ATTN_HFA_HOST_MASK: cannot find attention_mask parameter");
        hfa._attention_mask_param_idx = model->get_parameter_index(param);
    }

    LOG_INFO("Built SDPA input mapping: query="
             << hfa._query_param_idx << ", present_key=" << hfa._present_key_param_idx
             << ", present_value=" << hfa._present_value_param_idx << ", mask=" << hfa._attention_mask_param_idx);
    LOG_INFO("  Past key blocks: " << hfa._past_key_block_indices.size());
    LOG_INFO("  Past value blocks: " << hfa._past_value_block_indices.size());

    // Print KV cache blocks
    LOG_DEBUG("Past key blocks (" << hfa._past_key_block_indices.size() << "):");
    for (size_t i = 0; i < hfa._past_key_block_indices.size(); ++i) {
        LOG_DEBUG("  block[" << i << "] -> parameter[" << hfa._past_key_block_indices[i] << "]");
    }

    LOG_DEBUG("Past value blocks (" << hfa._past_value_block_indices.size() << "):");
    for (size_t i = 0; i < hfa._past_value_block_indices.size(); ++i) {
        LOG_DEBUG("  block[" << i << "] -> parameter[" << hfa._past_value_block_indices[i] << "]");
    }

    LOG_DEBUG("=============================================");
    return true;
}

// ============================================================================
// Helper function: Build tile model parameter index mapping
// ============================================================================
static void build_tile_param_mapping(HostFlashAttention& hfa, const std::shared_ptr<ov::Model>& tile_model) {
    LOG_INFO("Building HFA Tile Model input index mapping...");

    // Parse tile model inputs by their tensor names
    // Expected input order: [past_acc, past_max, past_d, k_tile, v_tile, q, mask_tile]
    const auto& tile_inputs = tile_model->inputs();
    for (std::size_t i = 0; i < tile_inputs.size(); ++i) {
        const auto& tensor_names = tile_inputs[i].get_names();
        if (tensor_names.empty()) {
            LOG_WARN("Tile model input[" << i << "] has no tensor name");
            continue;
        }

        const std::string& name = *tensor_names.begin();

        // Map tensor name to enum ID
        if (name == hfa_tile_input_id_to_string(HFATileInputId::PAST_ACC)) {
            hfa._tile_param_index_map[HFATileInputId::PAST_ACC] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::PAST_MAX)) {
            hfa._tile_param_index_map[HFATileInputId::PAST_MAX] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::PAST_D)) {
            hfa._tile_param_index_map[HFATileInputId::PAST_D] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::K_TILE)) {
            hfa._tile_param_index_map[HFATileInputId::K_TILE] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::V_TILE)) {
            hfa._tile_param_index_map[HFATileInputId::V_TILE] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::Q)) {
            hfa._tile_param_index_map[HFATileInputId::Q] = i;
        } else if (name == hfa_tile_input_id_to_string(HFATileInputId::MASK_TILE)) {
            hfa._tile_param_index_map[HFATileInputId::MASK_TILE] = i;
        } else {
            LOG_WARN("Unknown tile model input name: " << name);
        }
    }

    // Print the tile input mapping
    LOG_DEBUG("");
    LOG_DEBUG("========== HFA Tile Model Input Mapping ==========");
    LOG_DEBUG("Total entries: " << hfa._tile_param_index_map.size());

    for (const auto& [input_id, input_idx] : hfa._tile_param_index_map) {
        LOG_DEBUG("  " << hfa_tile_input_id_to_string(input_id) << " -> input[" << input_idx << "]");
    }
    LOG_DEBUG("==================================================");
}

// ============================================================================
// Helper function: Build the dequantization input index mapping of the REGULAR tile model
// ============================================================================
static void build_regular_tile_quant_mapping(HostFlashAttention& hfa, const std::shared_ptr<ov::Model>& tile_model) {
    hfa._regular_tile_quant_index_map.clear();
    const auto& tile_inputs = tile_model->inputs();
    for (std::size_t i = 0; i < tile_inputs.size(); ++i) {
        const auto& tensor_names = tile_inputs[i].get_names();
        if (tensor_names.empty()) {
            continue;
        }
        for (uint8_t id = 0; id < static_cast<uint8_t>(HFATileQuantInputId::COUNT); ++id) {
            const auto quant_id = static_cast<HFATileQuantInputId>(id);
            if (*tensor_names.begin() == hfa_tile_quant_input_id_to_string(quant_id)) {
                hfa._regular_tile_quant_index_map[quant_id] = i;
            }
        }
    }
}

// ============================================================================
// Helper function: Build tile model output index mapping
// ============================================================================
static void build_tile_output_mapping(HostFlashAttention& hfa, const std::shared_ptr<ov::Model>& tile_model) {
    LOG_INFO("Building HFA Tile Model output index mapping...");

    // Parse tile model outputs by their tensor names
    // Expected output order: [acc, maxx, d]
    const auto& tile_outputs = tile_model->outputs();
    for (std::size_t i = 0; i < tile_outputs.size(); ++i) {
        const auto& tensor_names = tile_outputs[i].get_names();
        if (tensor_names.empty()) {
            LOG_WARN("Tile model output[" << i << "] has no tensor name");
            continue;
        }

        const std::string& name = *tensor_names.begin();

        // Map tensor name to enum ID
        if (name == "acc") {
            hfa._tile_output_index_map[HFATileOutputId::ACC] = i;
        } else if (name == "maxx") {
            hfa._tile_output_index_map[HFATileOutputId::MAXX] = i;
        } else if (name == "d") {
            hfa._tile_output_index_map[HFATileOutputId::D] = i;
        } else {
            LOG_WARN("Unknown tile model output name: " << name);
        }
    }

    // Print the tile output mapping
    LOG_DEBUG("");
    LOG_DEBUG("========== HFA Tile Model Output Mapping ==========");
    LOG_DEBUG("Total entries: " << hfa._tile_output_index_map.size());

    for (const auto& [output_id, output_idx] : hfa._tile_output_index_map) {
        LOG_DEBUG("  " << hfa_tile_output_id_to_string(output_id) << " -> output[" << output_idx << "]");
    }
    LOG_DEBUG("==================================================");
}

// ============================================================================
// Helper function: Extract sequence dimension from Concat node
// ============================================================================
static std::optional<std::size_t> extract_sequence_dim_from_concat(const std::shared_ptr<ov::Node>& concat_node,
                                                                   const std::string& tensor_name) {
    if (!concat_node) {
        LOG_WARN("Failed to extract " << tensor_name << " concat node");
        return std::nullopt;
    }

    auto concat_op = std::dynamic_pointer_cast<ov::op::v0::Concat>(concat_node);
    if (!concat_op) {
        LOG_WARN("Failed to cast " << tensor_name << "_concat to Concat op");
        return std::nullopt;
    }

    const auto& concat_out_shape = concat_op->get_output_partial_shape(0);
    return ov::util::try_normalize_axis(concat_op->get_axis(), concat_out_shape.rank(), *concat_op);
}

// ============================================================================
// Helper function: Analyze past-KV tiling
// ============================================================================
// Determines past_tile_size: the REGULAR tile's K/V chunk size, derived from the past KV
// Concat inputs (all inputs except the last, present-KV, one).
//   - No past inputs (first PREFILL chunk): unused, defaults to query_size.
//   - A single past input shorter than query_size (SWA layer with shrunk past capacity):
//     past_tile_size = its own length.
//   - Otherwise: past_tile_size = query_size. The runtime slices each past
//     input into query_size-sized tiles independently, so inputs need not share a length --
//     each just needs to be an exact multiple of query_size (guaranteed for PREFILL).
static int64_t analyze_past_tiling(const std::shared_ptr<ov::Node>& concat_node,
                                   std::size_t seq_dim,
                                   std::size_t query_size) {
    const std::size_t n_concat_inputs = concat_node->get_input_size();
    NPUW_ASSERT(n_concat_inputs >= 1 && "KV Concat must have at least the present-KV input");
    const std::size_t n_past_inputs = n_concat_inputs - 1;  // exclude present (always last)

    auto get_len = [&](std::size_t idx) -> int64_t {
        auto node = skip_convert_nodes(concat_node->get_input_node_shared_ptr(idx));
        return static_cast<int64_t>(node->get_output_partial_shape(0).to_shape()[seq_dim]);
    };

    if (n_past_inputs == 0) {
        // No past at all (e.g. first PREFILL chunk). Return value is unused; default it to
        // query_size so the (unused) regular tile model still compiles with a valid, non-zero shape.
        return static_cast<int64_t>(query_size);
    }

    const int64_t query_len = static_cast<int64_t>(query_size);
    if (n_past_inputs == 1) {
        const int64_t len = get_len(0);
        if (len < query_len) {
            return len;
        }
    }
    // Every past input must be an exact multiple of query_size -- the runtime slices each one
    // independently into query_size-sized regular tiles regardless of block boundaries.
    for (std::size_t i = 0; i < n_past_inputs; ++i) {
        NPUW_ASSERT(get_len(i) % query_len == 0 &&
                    "HFA: every past KV input's length must be a multiple of query_size (PREFILL-only)");
    }
    return query_len;
}

static std::optional<HostFlashAttention> create_host_flash_attention(const std::shared_ptr<ov::Model>& model,
                                                                     bool fused_flash_attention,
                                                                     bool enable_mask_skipping) {
    LOG_INFO("Attempting to create HostFlashAttention"
             << (fused_flash_attention ? " with fused flash attention node" : ""));
    LOG_BLOCK();

    // ========================================================================
    // Step 1: Validate SDPA pattern and extract key nodes
    // ========================================================================
    auto pattern_nodes = ov::npuw::util::find_sdpa_pattern_nodes(model);
    if (!pattern_nodes.is_valid()) {
        LOG_WARN("Failed to re-find SDPA pattern nodes");
        return std::nullopt;
    }

    auto q_input = pattern_nodes.matmul1_node->get_input_node_shared_ptr(0);
    auto k_concat = pattern_nodes.past_key_concat_node;

    // Skip Convert nodes to get to the actual Parameter/input
    q_input = skip_convert_nodes(q_input);

    if (!q_input || !k_concat) {
        LOG_WARN("Failed to extract Q input or K concat from pattern");
        return std::nullopt;
    }

    // ========================================================================
    // Step 2: Extract shape and data type information
    // ========================================================================
    auto q_shape = q_input->get_output_partial_shape(0);
    if (q_shape.is_dynamic()) {
        LOG_WARN("Dynamic shapes not yet supported for HFA");
        return std::nullopt;
    }

    auto q_shape_static = q_shape.to_shape();
    // KV cache and Q may have different element types (e.g. f16 KV vs f32 Q).
    // block_kv_dtype: skip any Convert(f16→f32) that sits between the block Parameter
    // and the Concat; the Concat output may be upcast to f32 (Gemma-4) but the block
    // manager allocates tensors at the underlying storage dtype (f16).
    // The past KV blocks are either plain tensors or int8-compressed ones whose dequantization subgraph is
    // part of this function (see match_kv_dequantization). For compressed blocks the block dtype is the
    // dtype of the quantized data, not of the dequantized values that reach the Concat.
    const auto k_layout = analyze_past_kv_layout(k_concat);
    const auto v_layout = analyze_past_kv_layout(pattern_nodes.past_value_concat_node);
    if (k_layout.quantized != v_layout.quantized ||
        (k_layout.quantized && k_layout.block_dtype != v_layout.block_dtype)) {
        LOG_WARN("HFA requires the past key and value caches to be compressed the same way");
        return std::nullopt;
    }
    const bool kv_quantized = k_layout.quantized;
    const ov::element::Type block_kv_dtype = k_layout.block_dtype;

    // present_kv_dtype: dtype of the freshly-computed present-KV tensors that the
    // upstream NPU subgraph passes at runtime (typically f32).
    // The last input of k_concat is the present key; skip any Convert to get its
    // declared parameter dtype.
    auto present_kv_node = skip_convert_nodes(k_concat->get_input_node_shared_ptr(k_concat->get_input_size() - 1));
    const ov::element::Type present_kv_dtype = present_kv_node->get_output_element_type(0);

    // dtype of the accumulation state of the tiles (acc / max / d). It follows the KV block dtype so that no
    // conversion is needed, except for int8 blocks: a state cannot be int8, it follows the present KV then.
    const ov::element::Type state_dtype = kv_quantized ? present_kv_dtype : block_kv_dtype;

    const ov::element::Type q_dtype = q_input->get_output_element_type(0);
    LOG_DEBUG("HFA dtypes: block_kv=" << block_kv_dtype << ", present_kv=" << present_kv_dtype << ", q=" << q_dtype);

    // Validate Q shape and extract query_size (seq_len dimension)
    if (q_shape_static.size() != 4) {
        LOG_WARN("Q shape must be 4D, got " << q_shape_static.size() << "D shape");
        return std::nullopt;
    }

    // query_size: original (pre-slice) query length used for tile_size/PREFILL-GENERATE/context_length
    // logic. Defaults to the actual Q shape value, but PropagateSliceUp may have sliced Q's seq_len
    // down to 1, in which case actual_query_size below no longer reflects the original chunk size.
    std::size_t actual_query_size = q_shape_static[2];  // Actual Q seq_len (may be sliced to 1)
    std::size_t query_size = ov::npuw::resolve_original_query_length(actual_query_size, pattern_nodes.matmul2_node);

    const auto flag = pattern_nodes.add_node->get_rt_info().find(NPUW_HFA_HOST_MASK_RT_KEY);
    const bool host_mask = flag != pattern_nodes.add_node->get_rt_info().end() && flag->second.as<bool>();
    int64_t host_mask_window = 0;
    if (host_mask) {
        for (const auto& node : model->get_ops()) {
            const auto window = node->get_rt_info().find(NPUW_HFA_HOST_MASK_WINDOW_RT_KEY);
            if (window != node->get_rt_info().end()) {
                const auto size = window->second.as<int64_t>();
                OPENVINO_ASSERT(size >= 0, "NPUW_ATTN_HFA_HOST_MASK: invalid F2 window");
                if (size > 0) {
                    host_mask_window = host_mask_window ? std::min(host_mask_window, size) : size;
                }
            }
        }
    }
    auto mask_param = host_mask ? find_host_mask_parameter(pattern_nodes.add_node)
                                : ov::npuw::util::find_mask_parameter(pattern_nodes.add_node);
    if (!mask_param) {
        LOG_WARN("Could not find mask parameter in model");
        return std::nullopt;
    }
    auto mask_dtype =
        host_mask ? pattern_nodes.add_node->get_input_element_type(1) : mask_param->get_output_element_type(0);
    if (host_mask) {
        const auto& rt = pattern_nodes.add_node->get_rt_info();
        const auto kind = rt.find(NPUW_SDPA_MASK_RT_KEY);
        OPENVINO_ASSERT(
            kind != rt.end() && (kind->second.as<int64_t>() < 0 ||
                                 static_cast<uint64_t>(kind->second.as<int64_t>()) >= mask_param->get_shape().back()),
            "NPUW_ATTN_HFA_HOST_MASK supports only Causal masks");
        OPENVINO_ASSERT(
            host_mask_window == 0 || static_cast<uint64_t>(host_mask_window) > mask_param->get_shape().back(),
            "NPUW_ATTN_HFA_HOST_MASK: F2 window must exceed the context");
    }

    auto output_dtype = ov::element::f16;  // Default fallback
    if (model->outputs().size() > 0) {
        output_dtype = model->output(0).get_element_type();
        LOG_DEBUG("Original SDPA output data type: " << output_dtype);
    } else {
        LOG_WARN("No outputs found in model, using default output dtype: " << output_dtype);
    }

    // ========================================================================
    // Step 3: Extract K/V sequence dimensions from Concat nodes
    // ========================================================================
    auto k_seq_dim_opt = extract_sequence_dim_from_concat(pattern_nodes.past_key_concat_node, "K");
    if (!k_seq_dim_opt) {
        return std::nullopt;
    }
    std::size_t k_seq_dim = k_seq_dim_opt.value();

    auto v_seq_dim_opt = extract_sequence_dim_from_concat(pattern_nodes.past_value_concat_node, "V");
    if (!v_seq_dim_opt) {
        return std::nullopt;
    }
    std::size_t v_seq_dim = v_seq_dim_opt.value();

    // ========================================================================
    // Step 4: Extract KV heads configuration and context size
    // ========================================================================
    size_t kv_num_heads = 0;
    size_t context_size = 0;
    if (!k_concat->get_output_partial_shape(0).is_static()) {
        return std::nullopt;
    }

    auto k_full_shape = k_concat->get_output_partial_shape(0).to_shape();
    // K shape after concat: [batch, kv_num_heads, kv_cache_size, head_dim]
    if (k_full_shape.size() != 4) {
        return std::nullopt;
    }

    kv_num_heads = k_full_shape[1];          // Extract kv_num_heads from K shape
    context_size = k_full_shape[k_seq_dim];  // Extract context size from sequence dimension

    if (kv_num_heads == 0) {
        LOG_WARN("Failed to determine KV num_heads");
        return std::nullopt;
    }

    if (context_size == 0) {
        LOG_WARN("Failed to determine context_size");
        return std::nullopt;
    }

    // past_tile_size: chunk size for REGULAR tiles. final_tile_size: K/V length processed
    // by the single FINAL tile call -- always equal to query_size (HFA only supports PREFILL,
    // where the KV cache is filled in exact past_tile_size increments, so there is never a
    // leftover KV "tail" to merge into the final tile).
    const std::size_t past_tile_size = static_cast<std::size_t>(analyze_past_tiling(k_concat, k_seq_dim, query_size));
    const std::size_t final_tile_size = query_size;

    // ========================================================================
    // Step 5: Create tile models
    // ========================================================================
    // V tensors are pre-transposed (stored as [B,H,head_dim,seq]) only when OptimizeValueTensors
    // succeeded, which is reflected by the V-concat axis being 3 instead of the default 2.
    const bool v_transposed = (v_seq_dim == 3);
    // Regular tile: state and KV-tile both use block_kv_dtype (f16).
    //   past_acc/max/d: f16   k_tile/v_tile: f16  (from KV blocks)
    // Final tile: state still uses block_kv_dtype (f16) for zero-copy with regular
    //   tile outputs; KV-tile uses present_kv_dtype (f32) matching the upstream graph.
    //   past_acc/max/d: f16   k_tile/v_tile: f32  (present-KV from upstream)
    LOG_INFO("Creating HFA tile models: past_tile_size="
             << past_tile_size << ", final_tile_size=" << final_tile_size << ", v_transposed=" << v_transposed
             << ", block_kv=" << block_kv_dtype << ", present_kv=" << present_kv_dtype << ", q=" << q_dtype);

    // Per-SDPA mask-skipping decision
    // DetectAttentionMask (run earlier on the original SDPA node) may have annotated
    // this subgraph's Add(QK, mask) node with its mask kind, carried here via
    // copy_runtime_info() during SDPA decomposition. Per NPUW_SDPA_MASK_RT_KEY's
    // encoding, the mask-skipping decision is:
    //
    //   no annotation (Unknown) : DISABLED -- unknown mask shape, skipping it could
    //                             silently change results.
    //   value <  0 (Causal)     : ENABLED unconditionally for non-final tiles (a
    //                             causal mask never excludes anything a non-final
    //                             regular tile would otherwise include).
    //   value >= 0 (SlidingWindow, value = window_size)
    //                           : ENABLED only if window_size >= context_size (then it
    //                             behaves exactly like Causal); otherwise the window
    //                             would truncate positions a regular tile must still
    //                             respect, so it stays DISABLED.
    //
    // This replaces the enable_mask_skipping flag passed in from the caller: that flag
    // is now just a master kill switch (NPUW_ATTN_HFA_MASK_SKIPPING=NO disables the
    // optimization outright, regardless of mask kind).
    bool local_enable_mask_skipping = false;
    if (enable_mask_skipping && pattern_nodes.add_node) {
        const auto& rt_info = pattern_nodes.add_node->get_rt_info();
        const auto it = rt_info.find(ov::npuw::NPUW_SDPA_MASK_RT_KEY);
        if (it != rt_info.end()) {
            const auto encoded = it->second.as<int64_t>();
            if (encoded < 0) {
                local_enable_mask_skipping = true;
                LOG_DEBUG("Per-SDPA mask annotation: Causal → mask skipping ENABLED for this ATTN subgraph");
            } else if (encoded >= static_cast<int64_t>(context_size)) {
                local_enable_mask_skipping = true;
                LOG_DEBUG("Per-SDPA mask annotation: SlidingWindow(window_size="
                          << encoded << ") covers the full context (" << context_size
                          << ") → mask skipping ENABLED for this ATTN subgraph");
            } else {
                LOG_DEBUG("Per-SDPA mask annotation: SlidingWindow(window_size="
                          << encoded << ") is narrower than the context (" << context_size
                          << ") → mask skipping DISABLED for this ATTN subgraph");
            }
        } else {
            LOG_DEBUG("No per-SDPA mask annotation (Unknown) → mask skipping DISABLED for this ATTN subgraph");
        }
    }
    // int8-compressed past KV: the regular tile gets scale (and zero-point) tiles and dequantizes in front of
    // the attention. The scale / zero-point tensors have the sequence dimension of the data, so their tiles
    // are cut at the same positions and have the length of the K/V tile (past_tile_size, which is shorter
    // than query_size for a single short past, e.g. after the SWA KV-cache shrink).
    KVDequantSpec dequant_spec;
    if (kv_quantized) {
        auto make_quantizer = [&](const PastKVLayout& layout,
                                  std::size_t seq_dim) -> std::optional<KVDequantSpec::Quantizer> {
            auto tile_shape = [&](ov::Shape shape) -> std::optional<ov::Shape> {
                if (seq_dim >= shape.size() || shape.size() != layout.data_shape.size() ||
                    shape[seq_dim] != layout.data_shape[seq_dim]) {
                    return std::nullopt;
                }
                shape[seq_dim] = past_tile_size;
                return shape;
            };
            KVDequantSpec::Quantizer quantizer;
            quantizer.scale_dtype = layout.scale_dtype;
            auto scale_shape = tile_shape(layout.scale_shape);
            if (!scale_shape) {
                return std::nullopt;
            }
            quantizer.scale_shape = *scale_shape;
            quantizer.zp_dtype = layout.zp_dtype;
            if (layout.zp_dtype) {
                auto zp_shape = tile_shape(layout.zp_shape);
                if (!zp_shape) {
                    return std::nullopt;
                }
                quantizer.zp_shape = *zp_shape;
            }
            return quantizer;
        };
        dequant_spec.key = make_quantizer(k_layout, k_seq_dim);
        dequant_spec.value = make_quantizer(v_layout, v_seq_dim);
        if (!dequant_spec.key || !dequant_spec.value) {
            LOG_WARN("HFA: scale / zero-point shapes of the compressed past KV do not match the data");
            return std::nullopt;
        }
        LOG_INFO("HFA: int8-compressed past KV, key " << (dequant_spec.key->zp_dtype ? "asymmetric" : "symmetric")
                                                      << ", value "
                                                      << (dequant_spec.value->zp_dtype ? "asymmetric" : "symmetric"));
    }

    auto tile_model = create_hfa_tile_model(q_shape_static,
                                            state_dtype,
                                            block_kv_dtype,  // kv_tile_dtype (past blocks)
                                            q_dtype,
                                            mask_dtype,
                                            past_tile_size,
                                            kv_num_heads,
                                            false,
                                            fused_flash_attention,
                                            local_enable_mask_skipping,
                                            v_transposed,
                                            ov::element::f16,
                                            dequant_spec,
                                            host_mask);
    if (!tile_model) {
        LOG_WARN("Failed to create HFA tile model");
        return std::nullopt;
    }

    std::shared_ptr<ov::Model> masked_tile_model;
    if (host_mask || (fused_flash_attention && local_enable_mask_skipping)) {
        // Same as the regular tile model, with the mask input. The dequantization inputs of an int8
        // past KV come after the mask, i.e. one index further than in the regular tile model.
        masked_tile_model = create_hfa_tile_model(q_shape_static,
                                                  state_dtype,
                                                  block_kv_dtype,
                                                  q_dtype,
                                                  mask_dtype,
                                                  past_tile_size,
                                                  kv_num_heads,
                                                  false,
                                                  fused_flash_attention,
                                                  false,
                                                  v_transposed,
                                                  ov::element::f16,
                                                  dequant_spec);
    }

    auto final_tile_model = create_hfa_tile_model(q_shape_static,
                                                  state_dtype,       // consistent with the regular tile
                                                  present_kv_dtype,  // kv_tile_dtype (present-KV, f32)
                                                  q_dtype,
                                                  mask_dtype,
                                                  final_tile_size,
                                                  kv_num_heads,
                                                  true,
                                                  fused_flash_attention,
                                                  local_enable_mask_skipping,
                                                  v_transposed,
                                                  output_dtype);
    if (!final_tile_model) {
        LOG_WARN("Failed to create HFA final tile model");
        return std::nullopt;
    }

    // ========================================================================
    // Step 6: Create HostFlashAttention structure and set configuration
    // ========================================================================
    HostFlashAttention hfa;
    hfa._tile_model = tile_model;
    hfa._masked_tile_model = masked_tile_model;
    hfa._host_mask = host_mask;
    hfa._host_mask_window = host_mask_window;
    hfa._final_tile_model = final_tile_model;
    hfa._query_size = query_size;  // Query length for PREFILL/GENERATE logic and context_length
    hfa._context_size = context_size;
    hfa._past_tile_size = static_cast<int64_t>(past_tile_size);    // Regular tile chunk size
    hfa._final_tile_size = static_cast<int64_t>(final_tile_size);  // Final tile K/V length (== query_size)
    hfa._k_seq_dim = k_seq_dim;
    hfa._v_seq_dim = v_seq_dim;

    // ========================================================================
    // Step 7: Build SDPA parameter index mapping
    // ========================================================================
    // A mix of compressed and plain past blocks would leave HFA with no past blocks at all: fall back to the
    // regular attention path instead.
    if (!build_sdpa_param_mapping(hfa, model, pattern_nodes)) {
        return std::nullopt;
    }

    // ========================================================================
    // Step 8: Build tile model parameter index mapping
    // The first 6 input indices are identical in both models regular and final
    // final_tile_model has mask_tile (index 6)
    // ========================================================================
    build_tile_param_mapping(hfa, final_tile_model);
    build_regular_tile_quant_mapping(hfa, tile_model);

    // ========================================================================
    // Step 9: Build tile model output index mapping
    // ========================================================================
    build_tile_output_mapping(hfa, tile_model);

    LOG_INFO("Successfully created HostFlashAttention with query_size="
             << query_size << ", context_size=" << context_size << ", past_tile_size=" << past_tile_size
             << ", final_tile_size=" << final_tile_size);

    return hfa;
}

std::optional<HostFlashAttention> HostFlashAttention::from(const std::shared_ptr<ov::Model>& model,
                                                           bool fused_flash_attention,
                                                           bool enable_mask_skipping) {
    const bool host_mask = has_hfa_host_mask(model);
    try {
        auto result = create_host_flash_attention(model, fused_flash_attention, enable_mask_skipping);
        OPENVINO_ASSERT(!host_mask || (result && result->_host_mask),
                        "NPUW_ATTN_HFA_HOST_MASK: HFA conversion failed; graph-mask fallback is unsafe");
        return result;
    } catch (const std::exception& error) {
        if (host_mask) {
            OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: HFA conversion failed: ", error.what());
        }
        throw;
    }
}

}  // namespace function

namespace compiled {

// Constructor implementation - extracts metadata
HostFlashAttention::HostFlashAttention(const function::HostFlashAttention& func_hfa) {
    LOG_INFO("Constructing compiled::HostFlashAttention");
    LOG_BLOCK();

    // Extract tile configuration from function HFA
    _past_tile_size = func_hfa._past_tile_size;
    _final_tile_size = func_hfa._final_tile_size;

    // Store the tile models for later compilation
    _tile_model_to_compile = func_hfa._tile_model;
    _masked_tile_model_to_compile = func_hfa._masked_tile_model;
    _host_mask = func_hfa._host_mask;
    _host_mask_kind = func_hfa._host_mask_kind;
    _host_mask_window = func_hfa._host_mask_window;
    _final_tile_model_to_compile = func_hfa._final_tile_model;

    // Copy query size, context size, and K/V sequence dimensions from function HFA
    _sdpa_attention_info._query_size = func_hfa._query_size;
    _sdpa_attention_info._context_size = func_hfa._context_size;
    _sdpa_attention_info._k_seq_dim = func_hfa._k_seq_dim;
    _sdpa_attention_info._v_seq_dim = func_hfa._v_seq_dim;

    // Pre-cache all indices from function HFA maps
    LOG_INFO("Pre-caching SDPA and tile indices...");

    // Pre-cache SDPA parameter indices (direct field access — no map lookup)
    _sdpa_attention_info._sdpa_indices.query = func_hfa._query_param_idx;

    // Copy all KV cache block indices
    _sdpa_attention_info._sdpa_indices.past_key_blocks = func_hfa._past_key_block_indices;
    _sdpa_attention_info._sdpa_indices.past_value_blocks = func_hfa._past_value_block_indices;
    _sdpa_attention_info._sdpa_indices.past_key_scale_blocks = func_hfa._past_key_scale_indices;
    _sdpa_attention_info._sdpa_indices.past_key_zp_blocks = func_hfa._past_key_zp_indices;
    _sdpa_attention_info._sdpa_indices.past_value_scale_blocks = func_hfa._past_value_scale_indices;
    _sdpa_attention_info._sdpa_indices.past_value_zp_blocks = func_hfa._past_value_zp_indices;

    _sdpa_attention_info._sdpa_indices.present_key = func_hfa._present_key_param_idx;
    _sdpa_attention_info._sdpa_indices.present_value = func_hfa._present_value_param_idx;
    _sdpa_attention_info._sdpa_indices.attention_mask = func_hfa._attention_mask_param_idx;

    // Pre-cache tile input indices
    auto get_tile_input_idx = [&](HFATileInputId input_id) -> std::size_t {
        auto it = func_hfa._tile_param_index_map.find(input_id);
        if (it == func_hfa._tile_param_index_map.end()) {
            OPENVINO_THROW("HFA: Tile input mapping not found for input ID: ", static_cast<uint8_t>(input_id));
        }
        return it->second;
    };

    auto get_tile_output_idx = [&](HFATileOutputId output_id) -> std::size_t {
        auto it = func_hfa._tile_output_index_map.find(output_id);
        if (it == func_hfa._tile_output_index_map.end()) {
            OPENVINO_THROW("HFA: Tile output mapping not found for output ID: ", static_cast<uint8_t>(output_id));
        }
        return it->second;
    };

    // Cache all tile input indices
    _sdpa_attention_info._tile_input_indices.q = get_tile_input_idx(HFATileInputId::Q);
    _sdpa_attention_info._tile_input_indices.k = get_tile_input_idx(HFATileInputId::K_TILE);
    _sdpa_attention_info._tile_input_indices.v = get_tile_input_idx(HFATileInputId::V_TILE);
    _sdpa_attention_info._tile_input_indices.mask = get_tile_input_idx(HFATileInputId::MASK_TILE);
    _sdpa_attention_info._tile_input_indices.acc = get_tile_input_idx(HFATileInputId::PAST_ACC);
    _sdpa_attention_info._tile_input_indices.max = get_tile_input_idx(HFATileInputId::PAST_MAX);
    _sdpa_attention_info._tile_input_indices.d = get_tile_input_idx(HFATileInputId::PAST_D);

    // Dequantization inputs exist only in the regular tile model of an int8-compressed KV cache
    auto get_quant_input_idx = [&](HFATileQuantInputId input_id) -> std::size_t {
        auto it = func_hfa._regular_tile_quant_index_map.find(input_id);
        return it == func_hfa._regular_tile_quant_index_map.end() ? HostFlashAttentionInfo::kNoInput : it->second;
    };
    _sdpa_attention_info._tile_input_indices.k_scale = get_quant_input_idx(HFATileQuantInputId::K_SCALE_TILE);
    _sdpa_attention_info._tile_input_indices.k_zp = get_quant_input_idx(HFATileQuantInputId::K_ZP_TILE);
    _sdpa_attention_info._tile_input_indices.v_scale = get_quant_input_idx(HFATileQuantInputId::V_SCALE_TILE);
    _sdpa_attention_info._tile_input_indices.v_zp = get_quant_input_idx(HFATileQuantInputId::V_ZP_TILE);

    // Cache all tile output indices
    _sdpa_attention_info._tile_output_indices.acc = get_tile_output_idx(HFATileOutputId::ACC);
    _sdpa_attention_info._tile_output_indices.max = get_tile_output_idx(HFATileOutputId::MAXX);
    _sdpa_attention_info._tile_output_indices.d = get_tile_output_idx(HFATileOutputId::D);

    LOG_INFO("Pre-cached SDPA indices: [query="
             << _sdpa_attention_info._sdpa_indices.query
             << ", present_key=" << _sdpa_attention_info._sdpa_indices.present_key
             << ", present_value=" << _sdpa_attention_info._sdpa_indices.present_value
             << ", attention_mask=" << _sdpa_attention_info._sdpa_indices.attention_mask << "]");
    LOG_INFO("  Past key blocks: " << _sdpa_attention_info._sdpa_indices.past_key_blocks.size());
    LOG_INFO("  Past value blocks: " << _sdpa_attention_info._sdpa_indices.past_value_blocks.size());
    LOG_INFO("Attention configuration: query_size="
             << _sdpa_attention_info._query_size << ", context_size=" << _sdpa_attention_info._context_size
             << ", k_seq_dim=" << _sdpa_attention_info._k_seq_dim << ", v_seq_dim=" << _sdpa_attention_info._v_seq_dim);
    LOG_INFO("Pre-cached tile indices: inputs[q=" << _sdpa_attention_info._tile_input_indices.q
                                                  << ", k=" << _sdpa_attention_info._tile_input_indices.k
                                                  << ", v=" << _sdpa_attention_info._tile_input_indices.v
                                                  << ", mask=" << _sdpa_attention_info._tile_input_indices.mask
                                                  << ", acc=" << _sdpa_attention_info._tile_input_indices.acc
                                                  << ", max=" << _sdpa_attention_info._tile_input_indices.max
                                                  << ", d=" << _sdpa_attention_info._tile_input_indices.d
                                                  << "], outputs[acc=" << _sdpa_attention_info._tile_output_indices.acc
                                                  << ", max=" << _sdpa_attention_info._tile_output_indices.max
                                                  << ", d=" << _sdpa_attention_info._tile_output_indices.d << "]");

    // Note: _compiled_tile_model and _compiled_final_tile_model will be set later by
    // compile_host_flash_attention_model()
}

bool HostFlashAttention::is_valid() const {
    if (_host_mask &&
        (!_compiled_masked_tile_model || _host_mask_kind != HFAHostMaskKind::Causal || _host_mask_window < 0 ||
         (_host_mask_window > 0 && static_cast<uint64_t>(_host_mask_window) <= _sdpa_attention_info._context_size))) {
        return false;
    }
    if (_compiled_tile_model == nullptr || _compiled_final_tile_model == nullptr || _past_tile_size <= 0 ||
        _final_tile_size <= 0 || _sdpa_attention_info._query_size == 0 ||
        static_cast<std::size_t>(_final_tile_size) != _sdpa_attention_info._query_size) {
        return false;
    }

    // _context_size drives the mask tile buffer allocation loop in
    // HFARuntimeContext::initialize_mask_cache (ceil(context_size / past_tile_size) iterations, one device
    // allocation each), so a corrupted blob must not be able to turn it into an unbounded loop.
    const std::size_t context_size = _sdpa_attention_info._context_size;
    const std::size_t past_tile_size = static_cast<std::size_t>(_past_tile_size);
    const std::size_t num_tiles = context_size / past_tile_size + (context_size % past_tile_size != 0);
    if (context_size == 0 || num_tiles > kMaxTiles) {
        return false;
    }

    const auto& tile_inputs = _compiled_tile_model->inputs();
    const auto& final_inputs = _compiled_final_tile_model->inputs();
    const auto& tile_outputs = _compiled_tile_model->outputs();
    const auto& final_outputs = _compiled_final_tile_model->outputs();
    const auto& tin = _sdpa_attention_info._tile_input_indices;
    const auto& tout = _sdpa_attention_info._tile_output_indices;

    // The masked tile model is the regular tile model (which has no mask input) with the mask input
    // inserted in front of the dequantization inputs of an int8 past KV, if any: the runtime feeds those
    // at their regular tile index + 1.
    if (_compiled_masked_tile_model) {
        const auto& masked_inputs = _compiled_masked_tile_model->inputs();
        const std::size_t quant_input_count = _sdpa_attention_info.quant_input_count();
        if (masked_inputs.size() != tile_inputs.size() + 1 ||
            _compiled_masked_tile_model->outputs().size() != tile_outputs.size() ||
            tile_inputs.size() < quant_input_count || tin.mask != tile_inputs.size() - quant_input_count) {
            return false;
        }
        for (std::size_t idx = tin.mask; idx < tile_inputs.size(); ++idx) {
            if (masked_inputs[idx + 1].get_element_type() != tile_inputs[idx].get_element_type() ||
                masked_inputs[idx + 1].get_partial_shape() != tile_inputs[idx].get_partial_shape()) {
                return false;
            }
        }
    }

    auto in_range = [](std::size_t idx, std::size_t size) {
        return idx < size;
    };

    auto seq_dim_in_range = [](std::size_t seq_dim, const ov::Output<const ov::Node>& port) {
        const auto rank = port.get_partial_shape().rank();
        return rank.is_static() && seq_dim < static_cast<std::size_t>(rank.get_length());
    };

    // The dequantization inputs of the regular tile model must match the compressed past blocks: a scale
    // input for every compressed cache, a zero-point input only for an asymmetric one, and one scale
    // (zero-point) block parameter per past block.
    const auto& sdpa = _sdpa_attention_info._sdpa_indices;
    constexpr auto kNoInput = HostFlashAttentionInfo::kNoInput;
    auto quant_consistent = [&](std::size_t scale_input,
                                std::size_t zp_input,
                                const std::vector<std::size_t>& blocks,
                                const std::vector<std::size_t>& scale_blocks,
                                const std::vector<std::size_t>& zp_blocks) {
        if (scale_input == kNoInput) {
            return zp_input == kNoInput && scale_blocks.empty() && zp_blocks.empty();
        }
        return scale_input < tile_inputs.size() && scale_blocks.size() == blocks.size() &&
               (zp_input == kNoInput ? zp_blocks.empty()
                                     : zp_input < tile_inputs.size() && zp_blocks.size() == blocks.size());
    };
    const bool quant_inputs_consistent = quant_consistent(tin.k_scale,
                                                          tin.k_zp,
                                                          sdpa.past_key_blocks,
                                                          sdpa.past_key_scale_blocks,
                                                          sdpa.past_key_zp_blocks) &&
                                         quant_consistent(tin.v_scale,
                                                          tin.v_zp,
                                                          sdpa.past_value_blocks,
                                                          sdpa.past_value_scale_blocks,
                                                          sdpa.past_value_zp_blocks) &&
                                         (tin.k_scale == kNoInput) == (tin.v_scale == kNoInput);

    // q/k/v/acc/max/d are always present on both the regular and the final tile model.
    // mask may legitimately be absent from the regular tile model (mask-skipping optimization);
    // the runtime detects that case by comparing tin.mask against inputs().size(), so it is only
    // required to be in range for the final tile model, which always consumes a mask.
    return in_range(tin.q, tile_inputs.size()) && in_range(tin.q, final_inputs.size()) &&
           in_range(tin.k, tile_inputs.size()) && in_range(tin.k, final_inputs.size()) &&
           in_range(tin.v, tile_inputs.size()) && in_range(tin.v, final_inputs.size()) &&
           seq_dim_in_range(_sdpa_attention_info._k_seq_dim, tile_inputs[tin.k]) &&
           seq_dim_in_range(_sdpa_attention_info._k_seq_dim, final_inputs[tin.k]) &&
           seq_dim_in_range(_sdpa_attention_info._v_seq_dim, tile_inputs[tin.v]) &&
           seq_dim_in_range(_sdpa_attention_info._v_seq_dim, final_inputs[tin.v]) &&
           in_range(tin.mask, final_inputs.size()) && in_range(tin.acc, tile_inputs.size()) &&
           in_range(tin.acc, final_inputs.size()) && in_range(tin.max, tile_inputs.size()) &&
           in_range(tin.max, final_inputs.size()) && in_range(tin.d, tile_inputs.size()) &&
           in_range(tin.d, final_inputs.size()) && in_range(tout.acc, tile_outputs.size()) &&
           in_range(tout.max, tile_outputs.size()) && in_range(tout.d, tile_outputs.size()) && !final_outputs.empty() &&
           quant_inputs_consistent;
}

}  // namespace compiled

namespace runtime {
namespace host_flash_attention {

namespace {

template <typename T>
bool host_column_visible_typed(const ov::ITensor& row, size_t column) {
    const auto value = row.data<const T>()[column];
    OPENVINO_ASSERT(value == T(0) || value == T(1),
                    "NPUW_ATTN_HFA_HOST_MASK requires a binary attention_mask row; disable the option with "
                    "NPUW_ATTN_HFA_HOST_MASK=NO");
    return value == T(1);
}

bool host_column_visible(const ov::ITensor& row, size_t column) {
    const auto dtype = row.get_element_type();
    if (dtype == ov::element::i64)
        return host_column_visible_typed<int64_t>(row, column);
    if (dtype == ov::element::i32)
        return host_column_visible_typed<int32_t>(row, column);
    if (dtype == ov::element::f16)
        return host_column_visible_typed<ov::float16>(row, column);
    if (dtype == ov::element::bf16)
        return host_column_visible_typed<ov::bfloat16>(row, column);
    if (dtype == ov::element::f32)
        return host_column_visible_typed<float>(row, column);
    if (dtype == ov::element::f64)
        return host_column_visible_typed<double>(row, column);
    OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: unsupported row dtype ",
                   dtype,
                   "; disable the option with NPUW_ATTN_HFA_HOST_MASK=NO");
}

void validate_host_row_shape(const ov::ITensor& row) {
    const auto& shape = row.get_shape();
    OPENVINO_ASSERT(row.is_continuous() && (shape.size() == 2 || shape.size() == 4) && shape.back() == row.get_size(),
                    "NPUW_ATTN_HFA_HOST_MASK requires a single contiguous attention_mask row; disable the option with "
                    "NPUW_ATTN_HFA_HOST_MASK=NO");
}

std::pair<size_t, size_t> host_visible_columns(const HostMaskTileKey& key, size_t row) {
    const auto position = key.query_size - key.rows + row;
    if (key.final && !key.past_has_visible_column && key.begin > position) {
        return {0, key.columns};
    }
    return {key.begin, key.final ? std::max(key.begin, std::min(key.end, position + 1)) : key.end};
}

constexpr float host_mask_hidden_value = -65504.0f;

template <typename T>
void fill_host_mask_tile_typed(const HostMaskTileKey& key, T* data, const HostMaskTileKey* previous) {
    for (size_t r = 0; r < key.rows; ++r) {
        const auto visible = host_visible_columns(key, r);
        auto* row = data + r * key.columns;
        if (!previous) {
            std::fill(row, row + visible.first, T(host_mask_hidden_value));
            std::fill(row + visible.first, row + visible.second, T(0));
            std::fill(row + visible.second, row + key.columns, T(host_mask_hidden_value));
            continue;
        }
        const auto old_visible = host_visible_columns(*previous, r);
        auto fill_difference = [&](const auto& range, const auto& other, T value) {
            std::fill(row + range.first, row + std::clamp(other.first, range.first, range.second), value);
            std::fill(row + std::clamp(other.second, range.first, range.second), row + range.second, value);
        };
        fill_difference(old_visible, visible, T(host_mask_hidden_value));
        fill_difference(visible, old_visible, T(0));
    }
}

void update_host_mask_tile(const HostMaskTileKey& key,
                           const ov::SoPtr<ov::ITensor>& tile,
                           const HostMaskTileKey* previous) {
    OPENVINO_ASSERT(key.rows > 0 && key.rows <= key.query_size && key.begin <= key.end && key.end <= key.columns &&
                        (!key.final || key.columns == key.query_size) && tile && tile->is_continuous() &&
                        tile->get_element_type() == key.dtype &&
                        tile->get_shape() == ov::Shape({1, 1, key.rows, key.columns}),
                    "NPUW_ATTN_HFA_HOST_MASK: invalid mask tile");
    if (key.dtype == ov::element::f16) {
        fill_host_mask_tile_typed(key, tile->data<ov::float16>(), previous);
    } else if (key.dtype == ov::element::f32) {
        fill_host_mask_tile_typed(key, tile->data<float>(), previous);
    } else if (key.dtype == ov::element::bf16) {
        fill_host_mask_tile_typed(key, tile->data<ov::bfloat16>(), previous);
    } else if (key.dtype == ov::element::f64) {
        fill_host_mask_tile_typed(key, tile->data<double>(), previous);
    } else {
        OPENVINO_THROW("NPUW_ATTN_HFA_HOST_MASK: unsupported tile dtype ", key.dtype);
    }
}

int64_t round_up_history_length(int64_t history_length, std::size_t original_query_length) {
    return ((history_length + original_query_length - 1) / original_query_length) * original_query_length;
}

}  // namespace

bool HostMaskTileKey::operator==(const HostMaskTileKey& other) const {
    return dtype == other.dtype && query_size == other.query_size && rows == other.rows && columns == other.columns &&
           final == other.final && begin == other.begin && end == other.end &&
           past_has_visible_column == other.past_has_visible_column;
}

HostMaskTileKey make_host_mask_tile_key(size_t history,
                                        size_t offset,
                                        size_t tile_length,
                                        size_t query_size,
                                        size_t rows,
                                        const ov::element::Type& dtype) {
    OPENVINO_ASSERT(tile_length > 0 && rows > 0 && rows <= query_size,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid tile coordinates");
    const size_t visible = offset < history ? std::min(tile_length, history - offset) : 0;
    return {dtype, query_size, rows, tile_length, false, 0, visible, history > 0};
}

HostMaskTileKey make_host_mask_tile_key(const ov::ITensor& row,
                                        size_t query_size,
                                        size_t rows,
                                        const ov::element::Type& dtype,
                                        bool past_has_visible_column) {
    validate_host_row_shape(row);
    OPENVINO_ASSERT(query_size <= row.get_size() && rows > 0 && rows <= query_size,
                    "NPUW_ATTN_HFA_HOST_MASK: invalid final tile coordinates; disable the option with "
                    "NPUW_ATTN_HFA_HOST_MASK=NO");
    size_t padding = 0;
    bool seen_visible = false;
    for (size_t c = row.get_size() - query_size; c < row.get_size(); ++c) {
        const bool visible = host_column_visible(row, c);
        OPENVINO_ASSERT(!seen_visible || visible,
                        "NPUW_ATTN_HFA_HOST_MASK requires left padding in the current chunk; disable the option with "
                        "NPUW_ATTN_HFA_HOST_MASK=NO");
        seen_visible |= visible;
        padding += !visible;
    }
    return {dtype, query_size, rows, query_size, true, padding, query_size, past_has_visible_column};
}

void fill_host_mask_tile(const HostMaskTileKey& key, const ov::SoPtr<ov::ITensor>& tile) {
    update_host_mask_tile(key, tile, nullptr);
}

ov::SoPtr<ov::ITensor> HFARuntimeContext::get_host_mask_tile(const HostMaskTileKey& key) {
    auto& previous = key.final ? m_final_host_mask_key : m_masked_host_mask_key;
    auto tile = key.final ? get_final_mask_tile_buffer() : get_masked_mask_tile_buffer();
    if (!previous || !(*previous == key)) {
        if (previous) {
            OPENVINO_ASSERT(previous->dtype == key.dtype && previous->query_size == key.query_size &&
                                previous->rows == key.rows && previous->columns == key.columns,
                            "NPUW_ATTN_HFA_HOST_MASK: mask buffer shape changed");
        }
        update_host_mask_tile(key, tile, previous ? &*previous : nullptr);
        previous = key;
    }
    return tile;
}

// PositionIDs constructor
PositionIDs::PositionIDs(std::size_t param_idx,
                         std::size_t original_query_length,
                         const ov::ISyncInferRequest& rq,
                         bool track_max_position)
    : _position_ids_idx(param_idx),
      _track_max_position(track_max_position),
      _original_query_length(original_query_length),
      _rq(rq) {
    // Use original_query_length to determine PREFILL vs GENERATE
    // (query_size may be 1 after PropagateSliceUp, but that doesn't mean it's GENERATE)
    _case = _original_query_length == 1 ? Case::GENERATE : Case::PREFILL;
}

Selector::Ptr PositionIDs::find(std::size_t original_query_length,
                                const ov::ISyncInferRequest& rq,
                                bool track_max_position) {
    const auto& inputs = rq.get_inputs();
    auto pos_ids_iter = std::find_if(inputs.begin(), inputs.end(), ov::npuw::util::is_supported_position_ids_input);
    if (pos_ids_iter != inputs.end()) {
        const auto param_idx = std::distance(inputs.begin(), pos_ids_iter);
        return Selector::Ptr{new PositionIDs(param_idx, original_query_length, rq, track_max_position)};
    }
    return Selector::Ptr{};
}

void PositionIDs::prepare(int64_t past_len) {
    _history_length = past_len;
    const auto& iport = _rq.get().get_compiled_model()->inputs()[_position_ids_idx];
    const auto in_tensor = _rq.get().get_tensor(iport);
    const auto in_dims = in_tensor->get_shape();

    // Same logic as regular attention PositionIDs
    auto* pos_data_ptr = in_tensor->data<int64_t>();
    if (_track_max_position) {
        _max_position = *std::max_element(pos_data_ptr, pos_data_ptr + in_tensor->get_size());
    }
    for (int64_t idx = static_cast<int64_t>(in_dims.back()) - 1; idx >= 0; idx--) {
        if (pos_data_ptr[idx] > 0) {
            // Initialize fields
            _current_length = pos_data_ptr[idx];
            return;
        }
    }
    LOG_WARN("Dynamic selector - no data found in the feature?");
    if (_case == Case::PREFILL && past_len > 0) {
        OPENVINO_THROW("HFA: position_ids have no positive value, but the history size is ",
                       past_len,
                       ". position_ids and history size contradict each other.");
    }
    _current_length = 0;
}

int64_t PositionIDs::context_length() const {
    int64_t past_length = 0;
    switch (_case) {
    case Case::GENERATE:
        // decode case, we have pos_id-1 past elements to take from kvcache
        past_length = _current_length;
        break;
    case Case::PREFILL:
        // chunked prefill case. calculate the past_length in full chunks
        // FIXME: We know too much about chunking here
        past_length = round_up_history_length(_history_length, _original_query_length);
        break;
    default:
        NPUW_ASSERT(false && "Reached the unreachable code");
    }
    // Use original_query_length for context calculation (not query_size which may be sliced to 1)
    return _original_query_length + past_length;
}

// HistorySize constructor
HistorySize::HistorySize(std::size_t original_query_length) : _original_query_length(original_query_length) {
    _case = _original_query_length == 1 ? Case::GENERATE : Case::PREFILL;
}

void HistorySize::prepare(int64_t past_len) {
    _history_length = past_len;
}

int64_t HistorySize::context_length() const {
    // _history_length is the request's history_size(): what the host last set through npuw_history_size,
    // or 0 if it is unset. Same chunk rounding as PositionIDs, which takes its prefill past from
    // the history length too. HFA is prefill-only; for a query length of 1 (GENERATE, rejected by the HFA
    // runtime) the rounding is the identity.
    return _original_query_length + round_up_history_length(_history_length, _original_query_length);
}

Selector::Ptr HistorySize::find(std::size_t original_query_length, const ov::ISyncInferRequest& rq) {
    for (const auto& state : rq.query_state()) {
        if (state->get_name() != ov::npuw::HistorySizeState::name) {
            continue;
        }
        // Still unset at the first infer(): the host never reports the history, and every chunk
        // would silently run without its past. A later reset() (a new conversation) is fine and
        // reads as an empty history.
        if (state->get_state()->data<int64_t>()[0] == ov::npuw::HistorySizeState::kUnset) {
            return Selector::Ptr{};
        }
        return std::make_shared<HistorySize>(original_query_length);
    }
    return Selector::Ptr{};
}

// ============================================================================
// HFARuntimeContext Implementation
// ============================================================================

void HFARuntimeContext::reset() {
    m_final_host_mask_key.reset();
    m_masked_host_mask_key.reset();
    m_mask_tile_cache.clear();
    m_mask_tile_buffers.clear();
    m_final_mask_tile_buffer = {};
    m_masked_mask_tile_buffer = {};
    m_state_buffers.reset();
    m_current_buffer_idx = 0;
}

ov::SoPtr<ov::ITensor> HFARuntimeContext::find_cached_mask_tile(const ov::SoPtr<ov::ITensor>& mask_tensor,
                                                                int64_t mask_offset,
                                                                int64_t tile_length) const {
    HFATileMaskKey cache_key{mask_tensor, mask_offset, tile_length};
    auto it = m_mask_tile_cache.find(cache_key);
    if (it != m_mask_tile_cache.end()) {
        return it->second;
    }
    return {};
}

ov::SoPtr<ov::ITensor> HFARuntimeContext::get_mask_tile_buffer(size_t index) const {
    if (index >= m_mask_tile_buffers.size()) {
        throw std::out_of_range("HFA: mask tile buffer index " + std::to_string(index) + " out of range [0, " +
                                std::to_string(m_mask_tile_buffers.size()) + ")");
    }
    return m_mask_tile_buffers[index];
}

void HFARuntimeContext::cache_mask_tile(const ov::SoPtr<ov::ITensor>& mask_tensor,
                                        int64_t mask_offset,
                                        int64_t tile_length,
                                        const ov::SoPtr<ov::ITensor>& cached_tile) {
    HFATileMaskKey cache_key{mask_tensor, mask_offset, tile_length};
    m_mask_tile_cache[cache_key] = cached_tile;
}

void HFARuntimeContext::clear_mask_cache() {
    m_mask_tile_cache.clear();
}

void HFARuntimeContext::initialize_state_tensors(ov::SoPtr<ov::ITensor>& acc,
                                                 ov::SoPtr<ov::ITensor>& max,
                                                 ov::SoPtr<ov::ITensor>& sum) {
    const auto type = acc->get_element_type();
    if (type == ov::element::f16) {
        std::memset(acc->data<ov::float16>(), 0, acc->get_byte_size());
        std::fill_n(max->data<ov::float16>(), max->get_size(), std::numeric_limits<ov::float16>::lowest());
        std::memset(sum->data<ov::float16>(), 0, sum->get_byte_size());
    } else if (type == ov::element::f32) {
        std::memset(acc->data<float>(), 0, acc->get_byte_size());
        std::fill_n(max->data<float>(), max->get_size(), std::numeric_limits<float>::lowest());
        std::memset(sum->data<float>(), 0, sum->get_byte_size());
    } else {
        throw std::runtime_error("HFA: Unsupported state tensor type");
    }
}

void HFARuntimeContext::prepare_next_state_buffers() {
    if (!m_state_buffers.has_value()) {
        return;
    }
    size_t next_idx = 1 - m_current_buffer_idx;
    auto& next_buffer = (*m_state_buffers)[next_idx];
    initialize_state_tensors(next_buffer.acc, next_buffer.max, next_buffer.sum);
}

void HFARuntimeContext::switch_buffers() {
    if (m_state_buffers.has_value()) {
        m_current_buffer_idx = 1 - m_current_buffer_idx;
    }
}

}  // namespace host_flash_attention
}  // namespace runtime

}  // namespace npuw
}  // namespace ov

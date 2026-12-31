// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "node_context.hpp"

namespace ov::frontend::gguf {

namespace op {

#define GGUF_OP_CONVERTER(op) OutputVector op(const NodeContext& context)

GGUF_OP_CONVERTER(translate_add);

// Structural / memory ops.
GGUF_OP_CONVERTER(translate_concat);
GGUF_OP_CONVERTER(translate_cont);
GGUF_OP_CONVERTER(translate_dup);
GGUF_OP_CONVERTER(translate_cpy);
GGUF_OP_CONVERTER(translate_get_rows);
GGUF_OP_CONVERTER(translate_get_rel_pos);
GGUF_OP_CONVERTER(translate_win_part);
GGUF_OP_CONVERTER(translate_win_unpart);
GGUF_OP_CONVERTER(translate_permute);
GGUF_OP_CONVERTER(translate_repeat);
GGUF_OP_CONVERTER(translate_reshape);
GGUF_OP_CONVERTER(translate_set);
GGUF_OP_CONVERTER(translate_set_rows);
GGUF_OP_CONVERTER(translate_transpose);
GGUF_OP_CONVERTER(translate_view);

// Normalization.
GGUF_OP_CONVERTER(translate_norm);
GGUF_OP_CONVERTER(translate_rms_norm);
GGUF_OP_CONVERTER(translate_l2_norm);

// Matmul / attention.
GGUF_OP_CONVERTER(translate_mulmat);
GGUF_OP_CONVERTER(translate_flash_attn_ext);
GGUF_OP_CONVERTER(translate_rope_cache);
GGUF_OP_CONVERTER(translate_attention_key_length);
GGUF_OP_CONVERTER(translate_qsa_indexer);
GGUF_OP_CONVERTER(translate_sparse_attention);
GGUF_OP_CONVERTER(translate_ngram_hash);
GGUF_OP_CONVERTER(translate_lightning_indexer);
GGUF_OP_CONVERTER(translate_top_k_mask);
GGUF_OP_CONVERTER(translate_dsv4_hc_pre);
GGUF_OP_CONVERTER(translate_dsv4_hc_post);
GGUF_OP_CONVERTER(translate_soft_max);
GGUF_OP_CONVERTER(translate_rope);
GGUF_OP_CONVERTER(translate_scale);

// Gated linear units.
GGUF_OP_CONVERTER(translate_glu_geglu);
GGUF_OP_CONVERTER(translate_glu_geglu_quick);
GGUF_OP_CONVERTER(translate_glu_swiglu);
GGUF_OP_CONVERTER(translate_glu_swiglu_clamp);
GGUF_OP_CONVERTER(translate_glu_swiglu_oai);

// MoE (mixture-of-experts) routing ops.
GGUF_OP_CONVERTER(translate_mul_mat_id);
GGUF_OP_CONVERTER(translate_add_id);
GGUF_OP_CONVERTER(translate_argsort);
GGUF_OP_CONVERTER(translate_top_k);
GGUF_OP_CONVERTER(translate_mean);
GGUF_OP_CONVERTER(translate_sum_rows);
GGUF_OP_CONVERTER(translate_sum);
GGUF_OP_CONVERTER(translate_argmax);
GGUF_OP_CONVERTER(translate_arange);
GGUF_OP_CONVERTER(translate_conv_transpose_1d);
GGUF_OP_CONVERTER(translate_unary_step);

// Elementwise clamp and division.
GGUF_OP_CONVERTER(translate_clamp);
GGUF_OP_CONVERTER(translate_div);

// Unary activations.
GGUF_OP_CONVERTER(translate_unary_silu);
GGUF_OP_CONVERTER(translate_unary_gelu);
GGUF_OP_CONVERTER(translate_unary_gelu_quick);
GGUF_OP_CONVERTER(translate_unary_relu);
GGUF_OP_CONVERTER(translate_unary_tanh);
GGUF_OP_CONVERTER(translate_unary_sigmoid);
GGUF_OP_CONVERTER(translate_unary_elu);
GGUF_OP_CONVERTER(translate_unary_expm1);
GGUF_OP_CONVERTER(translate_unary_hardsigmoid);
GGUF_OP_CONVERTER(translate_unary_round);
GGUF_OP_CONVERTER(translate_unary_softplus);

// Unary element-wise math.
GGUF_OP_CONVERTER(translate_sqr);
GGUF_OP_CONVERTER(translate_sqrt);
GGUF_OP_CONVERTER(translate_log);
GGUF_OP_CONVERTER(translate_sin);
GGUF_OP_CONVERTER(translate_cos);
GGUF_OP_CONVERTER(translate_cumsum);

// Matrix-shaped helpers.
GGUF_OP_CONVERTER(translate_diag);
GGUF_OP_CONVERTER(translate_tri);
GGUF_OP_CONVERTER(translate_fill);

// Convolution-family / sequence ops.
GGUF_OP_CONVERTER(translate_im2col);
GGUF_OP_CONVERTER(translate_pool_1d);
GGUF_OP_CONVERTER(translate_pool_2d);
GGUF_OP_CONVERTER(translate_conv_2d);
GGUF_OP_CONVERTER(translate_conv_2d_dw);
GGUF_OP_CONVERTER(translate_conv_3d);
GGUF_OP_CONVERTER(translate_conv_transpose_2d);
GGUF_OP_CONVERTER(translate_im2col_3d);
GGUF_OP_CONVERTER(translate_upscale);
GGUF_OP_CONVERTER(translate_pad);
GGUF_OP_CONVERTER(translate_roll);
GGUF_OP_CONVERTER(translate_solve_tri);
GGUF_OP_CONVERTER(translate_ssm_conv);
GGUF_OP_CONVERTER(translate_ssm_scan);
GGUF_OP_CONVERTER(translate_gated_delta_net);
GGUF_OP_CONVERTER(translate_gated_delta_net_loop);

GGUF_OP_CONVERTER(translate_weight);

}  // namespace op

std::unordered_map<std::string, CreatorFunction> get_supported_ops();

}  // namespace ov::frontend::gguf

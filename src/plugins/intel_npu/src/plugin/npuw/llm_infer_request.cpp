// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_infer_request.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <regex>

#include "infer_request_utils.hpp"
#include "just_sync_infer_request.hpp"
#include "kv_cache_sliding_window_manager.hpp"
#include "llm_block_kvcache_strategy.hpp"
#include "llm_compiled_model.hpp"
#include "llm_continuous_kvcache_strategy.hpp"
#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "util.hpp"

namespace {
using ov::npuw::LLMInferRequest;

int64_t get_max_position_id(const ov::SoPtr<ov::ITensor>& position_ids) {
    OPENVINO_ASSERT(position_ids->get_size() > 0, "position_ids tensor must not be empty");
    auto* pos_ids_data = position_ids->data<int64_t>();
    return *std::max_element(pos_ids_data, pos_ids_data + position_ids->get_size());
}

std::optional<std::string> resolve_kv_input_name(
    const std::string& output_name,
    const std::unordered_map<std::string, ov::Output<const ov::Node>>& in_ports) {
    return ov::npuw::util::resolveKVInputName(output_name, [&in_ports](const std::string& name) {
        return in_ports.find(name) != in_ports.end();
    });
}

void copy_columns_by_row_chunks_2d(ov::SoPtr<ov::ITensor> src, ov::SoPtr<ov::ITensor>& dst) {
    const auto& src_shape = src->get_shape();

    OPENVINO_ASSERT(src_shape.size() == 2u);
    OPENVINO_ASSERT(src_shape == dst->get_shape());
    OPENVINO_ASSERT(src->get_byte_size() == dst->get_byte_size());

    const auto& src_strides = src->get_strides();
    const auto& dst_strides = dst->get_strides();

    const auto H = src_shape[0];
    const auto W = src_shape[1];

    const auto IS_H = src_strides[0];
    const auto OS_H = dst_strides[0];

    const size_t chunk_byte_size = ov::util::get_memory_size(src->get_element_type(), W);

    const auto* src_p = static_cast<uint8_t*>(src->data());
    auto* dst_p = static_cast<uint8_t*>(dst->data());

    for (size_t i = 0; i < H; ++i) {
        const size_t src_offset = i * IS_H;
        const size_t dst_offset = i * OS_H;
        std::copy_n(src_p + src_offset, chunk_byte_size, dst_p + dst_offset);
    }
}

template <typename T>
void fill_fully_masked(const ov::SoPtr<ov::ITensor>& tensor) {
    // The lowest finite f16 value, to mitigate risk of having -inf for f16 and bf16 CPU sub-models,
    // and then a fully masked padding row of -inf giving NaN in Softmax.
    // Still masks fully for f32.
    const auto value = static_cast<T>(std::numeric_limits<ov::float16>::lowest());
    std::fill_n(tensor->data<T>(), tensor->get_size(), value);
}

void fill_additive_attention_mask(const ov::SoPtr<ov::ITensor>& tensor) {
    switch (tensor->get_element_type()) {
    case ov::element::f32:
        fill_fully_masked<float>(tensor);
        break;
    case ov::element::f16:
        fill_fully_masked<ov::float16>(tensor);
        break;
    case ov::element::bf16:
        fill_fully_masked<ov::bfloat16>(tensor);
        break;
    default:
        OPENVINO_THROW("Unsupported additive attention_mask element type: ", tensor->get_element_type());
    }
}

void copy_additive_attention_block(const ov::SoPtr<ov::ITensor>& src,
                                   const ov::SoPtr<ov::ITensor>& dst,
                                   size_t src_q_offset,
                                   size_t src_k_offset,
                                   size_t dst_q_offset,
                                   size_t dst_k_offset,
                                   size_t rows,
                                   size_t cols) {
    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    OPENVINO_ASSERT(src_shape.size() == 4u && dst_shape.size() == 4u,
                    "Additive attention_mask tensors must be rank 4.");
    OPENVINO_ASSERT(src_shape[0] == dst_shape[0],
                    "Additive attention_mask batch dimension must match the destination: got ",
                    src_shape[0],
                    ", expected ",
                    dst_shape[0],
                    ".");
    OPENVINO_ASSERT(src_shape[1] == dst_shape[1],
                    "Additive attention_mask head dimension must match the destination: got ",
                    src_shape[1],
                    ", expected ",
                    dst_shape[1],
                    ".");

    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type(),
                    "Additive attention_mask element types must match the destination: got ",
                    src->get_element_type(),
                    ", expected ",
                    dst->get_element_type(),
                    ".");
    OPENVINO_ASSERT(src_q_offset + rows <= src_shape[2] && src_k_offset + cols <= src_shape[3],
                    "Additive attention_mask block of ",
                    rows,
                    " rows and ",
                    cols,
                    " columns at offset [",
                    src_q_offset,
                    ", ",
                    src_k_offset,
                    "] does not fit the source shape ",
                    src_shape,
                    ".");
    OPENVINO_ASSERT(dst_q_offset + rows <= dst_shape[2] && dst_k_offset + cols <= dst_shape[3],
                    "Additive attention_mask block of ",
                    rows,
                    " rows and ",
                    cols,
                    " columns at offset [",
                    dst_q_offset,
                    ", ",
                    dst_k_offset,
                    "] does not fit the destination shape ",
                    dst_shape,
                    ".");

    const size_t elem_size = src->get_element_type().size();
    const auto& src_strides = src->get_strides();
    const auto& dst_strides = dst->get_strides();
    // Ensure a block row is one contiguous run, so each row is a single memcpy
    OPENVINO_ASSERT(src_strides[3] == elem_size && dst_strides[3] == elem_size,
                    "Additive attention_mask rows must be contiguous.");

    const size_t src_offset = src_q_offset * src_strides[2] + src_k_offset * elem_size;
    const size_t dst_offset = dst_q_offset * dst_strides[2] + dst_k_offset * elem_size;
    const auto* src_data = static_cast<const uint8_t*>(src->data()) + src_offset;
    auto* dst_data = static_cast<uint8_t*>(dst->data()) + dst_offset;
    for (size_t b = 0; b < src_shape[0]; ++b) {
        for (size_t h = 0; h < src_shape[1]; ++h) {
            const auto* src_block = src_data + b * src_strides[0] + h * src_strides[1];
            auto* dst_block = dst_data + b * dst_strides[0] + h * dst_strides[1];
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(dst_block + r * dst_strides[2], src_block + r * src_strides[2], cols * elem_size);
            }
        }
    }
}

void stage_additive_attention_mask_for_prefill(const ov::SoPtr<ov::ITensor>& src,
                                               const ov::SoPtr<ov::ITensor>& dst,
                                               size_t prompt_len) {
    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    OPENVINO_ASSERT(src_shape.size() == 4u && dst_shape.size() == 4u,
                    "Additive attention_mask tensors must be rank 4.");
    const size_t query_len = src_shape[2];
    const size_t key_len = src_shape[3];
    // Only a full [prompt, prompt] mask is staged. A broadcast or shifted mask would leave some of the
    // prompt query rows fully masked.
    OPENVINO_ASSERT(query_len == prompt_len && key_len == prompt_len,
                    "Additive prefill attention_mask must cover exactly the prompt: expected Q=K=",
                    prompt_len,
                    ", got Q=",
                    query_len,
                    ", K=",
                    key_len,
                    ".");
    OPENVINO_ASSERT(query_len <= dst_shape[2] && key_len <= dst_shape[3],
                    "Additive prefill attention_mask shape ",
                    src_shape,
                    " does not fit static destination shape ",
                    dst_shape,
                    ".");

    fill_additive_attention_mask(dst);
    copy_additive_attention_block(src, dst, 0, 0, dst_shape[2] - query_len, dst_shape[3] - key_len, query_len, key_len);
}

// Stages the additive attention mask of shape [1, 1, current, past + current] into the generate request.
void stage_additive_attention_mask_for_generate(const ov::SoPtr<ov::ITensor>& attention_mask,
                                                const ov::SoPtr<ov::ITensor>& kv_attn_mask,
                                                size_t past_len,
                                                size_t input_tokens_len,
                                                size_t max_generation_token_len) {
    const auto& attention_mask_shape = attention_mask->get_shape();
    const auto& kv_attn_mask_shape = kv_attn_mask->get_shape();
    OPENVINO_ASSERT(attention_mask_shape.size() == 4u && kv_attn_mask_shape.size() == 4u,
                    "Additive attention_mask tensors must be rank 4.");
    OPENVINO_ASSERT(attention_mask_shape[2] == input_tokens_len,
                    "Additive generate attention_mask query dimension must match input length. Got Q=",
                    attention_mask_shape[2],
                    ", input length=",
                    input_tokens_len,
                    ".");
    // Past length comes from the tracked KV-cache; the caller mask has to be consistent with it.
    OPENVINO_ASSERT(attention_mask_shape[3] == past_len + input_tokens_len,
                    "Additive generate attention_mask key dimension must be the stored past plus the current "
                    "tokens: expected ",
                    past_len + input_tokens_len,
                    ", got ",
                    attention_mask_shape[3],
                    ".");
    OPENVINO_ASSERT(kv_attn_mask_shape[3] >= max_generation_token_len,
                    "Generate attention mask is smaller than the configured generation window.");
    const size_t dest_past_capacity = kv_attn_mask_shape[3] - max_generation_token_len;
    OPENVINO_ASSERT(past_len <= dest_past_capacity,
                    "Selected generate variant cannot hold the stored attention context: ",
                    past_len,
                    " past tokens exceed capacity ",
                    dest_past_capacity,
                    ".");

    const size_t query_len = attention_mask_shape[2];
    OPENVINO_ASSERT(query_len <= kv_attn_mask_shape[2] && past_len + query_len <= kv_attn_mask_shape[3],
                    "Additive generate attention_mask shape ",
                    attention_mask_shape,
                    " does not fit static destination shape ",
                    kv_attn_mask_shape,
                    ".");

    fill_additive_attention_mask(kv_attn_mask);
    const size_t dest_query_offset = kv_attn_mask_shape[2] - query_len;
    if (past_len > 0) {
        copy_additive_attention_block(attention_mask, kv_attn_mask, 0, 0, dest_query_offset, 0, query_len, past_len);
    }
    copy_additive_attention_block(attention_mask,
                                  kv_attn_mask,
                                  0,
                                  past_len,
                                  dest_query_offset,
                                  kv_attn_mask_shape[3] - query_len,
                                  query_len,
                                  query_len);
}

// Stages the binary (0/1, int64) attention mask of shape [1, >= past + current] into the generate request.
// NB: Past length comes from the tracked KV-cache, not the caller mask size: the caller mask
//     may be a static max-length buffer (e.g. WebNN) rather than past_len + input_tokens_len.
void stage_binary_attention_mask_for_generate(const ov::SoPtr<ov::ITensor>& attention_mask,
                                              const ov::SoPtr<ov::ITensor>& kv_attn_mask,
                                              size_t past_len,
                                              size_t input_tokens_len,
                                              size_t max_generation_token_len) {
    OPENVINO_ASSERT(kv_attn_mask->get_size() >= max_generation_token_len,
                    "Generate attention mask is smaller than the configured generation window.");
    const size_t dest_past_capacity = kv_attn_mask->get_size() - max_generation_token_len;
    OPENVINO_ASSERT(past_len <= dest_past_capacity,
                    "Selected generate variant cannot hold the stored attention context: ",
                    past_len,
                    " past tokens exceed capacity ",
                    dest_past_capacity,
                    ".");
    OPENVINO_ASSERT(attention_mask->get_size() >= past_len,
                    "Attention mask does not cover the stored past: expected at least ",
                    past_len,
                    " entries, got ",
                    attention_mask->get_size(),
                    ".");
    const size_t used_mask_len = past_len + input_tokens_len;
    if (attention_mask->get_size() > used_mask_len) {
        // Static max-length caller mask (e.g. WebNN): layout is [past][current][padding],
        // so the ignored tail must not carry any valid context.
        const auto* mask_data = attention_mask->data<int64_t>();
        const auto tail_begin = mask_data + used_mask_len;
        const auto tail_end = mask_data + attention_mask->get_size();
        const auto valid_it = std::find_if(tail_begin, tail_end, [](int64_t v) {
            return v != 0;
        });
        OPENVINO_ASSERT(valid_it == tail_end,
                        "Static attention mask has a valid entry at position ",
                        static_cast<size_t>(valid_it - mask_data),
                        " beyond the tracked context of ",
                        used_mask_len,
                        " tokens (",
                        past_len,
                        " past + ",
                        input_tokens_len,
                        " current); truncating it would drop context.");
    }
    std::copy_n(attention_mask->data<int64_t>(), past_len, kv_attn_mask->data<int64_t>());
    // Clear stale entries left by a larger past (e.g. after speculative-decoding trim).
    if (past_len < dest_past_capacity) {
        std::fill_n(kv_attn_mask->data<int64_t>() + past_len, dest_past_capacity - past_len, 0);
    }
    if (input_tokens_len < max_generation_token_len) {
        std::fill_n(kv_attn_mask->data<int64_t>() + kv_attn_mask->get_size() - max_generation_token_len,
                    max_generation_token_len - input_tokens_len,
                    0);
    }
    std::fill_n(kv_attn_mask->data<int64_t>() + kv_attn_mask->get_size() - input_tokens_len, input_tokens_len, 1);
}

void check_tensor_shape_compatibility(const ov::Shape& state_tensor_shape,
                                      const ov::Shape& infer_tensor_shape,
                                      size_t full_rank_dim,
                                      size_t low_rank_dim,
                                      uint32_t max_low_rank_dim_size) {
    if (state_tensor_shape[full_rank_dim] != infer_tensor_shape[full_rank_dim]) {
        OPENVINO_THROW("LoRA adapter tensor shape: ",
                       state_tensor_shape,
                       " is not compatible with inference tensor shape: ",
                       infer_tensor_shape,
                       ". Please check if adapter is compatible with the base model.");
    }

    uint32_t state_tensor_low_rank_size = static_cast<uint32_t>(state_tensor_shape[low_rank_dim]);
    if (state_tensor_low_rank_size > max_low_rank_dim_size) {
        OPENVINO_THROW("LoRA tensor low-rank size: ",
                       state_tensor_low_rank_size,
                       " is larger than the maximum LoRA low-rank size ",
                       max_low_rank_dim_size,
                       ". Please adjust NPUW_LLM_MAX_LORA_RANK configuration.");
    }
}

std::pair<uint32_t, uint32_t> get_lora_dims_by_name(const std::string& state_name) {
    uint32_t low_rank_dim, full_rank_dim;
    if (ov::npuw::util::matchLoRAMatMulAString(state_name)) {
        // Shape of A is [r, d]
        low_rank_dim = 0;
        full_rank_dim = 1;
    } else if (ov::npuw::util::matchLoRAMatMulBString(state_name)) {
        // Shape of B is [d, r]
        low_rank_dim = 1;
        full_rank_dim = 0;
    } else if (ov::npuw::util::matchLoRAMatMulAlphaString(state_name)) {
        // Shape of alpha is [1, r]
        low_rank_dim = 1;
        full_rank_dim = 0;
    } else {
        OPENVINO_THROW("Unknown LoRA state name: " + state_name);
    }

    return std::make_pair(low_rank_dim, full_rank_dim);
}

bool is_nonzero_value(const ov::SoPtr<ov::ITensor>& tensor, size_t idx) {
    switch (tensor->get_element_type()) {
    case ov::element::i64:
        return tensor->data<int64_t>()[idx] != 0;
    case ov::element::i32:
        return tensor->data<int32_t>()[idx] != 0;
    case ov::element::u8:
        return tensor->data<uint8_t>()[idx] != 0;
    case ov::element::boolean:
        return tensor->data<bool>()[idx];
    case ov::element::f32:
        return std::fabs(tensor->data<float>()[idx]) > 0.f;
    case ov::element::f16:
        return tensor->data<ov::float16>()[idx] != ov::float16(0.f);
    default:
        OPENVINO_THROW("Unsupported visual_pos_masks source type: ", tensor->get_element_type());
    }
}

// Counts visual tokens (non-zero mask entries) located strictly before sequence position
// `seq_limit`. Used by chunked prefill to compute the deepstack row offset of a chunk: the
// deepstack rows of a chunk follow those of all earlier chunks (visual-token order).
size_t count_visual_tokens_before(const ov::SoPtr<ov::ITensor>& mask, size_t seq_limit) {
    if (!mask || seq_limit == 0) {
        return 0;
    }
    const size_t seq_len = mask->get_shape().back();
    size_t count = 0;
    for (size_t i = 0; i < mask->get_size(); ++i) {
        if ((i % seq_len) < seq_limit && is_nonzero_value(mask, i)) {
            ++count;
        }
    }
    return count;
}

// Scatters the compact deepstack_visual_embeds tensor (one row per visual token, in
// visual-token order) into the right-aligned static destination at the actual
// visual-token sequence positions described by visual_pos_masks.
//
// After the DeepStack gather/scatter cluster is replaced in the graph by a plain
// dense residual add (see ov::npuw::ReplaceDeepstackScatterWithAdd in
// npuw_transformations/replace_deepstack_scatter_with_add.cpp), the destination tensor
// must hold deepstack values at the visual positions and zeros
// everywhere else, so that "hidden + deepstack" reproduces the original per-position
// injection.
//
//   src  : [num_layers, N, emb]   (N visual tokens, k-th row = k-th visual token)
//   mask : [batch, real_len]      (non-zero at visual-token positions, ascending)
//   dst  : [num_layers, seq, emb] (right-aligned static window)
//
// `src_row_offset` skips the first deepstack rows (visual tokens already handled by earlier
// chunks in chunked prefill); it is 0 for whole prefill. Returns the number of visual tokens
// (deepstack rows) actually scattered, so the caller can advance `src_row_offset` for the next
// chunk.
//
// Real tokens are right-aligned, so a visual token at real-sequence coordinate `c`
// lands at static position `c + (seq - real_len)`.
size_t scatter_deepstack_visual_embeds(const ov::SoPtr<ov::ITensor>& src,
                                       const ov::SoPtr<ov::ITensor>& mask,
                                       const ov::SoPtr<ov::ITensor>& dst,
                                       size_t src_row_offset = 0) {
    OPENVINO_ASSERT(dst);
    std::fill_n(reinterpret_cast<uint8_t*>(dst->data()), dst->get_byte_size(), 0);

    if (!src || !mask) {
        return 0;
    }
    if (src->get_element_type() != dst->get_element_type()) {
        return 0;
    }

    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    if (src_shape.size() != 3u || dst_shape.size() != 3u) {
        return 0;
    }

    const size_t num_layers = src_shape[0];
    const size_t src_seq = src_shape[1];
    const size_t emb = src_shape[2];
    const size_t dst_seq = dst_shape[1];
    if (dst_shape[0] != num_layers || dst_shape[2] != emb) {
        return 0;
    }

    const size_t mask_total = mask->get_size();
    OPENVINO_ASSERT(mask_total <= dst_seq);
    // Real tokens are right-aligned in the static window, i.e. left-padded, so this is the
    // amount of left padding (offset of the first real/masked position in dst).
    const size_t seq_left_pad = dst_seq - mask_total;

    const size_t elem_size = src->get_element_type().size();
    const size_t row_bytes = emb * elem_size;
    const auto* src_ptr = static_cast<const uint8_t*>(src->data());
    auto* dst_ptr = static_cast<uint8_t*>(dst->data());

    // Iterate visual-token positions in ascending order; the k-th non-zero mask entry
    // corresponds to deepstack row (src_row_offset + k).
    size_t k = 0;
    for (size_t linear_idx = 0; linear_idx < mask_total; ++linear_idx) {
        if (!is_nonzero_value(mask, linear_idx)) {
            continue;
        }
        OPENVINO_ASSERT(src_row_offset + k < src_seq, "More visual tokens in mask than rows in deepstack source");
        const size_t dst_pos = linear_idx + seq_left_pad;
        for (size_t l = 0; l < num_layers; ++l) {
            const auto* src_row = src_ptr + (l * src_seq + src_row_offset + k) * row_bytes;
            auto* dst_row = dst_ptr + (l * dst_seq + dst_pos) * row_bytes;
            std::copy_n(src_row, row_bytes, dst_row);
        }
        ++k;
    }
    return k;
}

// Points the npuw_lr_cos/npuw_lr_sin model inputs the LongRoPE RoPE-cache rewrite
// created (see RopeCacheMatcher, pre_compute.cpp) at the precomputed coefficient rows
// of the applicable mode. Those inputs are the model's only source of RoPE
// coefficients, so the short/long-factor choice the graph used to make with an in-graph
// Select is made here instead - by the same criterion:
// max(position_ids) + 1 > original_max_position_embeddings.
//
// Binding is by pointer into the compiled model's own tables, which outlive this
// request - no coefficients are copied per inference.
//
// Returns the mode picked for this call, so the caller can notice a flip against the
// one the cached keys were rotated with. A no-op returning false for models without
// those inputs (not a LongRoPE model, or the RoPE cache pass didn't run).
bool process_longrope_tables(const std::shared_ptr<ov::IAsyncInferRequest>& infer_req,
                             const LLMInferRequest::PortsMap& ports,
                             ov::npuw::patterns::pre_compute::LongRopeCosSin& tables,
                             const ov::SoPtr<ov::ITensor>& position_ids,
                             uint64_t context_limit) {
    namespace pc = ov::npuw::patterns::pre_compute;

    const auto cos_port_it = ports.find(pc::longrope_cos_input);
    const auto sin_port_it = ports.find(pc::longrope_sin_input);
    if (cos_port_it == ports.end() || sin_port_it == ports.end()) {
        return false;
    }
    // The graph has no other cos/sin source, so missing tables would silently produce
    // garbage instead of failing. This guards an imported blob whose LongRoPE metadata
    // failed to come back.
    OPENVINO_ASSERT(tables.is_valid(),
                    "NPUW: the compiled model has npuw_lr_cos/npuw_lr_sin inputs but no precomputed LongRoPE "
                    "cos/sin table to bind them to.");

    const auto max_position_id = get_max_position_id(position_ids);
    const bool is_long = max_position_id >= 0 && static_cast<uint64_t>(max_position_id) >= context_limit;

    const auto& lut_shape = cos_port_it->second.get_shape();
    OPENVINO_ASSERT(lut_shape.size() == 3 && lut_shape.back() == tables.rotary_ndims,
                    "NPUW: unexpected npuw_lr_cos/npuw_lr_sin shape, expected [1, lut_len, rotary_ndims]");
    const auto lut_len = lut_shape[1];

    infer_req->set_tensor(cos_port_it->second, ov::get_tensor_impl(tables.cos_rows(lut_len, is_long)));
    infer_req->set_tensor(sin_port_it->second, ov::get_tensor_impl(tables.sin_rows(lut_len, is_long)));
    return is_long;
}

}  // anonymous namespace

void ov::npuw::LLMInferRequest::init_lora_states() {
    for (const auto& input_port : m_prefill_request->get_compiled_model()->inputs()) {
        // A port may expose several tensor names; pick the one that matches a LoRA pattern
        // instead of relying on get_any_name(), which returns an arbitrary name and could
        // otherwise miss the port or register a non-matching state name.
        for (const auto& input_name : input_port.get_names()) {
            if (ov::npuw::util::matchLoRAMatMulAString(input_name) ||
                ov::npuw::util::matchLoRAMatMulBString(input_name) ||
                ov::npuw::util::matchLoRAMatMulAlphaString(input_name)) {
                auto input_tensor = m_prefill_request->get_tensor(input_port);
                m_variableStates.push_back(std::make_shared<VariableState>(input_name, input_tensor));
                break;
            }
        }
    }
}

ov::npuw::LLMInferRequest::LLMInferRequest(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled_model)
    : ov::npuw::LLMInferBaseRequest(compiled_model) {
    init_ports();

    auto input_ids_port =
        ov::npuw::util::find_port_by_name(compiled_model->m_prefill_compiled->inputs(), layer_names::input_ids);
    if (input_ids_port.has_value()) {
        m_input_ids_name = layer_names::input_ids;
    } else {
        OPENVINO_ASSERT(
            ov::npuw::util::find_port_by_name(compiled_model->m_prefill_compiled->inputs(), layer_names::inputs_embeds)
                .has_value());
        m_input_ids_name = layer_names::inputs_embeds;
    }

    // Create and register all generate model variants.
    auto register_generate_request = [this](const std::shared_ptr<ov::IAsyncInferRequest>& req) {
        m_generate_requests.push_back(req);
        PortsMap in_ports, out_ports;
        // Register every tensor name of a port, not just get_any_name(): the map is later queried
        // by names derived from other requests' ports, which may pick a different alias than the
        // arbitrary one get_any_name() returns.
        for (const auto& p : req->get_compiled_model()->inputs()) {
            for (const auto& name : p.get_names()) {
                auto res = in_ports.emplace(name, p);
                OPENVINO_ASSERT(res.second, "Duplicate generate input tensor name across ports: ", name);
            }
        }
        for (const auto& p : req->get_compiled_model()->outputs()) {
            for (const auto& name : p.get_names()) {
                auto res = out_ports.emplace(name, p);
                OPENVINO_ASSERT(res.second, "Duplicate generate output tensor name across ports: ", name);
            }
        }
        m_generate_variant_in_ports.emplace(req, std::move(in_ports));
        m_generate_variant_out_ports.emplace(req, std::move(out_ports));
    };
    const size_t num_variants = compiled_model->m_generate_compiled_variants.size();
    m_generate_requests.reserve(num_variants);
    m_generate_base_requests.reserve(num_variants);
    for (size_t i = 0; i < num_variants; ++i) {
        auto base_req = compiled_model->m_generate_compiled_variants[i]->create_base_infer_request();
        m_generate_base_requests.push_back(base_req);
        register_generate_request(compiled_model->m_generate_compiled_variants[i]->wrap_async_infer_request(base_req));
    }
    // Set default to the largest variant for backward compatibility
    m_kvcache_request = m_generate_requests.back();
    // Set ports to ensure tensors aren't empty during bind_past_kv()
    m_kvcache_in_ports = m_generate_variant_in_ports.at(m_kvcache_request);
    m_kvcache_out_ports = m_generate_variant_out_ports.at(m_kvcache_request);

    m_prefill_base_request = compiled_model->m_prefill_compiled->create_base_infer_request();
    m_prefill_request = compiled_model->m_prefill_compiled->wrap_async_infer_request(m_prefill_base_request);

    // Register every tensor name of a port, not just get_any_name(): kv-cache copy derives lookup
    // keys (e.g. "present.*") from the generate request's port names, which may not coincide with
    // the arbitrary alias get_any_name() would pick for the matching prefill port.
    for (const auto& input_port : m_prefill_request->get_compiled_model()->inputs()) {
        for (const auto& name : input_port.get_names()) {
            auto res = m_prefill_in_ports.emplace(name, input_port);
            OPENVINO_ASSERT(res.second, "Duplicate prefill input tensor name across ports: ", name);
        }
    }
    for (const auto& output_port : m_prefill_request->get_compiled_model()->outputs()) {
        for (const auto& name : output_port.get_names()) {
            auto res = m_prefill_out_ports.emplace(name, output_port);
            OPENVINO_ASSERT(res.second, "Duplicate prefill output tensor name across ports: ", name);
        }
    }

    // NOTE: Granite-4.0-h-micro uses no Positional Encoding, it doesn't need it because
    //       Mamba inherently preserves information about the order of tokens.
    if (m_prefill_in_ports.find(layer_names::position_ids) == m_prefill_in_ports.end()) {
        m_position_ids_present = false;
        for (const auto& variant : m_generate_variant_in_ports) {
            OPENVINO_ASSERT(variant.second.find(layer_names::position_ids) == variant.second.end(),
                            "Generate model variant unexpectedly has position_ids port while prefill hasn't!");
        }
    }

    init_past_name_lists();

    m_swa_cache = std::make_unique<SwaKVCacheHelper>(*this, m_npuw_llm_compiled_model->m_swa_window_size);

    m_pre_alloc_device = init_pre_alloc_device();
    m_stored_tokens_state = std::make_shared<ov::npuw::StoredTokensState>();
    init_lora_states();

    // Wire the continuous prefill negotiation channel when it is enabled for the
    // compiled model. Without it the stored tokens state keeps its legacy contract.
    if (compiled_model->m_enable_continuous_prefill) {
        m_continuation.enable(static_cast<uint32_t>(compiled_model->m_prefill_chunk_size),
                              compiled_model->m_kvcache_desc.max_prompt_size);
        m_stored_tokens_state->attach_continuation(&m_continuation);
        LOG_INFO("Continuous prefill is active for this infer request.");
    }

    m_eagle3_ext.initialize(m_npuw_llm_compiled_model->m_is_eagle, m_prefill_in_ports, m_prefill_out_ports);

    // Instantiate the KV cache strategy and run one-time initialization.
    // on_initialize() requires prefill ports, m_generate_requests, and m_pre_alloc_device
    // to be fully populated, so both steps live here at the end of setup.
    if (m_npuw_llm_compiled_model->m_is_block_kv_cache) {
        m_kvcache_strategy = std::make_unique<LLMBlockKVCacheStrategy>(*this);
    } else {
        m_kvcache_strategy = std::make_unique<LLMContinuousKVCacheStrategy>(*this);
    }
    m_kvcache_strategy->on_initialize();
    // Lincache/SWA shape is kvcache_size-independent, so the same tensor can be shared across all
    // generate variants.
    share_lincache_across_generate_variants();
    m_swa_cache->share_across_generate_variants();

    if (m_npuw_llm_compiled_model->m_enable_prefix_caching) {
        const size_t prefix_cache_count = m_npuw_llm_compiled_model->m_longrope_context_limit > 0u ? 2u : 1u;
        m_prefix_caching_helpers.reserve(prefix_cache_count);
        for (size_t i = 0; i < prefix_cache_count; ++i) {
            m_prefix_caching_helpers.push_back(std::make_unique<PrefixCachingHelper>(*this));
        }
    }

    if (compiled_model->m_lm_head_compiled) {
        m_lm_head_request = compiled_model->m_lm_head_compiled->create_infer_request();
        OPENVINO_ASSERT(m_lm_head_request);
        const ov::Output<const ov::Node> lm_head_embed_port = m_lm_head_request->get_inputs()[0];
        m_lm_head_logits_port = m_lm_head_request->get_outputs()[0];
        m_prefill_request->set_tensor(m_prefill_out_ports.at(layer_names::output_embeds),
                                      m_lm_head_request->get_tensor(lm_head_embed_port));

        // Set output_embeds tensor for all generate variants
        for (auto& generate_req : m_generate_requests) {
            const auto& variant_out_ports = m_generate_variant_out_ports.at(generate_req);
            generate_req->set_tensor(variant_out_ports.at(layer_names::output_embeds),
                                     m_lm_head_request->get_tensor(lm_head_embed_port));
        }
    }

    if (compiled_model->m_use_chunk_prefill) {
        m_prefill_other_outs_seqdims = compiled_model->m_prefill_other_outs_seqdims;
        for (auto&& [out_port, out_dim] : m_prefill_other_outs_seqdims) {
            const auto& chunked_shape = out_port.get_partial_shape();
            auto full_max_len_shape = chunked_shape;
            full_max_len_shape[out_dim] = m_npuw_llm_compiled_model->m_kvcache_desc.max_prompt_size;
            m_prefill_other_outs_accum.emplace(
                out_port,
                ov::get_tensor_impl(ov::Tensor(out_port.get_element_type(), full_max_len_shape.get_shape())));
        }
    }

    // FIXME: E-177589
    // FIXME: "fixes"/workarounds caching import on CPU (also might be related to bf16 weights).
    // Unclear how it's related. Previously fill_tensor()
    // was in copy_kvcache() call. When it was removed, it broke the import accuracy.
    bool enable_cpu_wa = false;
    const auto& kvcache_compiled = m_npuw_llm_compiled_model->m_kvcache_compiled;
    for (std::size_t idx = 0; idx < kvcache_compiled->num_submodels(); ++idx) {
        if (ov::npuw::util::starts_with(kvcache_compiled->submodel_device(idx), "CPU")) {
            enable_cpu_wa = true;
            break;
        }
    }
    ov::Any kvcache_weight_bank_alloc =
        compiled_model->m_kvcache_compiled->get_property(ov::intel_npu::npuw::weights_bank_alloc.name());
    if (kvcache_weight_bank_alloc.as<std::string>() == "CPU") {
        enable_cpu_wa = true;
    }
    if (enable_cpu_wa) {
        // Apply CPU workaround only for the largest variant since all variants share its past KV tensors
        auto& largest_kvcache_req = m_generate_requests.back();
        const auto& variant_in_ports = m_generate_variant_in_ports.at(largest_kvcache_req);
        // NB: Use fill_tensor_bytes to zero-fill regardless of element type.
        // fill_tensor<ov::float16> would fail with a type mismatch error for i8 kv-cache
        auto zero_fill_past_tensors = [&](const std::vector<std::string>& past_names) {
            for (const auto& past_name : past_names) {
                auto past_tensor = largest_kvcache_req->get_tensor(variant_in_ports.at(past_name));
                ov::npuw::util::fill_tensor_bytes(past_tensor, 0u);
            }
        };
        zero_fill_past_tensors(m_kvcache_past_names);
        zero_fill_past_tensors(m_lincache_past_names);
        zero_fill_past_tensors(m_swa_past_names);
    }

    m_generate_initialized = false;

    init_spatial_prefill();

    m_llm_profile.report_on_die = ov::npuw::profiling_enabled();
    m_llm_profile.area = "LLM/execution";
}

bool ov::npuw::LLMInferRequest::use_longrope_prefix_cache(const ov::SoPtr<ov::ITensor>& position_ids) const {
    const auto context_limit = m_npuw_llm_compiled_model->m_longrope_context_limit;
    if (context_limit == 0u || m_prefix_caching_helpers.size() < 2u) {
        return false;
    }

    const auto max_position_id = get_max_position_id(position_ids);
    return max_position_id >= 0 && static_cast<uint64_t>(max_position_id) >= context_limit;
}

ov::npuw::PrefixCachingHelper* ov::npuw::LLMInferRequest::get_prefix_caching_helper(
    const ov::SoPtr<ov::ITensor>& position_ids) {
    if (m_prefix_caching_helpers.empty()) {
        return nullptr;
    }

    const size_t cache_index = use_longrope_prefix_cache(position_ids) ? 1u : 0u;
    return m_prefix_caching_helpers.at(cache_index).get();
}

std::string ov::npuw::LLMInferRequest::init_pre_alloc_device() {
    bool pre_alloc_on_npu = true;
    const auto& kvcache_compiled = m_npuw_llm_compiled_model->m_kvcache_compiled;
    for (std::size_t idx = 0; idx < kvcache_compiled->num_submodels(); ++idx) {
        if (!ov::npuw::util::starts_with(kvcache_compiled->submodel_device(idx), "NPU")) {
            pre_alloc_on_npu = false;
            break;
        }
    }

    return pre_alloc_on_npu ? "NPU" : "CPU";
}

void ov::npuw::LLMInferRequest::init_past_name_lists() {
    m_kvcache_past_names.clear();
    m_lincache_past_names.clear();
    m_swa_past_names.clear();
    m_qsa_key_block_size = 0u;

    for (const auto& input_port : m_kvcache_request->get_compiled_model()->inputs()) {
        const auto& all_names = input_port.get_names();
        for (const auto& name : all_names) {
            if (ov::npuw::util::starts_with_past_qsa_state(name)) {
                // QSA states are not linear-attention ones but are carried the same way:
                // static shapes, full-tensor present -> past copy
                m_lincache_past_names.push_back(name);
                if (ov::npuw::util::starts_with(name, "cache_params.past.incomplete_index_key")) {
                    const auto& shape = input_port.get_partial_shape();
                    OPENVINO_ASSERT(shape.rank().is_static() && shape.size() == 3 && shape[1].is_static(),
                                    "Unexpected QSA state shape ",
                                    shape,
                                    " of ",
                                    name);
                    m_qsa_key_block_size = static_cast<uint32_t>(shape[1].get_length()) + 1u;
                }
                break;
            }
            if (ov::npuw::util::starts_with_past_lincache(name)) {
                m_lincache_past_names.push_back(name);
                break;
            }
            if (ov::npuw::util::is_swa_kv_cache_name(name)) {
                m_swa_past_names.push_back(name);
                break;
            }
            if (ov::npuw::util::isKVCacheName(name)) {
                m_kvcache_past_names.push_back(name);
                break;
            }
        }
    }
}

void ov::npuw::LLMInferRequest::zero_prefill_past_tensors(const std::vector<std::string>& past_names) {
    namespace uu = ov::npuw::util;
    for (const auto& input_name : past_names) {
        if (m_prefill_in_ports.find(input_name) != m_prefill_in_ports.end()) {
            uu::fill_tensor_bytes(m_prefill_request->get_tensor(m_prefill_in_ports.at(input_name)), 0u);
        }
    }
}

void ov::npuw::LLMInferRequest::bind_past_kv() {
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    if (kvcache_desc.v_tensors_transposed_pre != kvcache_desc.v_tensors_transposed_gen) {
        // FIXME: disable kv cache sharing when one of the models is transposed for now
        return;
    }

    // Only reuse KV cache related tensors (past_key_values)
    for (const auto& [input_name, prefill_in_port] : m_prefill_in_ports) {
        // Only process KV cache inputs (past_key_values)
        if (input_name.find(layer_names::past_key_values) == std::string::npos) {
            continue;
        }

        // Check if the kv cache request has the same input port
        if (m_kvcache_in_ports.find(input_name) == m_kvcache_in_ports.end()) {
            continue;
        }

        const auto& kvcache_in_port = m_kvcache_in_ports.at(input_name);
        const auto& kvcache_past_kv_in_tensor = m_kvcache_request->get_tensor(kvcache_in_port);
        auto data = kvcache_past_kv_in_tensor->data();

        auto origTensor = m_prefill_request->get_tensor(prefill_in_port);
        auto new_tensor =
            ov::get_tensor_impl(ov::Tensor(origTensor->get_element_type(), origTensor->get_shape(), data));
        m_prefill_request->set_tensor(prefill_in_port, new_tensor);

        // Record that we have already bind past_kv, will need data copy when update past kv in infer requests to
        // ensure correct data layout
        m_past_kv_bound = true;
    }
}

std::shared_ptr<ov::IAsyncInferRequest> ov::npuw::LLMInferRequest::select_generate_request(int64_t prompt_length) {
    // Select the largest variant if prompt_length is 0 (unknown)
    if (prompt_length == 0) {
        LOG_DEBUG("Prompt length unknown, using largest variant");
        return m_generate_requests.back();
    }

    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    // Calculate expected total tokens: prompt + min_response_len
    // min_response_len = total_size - max_prompt_size
    uint32_t min_response_len = kvcache_desc.total_size - kvcache_desc.max_prompt_size;
    int64_t expected_total_tokens = prompt_length + min_response_len;

    const auto& kvcache_sizes = m_npuw_llm_compiled_model->m_kvcache_sizes;
    // Defence in depth: kvcache_sizes and m_generate_requests are parallel containers (one size per
    // variant). We index m_generate_requests by a kvcache_sizes position below, so never walk past the
    // shorter of the two even if a tampered blob slipped an inconsistent size table past the loader.
    const size_t num_variants = std::min(kvcache_sizes.size(), m_generate_requests.size());
    // Find the smallest variant that can accommodate the expected token count
    for (size_t i = 0; i < num_variants; ++i) {
        if (expected_total_tokens <= kvcache_sizes[i]) {
            LOG_DEBUG("Selected generate request " << (i + 1) << "/" << kvcache_sizes.size() << " with size "
                                                   << kvcache_sizes[i] << " for prompt_length=" << prompt_length
                                                   << " (expected_total=" << expected_total_tokens << " tokens)");
            return m_generate_requests[i];
        }
    }

    // Fallback to the largest variant if expected_total_tokens exceeds all predefined sizes
    LOG_WARN("No suitable generate request found for expected_total_tokens="
             << expected_total_tokens << " (prompt_length=" << prompt_length << "), using largest variant");
    return m_generate_requests.back();
}

void ov::npuw::LLMInferRequest::apply_lora() {
    uint32_t max_low_rank_dim_size = m_npuw_llm_compiled_model->m_max_lora_rank;

    for (auto state : m_variableStates) {
        auto state_name = state->get_name();
        auto state_tensor = state->get_state();

        auto variableState = dynamic_cast<VariableState*>(state.operator->());
        if (!variableState) {
            OPENVINO_THROW("Failed to cast ov::IVariableState to VariableState.");
        }

        bool stateUpdated = variableState->is_state_updated();
        if (!stateUpdated) {
            continue;
        }

        if (state_tensor->get_size() == 0) {
            // Generate without LoRA:
            // the size of applied LoRA tensor from GenAI is 0

            auto prefill_lora_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(state_name));
            auto kvcach_lora_in_tensor = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(state_name));

            // Disable adapter by setting alpha to 0
            if (ov::npuw::util::matchLoRAMatMulAlphaString(state_name)) {
                ov::npuw::util::fill_tensor_bytes(prefill_lora_in_tensor, 0u);
                ov::npuw::util::fill_tensor_bytes(kvcach_lora_in_tensor, 0u);
            }
        } else {
            // Generate with LoRA
            auto infer_tensor_shape = m_prefill_request->get_tensor(m_prefill_in_ports.at(state_name))->get_shape();
            auto state_tensor_shape = state_tensor->get_shape();
            auto lora_dims = get_lora_dims_by_name(state_name);
            auto low_rank_dim = std::get<0>(lora_dims);
            auto full_rank_dim = std::get<1>(lora_dims);

            check_tensor_shape_compatibility(state_tensor_shape,
                                             infer_tensor_shape,
                                             full_rank_dim,
                                             low_rank_dim,
                                             max_low_rank_dim_size);

            uint32_t state_tensor_rank = static_cast<uint32_t>(state_tensor_shape[low_rank_dim]);
            uint32_t target_lora_rank = static_cast<uint32_t>(infer_tensor_shape[low_rank_dim]);

            auto prefill_lora_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(state_name));
            auto new_infer_tensor = ov::npuw::util::allocMem(prefill_lora_in_tensor->get_element_type(),
                                                             prefill_lora_in_tensor->get_shape(),
                                                             m_pre_alloc_device,
                                                             m_npuw_llm_compiled_model->get_plugin());
            bool has_padding = state_tensor_rank != target_lora_rank;
            if (has_padding) {
                // Clear padding tensor in infer request
                ov::npuw::util::fill_tensor_bytes(new_infer_tensor, 0u);
            }

            // Fill LoRA into infer request
            auto fill_lora_in_tensor = [low_rank_dim, state_tensor_rank](ov::SoPtr<ov::ITensor> state_tensor,
                                                                         ov::SoPtr<ov::ITensor> infer_tensor,
                                                                         bool has_padding) {
                if (!has_padding) {
                    NPUW_ASSERT(
                        infer_tensor._ptr &&
                        "target request returned null tensor for LoRA input port — request may be uninitialized");
                    state_tensor->copy_to(infer_tensor._ptr);
                    return;
                }

                auto new_tensor_slice =
                    ov::npuw::util::make_tensor_slice(infer_tensor, low_rank_dim, 0u, state_tensor_rank);
                if (low_rank_dim == 1) {
                    copy_columns_by_row_chunks_2d(state_tensor, new_tensor_slice);
                } else {
                    NPUW_ASSERT(new_tensor_slice._ptr &&
                                "null slice of LoRA infer tensor — tensor may be uninitialized or have wrong shape");
                    state_tensor->copy_to(new_tensor_slice._ptr);
                }
            };
            fill_lora_in_tensor(state_tensor, new_infer_tensor, has_padding);

            // Set new tensor for inference
            m_prefill_request->set_tensor(m_prefill_in_ports.at(state_name), new_infer_tensor);
            m_kvcache_request->set_tensor(m_kvcache_in_ports.at(state_name), new_infer_tensor);
        }
        variableState->clear_state_updated();
    }
}

void ov::npuw::LLMInferRequest::prepare_for_new_conversation() {
    prepare_for_new_conversation(0);
}

void ov::npuw::LLMInferRequest::zero_prefill_staging() {
    namespace uu = ov::npuw::util;

    uu::fill_tensor_bytes(m_prefill_request->get_tensor(m_prefill_in_ports.at(m_input_ids_name)), 0u);
    if (auto type_ids_port = m_prefill_in_ports.find(layer_names::token_type_ids);
        type_ids_port != m_prefill_in_ports.end()) {
        uu::fill_tensor_bytes(m_prefill_request->get_tensor(type_ids_port->second), 0u);
    }
    auto prefill_attention_mask = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
    if (m_npuw_llm_compiled_model->m_attention_mask_is_4d_float) {
        fill_additive_attention_mask(prefill_attention_mask);
    } else {
        uu::fill_tensor<int64_t>(prefill_attention_mask, 0);
    }

    if (m_position_ids_present) {
        uu::fill_tensor<int64_t>(m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::position_ids)), 0);
    }

    // Gemma4: Clear per_layer_inputs if present
    if (auto per_layer_port = m_prefill_in_ports.find(layer_names::per_layer_inputs);
        per_layer_port != m_prefill_in_ports.end()) {
        uu::fill_tensor_bytes(m_prefill_request->get_tensor(per_layer_port->second), 0u);
    }
}

void ov::npuw::LLMInferRequest::bind_generate_variant(int64_t prompt_length) {
    // The function internally calculates expected total tokens (prompt + min_response_len)
    m_kvcache_request = select_generate_request(prompt_length);
    m_kvcache_in_ports = m_generate_variant_in_ports.at(m_kvcache_request);
    m_kvcache_out_ports = m_generate_variant_out_ports.at(m_kvcache_request);
    // Record the selected variant index for O(1) capacity queries and mid-decode switching.
    const auto& reqs = m_generate_requests;
    const auto it = std::find(reqs.begin(), reqs.end(), m_kvcache_request);
    // A miss would make std::distance yield reqs.size(), an out-of-bounds index later used to look up
    // m_kvcache_sizes (get_current_variant_capacity). select_generate_request() always returns an
    // element of m_generate_requests, so a miss means invariants upstream are broken.
    OPENVINO_ASSERT(it != reqs.end(), "NPUW: active kvcache request is not among the generate variants.");
    m_kvcache_variant_idx = static_cast<size_t>(std::distance(reqs.begin(), it));
}

void ov::npuw::LLMInferRequest::prepare_for_new_conversation(int64_t prompt_length) {
    // A continued prefill that failed mid-way may leave its delta base behind;
    // a full prefill always addresses the caller tensors from zero.
    m_continued_prefill_base = 0u;

    zero_prefill_staging();

    m_kvcache_strategy->on_reset(prompt_length > 0 ? static_cast<uint32_t>(prompt_length) : 0u);

    zero_prefill_past_tensors(m_lincache_past_names);
    m_swa_cache->zero_prefill_tensors();

    m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens = 0u;

    // Select the appropriate generate inference request variant based on prompt length
    bind_generate_variant(prompt_length);
}

void ov::npuw::LLMInferRequest::copy_kvcache() {
    namespace uu = ov::npuw::util;
    LOG_DEBUG("Copying kv-cache from prefill to generate model.");
    LOG_BLOCK();
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    // FIXME: Find only matching by names outputs and copy them, having previously checked that such inputs exist
    ov::parallel_for(m_kvcache_past_names.size(), [&](size_t out_idx) {
        const auto& past_input_name = m_kvcache_past_names[out_idx];

        const auto output_name = ov::npuw::util::past_key_values_to_present_name(past_input_name);
        OPENVINO_ASSERT(m_prefill_out_ports.find(output_name) != m_prefill_out_ports.end(),
                        "Inconsistent input/output naming for KV cache: ",
                        past_input_name,
                        " has no matching output in prefill model.");
        auto prefill_out_tensor = m_prefill_request->get_tensor(m_prefill_out_ports.at(output_name));
        const auto input_name = resolve_kv_input_name(output_name, m_kvcache_in_ports);
        if (!input_name.has_value()) {
            LOG_DEBUG("Output name " << output_name << " has no matching past kv-cache input. Skipping.");
            return;
        }
        const auto is_value_tensor = output_name.find("value") != std::string::npos;
        const auto kv_dim = [&](bool v_trans) -> uint32_t {
            return (is_value_tensor && v_trans) ? 3u : kvcache_desc.dim;
        };

        const auto& pre_kv_dim = kv_dim(kvcache_desc.v_tensors_transposed_pre);
        const auto& gen_kv_dim = kv_dim(kvcache_desc.v_tensors_transposed_gen);
        auto kvcache_in_tensor = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(input_name.value()));

        const auto prefill_chunk_size = m_npuw_llm_compiled_model->m_prefill_chunk_size;
        const bool use_chunk_prefill = m_npuw_llm_compiled_model->m_use_chunk_prefill;
        if (use_chunk_prefill) {
            // The chunk prefilled KV results are divided into two parts:
            // Part 1: The KV results from loops 1 to n-1 have been copied into the 'past' KV input tensor
            // Part 2: The kv results from the last loop remain in the 'present' KV output tensor
            // The task is to copy both parts into the KV-cache input tensor for the decoding process

            // Copy part 1 KV results
            // tokens_in_past_chunks may be 0 in case short prompts are prefilled in single chunk
            auto tokens_in_past_chunks = kvcache_desc.num_stored_tokens - m_tokens_in_present_chunk;
            if (tokens_in_past_chunks > 0) {
                // Create backup of past KV tensor when buffer sharing is enabled to prevent data corruption
                // This is necessary because subsequent copy operations would overwrite the shared buffer
                auto prefill_past_kv = m_prefill_request->get_tensor(m_prefill_in_ports.at(input_name.value()));
                ov::SoPtr<ov::ITensor> tmp_dense_kv_tensor;
                ov::SoPtr<ov::ITensor> prefill_past_kv_chunks;
                if (m_past_kv_bound) {
                    tmp_dense_kv_tensor = ov::npuw::util::allocMem(prefill_past_kv->get_element_type(),
                                                                   prefill_past_kv->get_shape(),
                                                                   m_pre_alloc_device,
                                                                   m_npuw_llm_compiled_model->get_plugin());
                    NPUW_ASSERT(tmp_dense_kv_tensor._ptr &&
                                "KV cache buffer allocation failed — check device availability and memory constraints");
                    prefill_past_kv->copy_to(tmp_dense_kv_tensor._ptr);
                    prefill_past_kv_chunks = make_tensor_slice(tmp_dense_kv_tensor,
                                                               pre_kv_dim,
                                                               0u,
                                                               static_cast<uint32_t>(tokens_in_past_chunks));
                } else {
                    prefill_past_kv_chunks = make_tensor_slice(prefill_past_kv,
                                                               pre_kv_dim,
                                                               0u,
                                                               static_cast<uint32_t>(tokens_in_past_chunks));
                }

                auto kvcache_past_kv_chunks = uu::make_tensor_slice(kvcache_in_tensor,
                                                                    gen_kv_dim,
                                                                    0u,
                                                                    static_cast<uint32_t>(tokens_in_past_chunks));

                uu::copy_tensor_by_dim(prefill_past_kv_chunks, kvcache_past_kv_chunks, pre_kv_dim, gen_kv_dim);
            }

            // Copy part 2 KV results
            auto prefill_present_kv_chunk =
                uu::make_tensor_slice(prefill_out_tensor,
                                      pre_kv_dim,
                                      static_cast<uint32_t>(prefill_chunk_size - m_tokens_in_present_chunk),
                                      static_cast<uint32_t>(prefill_chunk_size));

            auto kvcache_last_kv_chunk = uu::make_tensor_slice(kvcache_in_tensor,
                                                               gen_kv_dim,
                                                               static_cast<uint32_t>(tokens_in_past_chunks),
                                                               kvcache_desc.num_stored_tokens);

            uu::copy_tensor_by_dim(prefill_present_kv_chunk, kvcache_last_kv_chunk, pre_kv_dim, gen_kv_dim);
        } else {
            auto prefill_out_slice =
                uu::make_tensor_slice(prefill_out_tensor,
                                      pre_kv_dim,
                                      kvcache_desc.max_prompt_size - kvcache_desc.num_stored_tokens,
                                      kvcache_desc.max_prompt_size);

            auto kvcache_in_slice =
                uu::make_tensor_slice(kvcache_in_tensor, gen_kv_dim, 0u, kvcache_desc.num_stored_tokens);

            uu::copy_tensor_by_dim(prefill_out_slice, kvcache_in_slice, pre_kv_dim, gen_kv_dim);
        }
    });
    LOG_DEBUG("Done.");
}

void ov::npuw::LLMInferRequest::update_kvcache_for(
    std::shared_ptr<ov::IAsyncInferRequest> request,
    const std::unordered_map<std::string, ov::Output<const ov::Node>>& in_ports,
    const std::unordered_map<std::string, ov::Output<const ov::Node>>& out_ports,
    uint32_t num_tokens,
    bool v_transposed) {
    namespace uu = ov::npuw::util;
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;

    for (std::size_t i = 0; i < m_kvcache_past_names.size(); ++i) {
        const auto& input_name = m_kvcache_past_names[i];
        OPENVINO_ASSERT(in_ports.find(input_name) != in_ports.end(),
                        "There is no ",
                        input_name,
                        " in input ports map, while it is expected!");
        const auto& output_name = std::regex_replace(input_name, std::regex(layer_names::past_key_values), "present");
        OPENVINO_ASSERT(out_ports.find(output_name) != out_ports.end(),
                        "There is no ",
                        output_name,
                        " in output ports map, while it is expected!");

        auto dst_tensor = request->get_tensor(in_ports.at(input_name));
        const auto& kv_dim = (output_name.find("value") != std::string::npos && v_transposed) ? 3u : kvcache_desc.dim;
        auto dst_slice = uu::make_tensor_slice(dst_tensor,
                                               kv_dim,
                                               kvcache_desc.num_stored_tokens - num_tokens,
                                               kvcache_desc.num_stored_tokens);
        auto src_tensor = request->get_tensor(out_ports.at(output_name));

        // NOTE: Sometimes present kv layer can contain greater seq_len
        //       than was sent to be processed
        uint32_t src_seq_len = static_cast<uint32_t>(src_tensor->get_shape()[kv_dim]);
        OPENVINO_ASSERT(num_tokens <= src_seq_len);
        if (src_seq_len > num_tokens) {
            auto src_slice = uu::make_tensor_slice(src_tensor, kv_dim, src_seq_len - num_tokens, src_seq_len);
            uu::copy_tensor_by_dim(src_slice, dst_slice, kv_dim, kv_dim);
        } else {
            uu::copy_tensor_by_dim(src_tensor, dst_slice, kv_dim, kv_dim);
        }
    }
}

void ov::npuw::LLMInferRequest::share_lincache_across_generate_variants() {
    if (m_generate_requests.size() <= 1 || m_lincache_past_names.empty()) {
        return;
    }
    const auto& largest_req = m_generate_requests.back();
    const auto& largest_ports = m_generate_variant_in_ports.at(largest_req);
    std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> lincache_tensors;
    for (const auto& name : m_lincache_past_names) {
        lincache_tensors[name] = largest_req->get_tensor(largest_ports.at(name));
    }
    for (size_t i = 0; i < m_generate_requests.size() - 1; ++i) {
        const auto& variant_ports = m_generate_variant_in_ports.at(m_generate_requests[i]);
        for (const auto& name : m_lincache_past_names) {
            m_generate_requests[i]->set_tensor(variant_ports.at(name), lincache_tensors.at(name));
        }
    }
    LOG_INFO("Shared " << m_lincache_past_names.size() << " lincache tensors across " << m_generate_requests.size()
                       << " generate variants");
}

void ov::npuw::LLMInferRequest::copy_lincache(
    std::shared_ptr<ov::IAsyncInferRequest> from_request,
    std::shared_ptr<ov::IAsyncInferRequest> to_request,
    const std::unordered_map<std::string, ov::Output<const ov::Node>>& from_ports,
    const std::unordered_map<std::string, ov::Output<const ov::Node>>& to_ports) {
    namespace uu = ov::npuw::util;
    LOG_DEBUG("Copying linear cache.");
    LOG_BLOCK();
    ov::parallel_for(m_lincache_past_names.size(), [&](size_t out_idx) {
        const auto& input_name = m_lincache_past_names[out_idx];
        OPENVINO_ASSERT(to_ports.find(input_name) != to_ports.end(),
                        "Inconsistent input/output naming for linear cache: ",
                        input_name,
                        " not found in model inputs.");
        auto to_tensor = to_request->get_tensor(to_ports.at(input_name));

        const auto& output_name = std::regex_replace(input_name, std::regex("past"), "present");
        OPENVINO_ASSERT(from_ports.find(output_name) != from_ports.end(),
                        "Inconsistent input/output naming for linear cache: ",
                        output_name,
                        " not found in model outputs.");
        auto from_tensor = from_request->get_tensor(from_ports.at(output_name));

        NPUW_ASSERT(to_tensor._ptr &&
                    "destination request returned null tensor for output port — request may be uninitialized");
        from_tensor->copy_to(to_tensor._ptr);
    });
    LOG_DEBUG("Done.");
}

uint32_t ov::npuw::LLMInferRequest::get_current_variant_capacity() const {
    // The generate model's past KV input tensor is shaped to (kv_size - max_generation_token_len)
    // by ReshapeToStatic. Capacity is the number of past tokens that fit, not the total KV window.
    const uint32_t kv_size = m_npuw_llm_compiled_model->m_kvcache_sizes.at(m_kvcache_variant_idx);
    const uint32_t max_gen_len = m_npuw_llm_compiled_model->m_kvcache_desc.max_generation_token_len;
    OPENVINO_ASSERT(kv_size >= max_gen_len,
                    "KV cache size ",
                    kv_size,
                    " is smaller than max_generation_token_len ",
                    max_gen_len,
                    ".");
    return kv_size - max_gen_len;
}

bool ov::npuw::LLMInferRequest::try_switch_to_larger_variant() {
    const size_t next_idx = m_kvcache_variant_idx + 1;
    const auto& kvcache_sizes = m_npuw_llm_compiled_model->m_kvcache_sizes;
    // Guard against both: m_generate_requests[next_idx] and kvcache_sizes[next_idx]. They are
    // parallel (one size per variant) and the loader enforces equal length, but bounding only
    // one while indexing the other is the anti-pattern that makes out-of-bounds vulnerabilities
    // exploitable.
    if (next_idx >= m_generate_requests.size() || next_idx >= kvcache_sizes.size()) {
        return false;  // already at the largest variant
    }
    LOG_INFO("KV cache capacity (" << kvcache_sizes[m_kvcache_variant_idx] << ") reached at "
                                   << m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens
                                   << " stored tokens; switching to variant with capacity " << kvcache_sizes[next_idx]
                                   << ".");
    const auto old_req = m_kvcache_request;
    const auto old_in_ports = m_kvcache_in_ports;
    m_kvcache_variant_idx = next_idx;
    m_kvcache_request = m_generate_requests[next_idx];
    m_kvcache_in_ports = m_generate_variant_in_ports.at(m_kvcache_request);
    m_kvcache_out_ports = m_generate_variant_out_ports.at(m_kvcache_request);
    m_kvcache_strategy->on_generate_variant_switch(old_req, old_in_ports, m_kvcache_request, m_kvcache_in_ports);
    return true;
}

void ov::npuw::LLMInferRequest::trim_kvcache_for_speculative_decoding(ov::SoPtr<ov::ITensor> position_ids) {
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    // FIXME: It won't work with Qwen2.5-VL/Omni for now.
    OPENVINO_ASSERT((position_ids->get_shape().size() == 2) && (position_ids->get_shape().back() >= 1));
    auto position_id = position_ids->data<int64_t>()[0];
    const uint32_t position_id_u32 = static_cast<uint32_t>(position_id);
    if (kvcache_desc.num_stored_tokens < position_id_u32) {
        LOG_WARN("Position id " << position_id_u32 << " is larger than current stored tokens "
                                << kvcache_desc.num_stored_tokens << ". Skipping trimming kv cache.");
        return;
    }
    auto dirty_num = kvcache_desc.num_stored_tokens - position_id_u32;
    if (dirty_num > 0) {
        LOG_DEBUG("Trim kv cache from " << kvcache_desc.num_stored_tokens << " length" << " to " << position_id_u32
                                        << " length");
        // The QSA states are overwritten after every generate step and cannot be rewound. The incomplete block of the
        // accepted prefix is only intact when no block was completed since it: the rollback stays within that block,
        // or the prefix ends at a block boundary (no pending tokens). The block keys past the prefix are masked anyway.
        if (m_qsa_key_block_size > 0u) {
            const auto r = m_qsa_key_block_size;
            OPENVINO_ASSERT(position_id_u32 % r == 0u || position_id_u32 / r == kvcache_desc.num_stored_tokens / r,
                            "NPUW: rolling back the QSA states from ",
                            kvcache_desc.num_stored_tokens,
                            " to ",
                            position_id_u32,
                            " tokens across a key block boundary (block size ",
                            r,
                            ") is not supported");
        }
    }
    kvcache_desc.num_stored_tokens -= dirty_num;
}

void ov::npuw::LLMInferRequest::clear_chunk_prefill_kv_cache() {
    for (const auto& input_name : m_kvcache_past_names) {
        OPENVINO_ASSERT(m_prefill_in_ports.find(input_name) != m_prefill_in_ports.end(),
                        "Inconsistent input/output naming for KV cache: ",
                        input_name,
                        " not found in prefill model inputs.");

        auto chunk_prefill_kvcache_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(input_name));

        // NB: Use fill_tensor_bytes to zero-fill regardless of element type.
        // After KV cache compression, past KV inputs may be i8 precision, and
        // fill_tensor<ov::float16> would fail with a type mismatch error.
        ov::npuw::util::fill_tensor_bytes(chunk_prefill_kvcache_in_tensor, 0u);
    }
}

void LLMInferRequest::accumulate_other_chunked_outputs(uint32_t start_offset,
                                                       uint32_t chunk_token_count,
                                                       uint32_t processed_token_count,
                                                       uint32_t max_seq_len) {
    LOG_INFO("Accumulating other chunked outputs into full ones, chunk_token_count:"
             << chunk_token_count << ", processed_token_count:" << processed_token_count
             << ", max_seq_len:" << max_seq_len);
    OPENVINO_ASSERT(
        chunk_token_count + processed_token_count <= max_seq_len,
        "Sanity check for input parameters: chunk_token_count + processed_token_count must be <= max_seq_len");

    for (auto&& [port, dim] : m_prefill_other_outs_seqdims) {
        LOG_BLOCK();
        LOG_VERB("Processing chunked output tensor at index " << port << " with sequence dimension " << dim);
        auto chunk_tensor = m_prefill_request->get_tensor(port);
        const auto& chunk_shape = chunk_tensor->get_shape();

        auto full_tensor = m_prefill_other_outs_accum[port];
        const auto& full_shape = full_tensor->get_shape();
        LOG_VERB("Its full counterpart has shape: " << full_shape);

        OPENVINO_ASSERT(chunk_shape[dim] <= full_shape[dim],
                        "Sequence length of chunk tensor must be <= sequence length of full tensor.");

        // The chunk_tensor is right-aligned with padding on the left.
        const uint32_t chunk_seq_len = static_cast<uint32_t>(chunk_shape[dim]);
        const uint32_t chunk_start_offset = chunk_seq_len - chunk_token_count;
        auto chunk_tensor_slice =
            util::make_tensor_slice(chunk_tensor, static_cast<uint32_t>(dim), chunk_start_offset, chunk_seq_len);

        // Accumulating the full tensor preserving the left padding.
        // Starting with the offset that is the max_seq_len - real input_prompt_len,
        // accumulation is performed from the left to right.
        const uint32_t full_seq_len = static_cast<uint32_t>(full_shape[dim]);
        OPENVINO_ASSERT(full_seq_len == max_seq_len,
                        "Pre-allocated tensor size (" + std::to_string(full_seq_len) +
                            ") must match max sequence length (" + std::to_string(max_seq_len) + ")");
        const auto full_tensor_slice_begin = start_offset + processed_token_count;
        const auto full_tensor_slice_end = full_tensor_slice_begin + chunk_token_count;
        auto full_tensor_slice = util::make_tensor_slice(full_tensor,
                                                         static_cast<uint32_t>(dim),
                                                         full_tensor_slice_begin,
                                                         full_tensor_slice_end);

        chunk_tensor_slice->copy_to(full_tensor_slice._ptr);

        LOG_VERB("Copied chunk [" << chunk_start_offset << ":" << chunk_seq_len << "] to position ["
                                  << full_tensor_slice_begin << ":" << full_tensor_slice_end << "], "
                                  << chunk_token_count << " tokens");
    }
}

void ov::npuw::LLMInferRequest::init_spatial_prefill() {
    const auto& compiled = m_npuw_llm_compiled_model;
    if (!compiled->m_prefill_spatial || !compiled->m_use_chunk_prefill) {
        return;
    }
    auto just = std::dynamic_pointer_cast<JustInferRequest>(m_prefill_base_request);
    std::string reason;
    if (compiled->m_is_block_kv_cache) {
        reason = "block KV cache";
    } else if (compiled->m_enable_prefix_caching) {
        reason = "prefix caching";
    } else if (!m_swa_past_names.empty() || compiled->m_swa_window_size != 0) {
        reason = "SWA cache";
    } else if (!m_lincache_past_names.empty()) {
        reason = "linear attention cache";
    } else if (m_eagle3_ext.is_eagle3_model()) {
        reason = "eagle3";
    } else if (!m_prefill_other_outs_seqdims.empty()) {
        reason = "accumulated prefill outputs";
    } else if (!just) {
        reason = "prefill request is not JustInferRequest";
    } else {
        reason = just->spatial_prefill_fallback_reason();
    }
    if (!reason.empty()) {
        LOG_WARN("Spatial prefill falls back to chunk-major: " << reason);
        return;
    }
    auto prefill = std::dynamic_pointer_cast<ov::npuw::CompiledModel>(compiled->m_prefill_compiled);
    OPENVINO_ASSERT(prefill);
    m_spatial_prefill_kv_pairs.resize(prefill->num_submodels());
    for (const auto& past : m_kvcache_past_names) {
        const auto present = std::regex_replace(past, std::regex(layer_names::past_key_values), "present");
        const auto& port = m_prefill_out_ports.at(present);
        const auto output = std::find(prefill->outputs().begin(), prefill->outputs().end(), port);
        OPENVINO_ASSERT(output != prefill->outputs().end());
        const auto idx = std::distance(prefill->outputs().begin(), output);
        const auto producer = prefill->m_outputs_to_submodels_outputs.at(idx).first;
        m_spatial_prefill_kv_pairs.at(producer).emplace_back(past, present);
    }
    m_use_spatial_prefill = true;
    LOG_INFO("Spatial prefill is enabled");
}

void ov::npuw::LLMInferRequest::update_layer_kvcache(const std::vector<KVPair>& pairs,
                                                     uint32_t start,
                                                     uint32_t length) {
    const auto& desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    for (const auto& pair : pairs) {
        auto dst = m_prefill_request->get_tensor(m_prefill_in_ports.at(pair.first));
        auto src = m_prefill_request->get_tensor(m_prefill_out_ports.at(pair.second));
        const auto dim =
            pair.second.find("value") != std::string::npos && desc.v_tensors_transposed_pre ? 3u : desc.dim;
        const auto src_len = static_cast<uint32_t>(src->get_shape()[dim]);
        OPENVINO_ASSERT(length <= src_len);
        auto src_slice = util::make_tensor_slice(src, dim, src_len - length, src_len);
        auto dst_slice = util::make_tensor_slice(dst, dim, start, start + length);
        util::copy_tensor_by_dim(src_slice, dst_slice, dim, dim);
    }
}

void ov::npuw::LLMInferRequest::infer_spatial_prefill(const PrefillChunkInputs& inputs) {
    auto just = std::dynamic_pointer_cast<JustInferRequest>(m_prefill_base_request);
    OPENVINO_ASSERT(just);
    auto& desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    const auto initial_stored = desc.num_stored_tokens;
    const auto chunk_size = static_cast<uint32_t>(m_npuw_llm_compiled_model->m_prefill_chunk_size);
    JustInferRequest::SpatialPrefillPlan plan;
    plan.max_chunks = desc.max_prompt_size / chunk_size;
    plan.chunk_size = chunk_size;
    if (!m_spatial_prefill_inputs_ready) {
        m_spatial_prefill_inputs.resize(plan.max_chunks);
        for (const auto& name : {m_input_ids_name,
                                 std::string(layer_names::attention_mask),
                                 std::string(layer_names::position_ids),
                                 std::string(layer_names::token_type_ids),
                                 std::string(layer_names::per_layer_inputs),
                                 std::string(layer_names::deepstack_visual_embeds)}) {
            const auto port = m_prefill_in_ports.find(name);
            if (port == m_prefill_in_ports.end()) {
                continue;
            }
            for (auto& chunk : m_spatial_prefill_inputs) {
                auto& tensor = chunk[port->second];
                if (!tensor) {
                    tensor = just->allocate_spatial_prefill_input(port->second);
                }
            }
        }
        m_spatial_prefill_inputs_ready = true;
    }
    struct Chunk {
        uint32_t start, length, history;
    };
    std::vector<Chunk> chunks;
    size_t visual_tokens_scattered = 0;
    auto remaining = inputs.input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM];
    auto mask = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
    try {
        while (remaining > 0) {
            const auto length = static_cast<uint32_t>(std::min<size_t>(remaining, chunk_size));
            chunks.push_back({desc.num_stored_tokens, length, desc.num_stored_tokens});
            m_llm_profile["1/prefill:3a.prepare_chunk"].record([&]() {
                prepare_prefill_chunk(inputs, length, visual_tokens_scattered);
                const auto& snapshot = m_spatial_prefill_inputs.at(plan.chunks.size());
                for (const auto& input : snapshot) {
                    m_prefill_request->get_tensor(input.first)->copy_to(input.second._ptr);
                }
                plan.chunks.push_back(snapshot);
            });
            if (remaining > length) {
                std::copy_n(mask->data<int64_t>() + mask->get_size() - length,
                            length,
                            mask->data<int64_t>() + desc.num_stored_tokens);
            }
            desc.num_stored_tokens += length;
            remaining -= length;
        }
    } catch (...) {
        desc.num_stored_tokens = initial_stored;
        throw;
    }
    const auto total = desc.num_stored_tokens;
    desc.num_stored_tokens = initial_stored;
    plan.before_chunk = [&](size_t c) {
        just->update_history_size(chunks[c].history);
    };
    plan.on_subgraph_chunk_done = [&](size_t idx, size_t c) {
        if (c + 1 < chunks.size()) {
            m_llm_profile["1/prefill:3d.update_kvcache"].record([&]() {
                update_layer_kvcache(m_spatial_prefill_kv_pairs.at(idx), chunks[c].start, chunks[c].length);
            });
        }
    };
    m_llm_profile["1/prefill:3b.infer"].record([&]() {
        just->infer_spatial_prefill(plan);
    });
    desc.num_stored_tokens = total;
    m_tokens_in_present_chunk = chunks.back().length;
    ++m_spatial_prefill_runs;
    LOG_DEBUG("Spatial prefill done: " << chunks.size() << " chunks");
}

void ov::npuw::LLMInferRequest::prepare_prefill_chunk(const PrefillChunkInputs& inputs,
                                                      uint32_t current_prompts_len,
                                                      size_t& visual_tokens_scattered) {
    const auto& input_ids = inputs.input_ids;
    const auto& attention_mask = inputs.attention_mask;
    const auto& position_ids = inputs.position_ids;
    const auto& token_type_ids = inputs.token_type_ids;
    const auto& per_layer_inputs = inputs.per_layer_inputs;
    const auto& visual_pos_masks = inputs.visual_pos_masks;
    const auto& deepstack_visual_embeds = inputs.deepstack_visual_embeds;
    // For LLM, model accepts 2d inputs_ids[BATCH, SEQ_LEN]
    // For VLM, model accepts 3d inputs_embeds[BATCH, SEQ_LEN, EMB_SIZE]
    const bool is_input_embeds = input_ids->get_shape().size() != 2;
    const auto input_ids_elem_size = input_ids->get_element_type().size();
    auto input_ids_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(m_input_ids_name));
    const auto chunk_prompt_len = m_npuw_llm_compiled_model->m_prefill_chunk_size;
    auto attn_mask_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;

    // Populate the attention mask for the present chunk
    // For the already processed tokens, they will be added into the attention mask after inference call
    size_t last_chunk_offset = attn_mask_in_tensor->get_size() - chunk_prompt_len;
    if (current_prompts_len < chunk_prompt_len) {
        // We will populate current_prompts_len on the right side of attention mask for the processing tokens
        // If the current prompt length is smaller than the chunk prompt length,
        // clear the last chunk of the attention mask to ensure non-relevant tokens are masked
        ov::npuw::util::fill_tensor<int64_t>(attn_mask_in_tensor, 0, last_chunk_offset);
    }
    std::copy_n(attention_mask->data<int64_t>() + kvcache_desc.num_stored_tokens,
                current_prompts_len,
                attn_mask_in_tensor->data<int64_t>() + attn_mask_in_tensor->get_size() - current_prompts_len);

    // Caller tensors hold only the delta during a continued prefill, so they are
    // indexed relative to the absolute base the continuation started at. The
    // base is zero for an ordinary prefill, keeping this the absolute position.
    auto current_prefill_bytes = current_prompts_len * input_ids_elem_size;
    auto prefilled_bytes = (kvcache_desc.num_stored_tokens - m_continued_prefill_base) * input_ids_elem_size;
    if (is_input_embeds) {
        current_prefill_bytes *= input_ids->get_shape().back();
        prefilled_bytes *= input_ids->get_shape().back();
    }
    ov::npuw::util::fill_tensor_bytes(input_ids_in_tensor, 0u);
    std::copy_n(reinterpret_cast<uint8_t*>(input_ids->data()) + prefilled_bytes,
                current_prefill_bytes,
                reinterpret_cast<uint8_t*>(input_ids_in_tensor->data()) + input_ids_in_tensor->get_byte_size() -
                    current_prefill_bytes);
    if (m_position_ids_present) {
        auto pos_ids_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::position_ids));
        // NB: Regular LLM uses 2D position_ids [BATCH, SEQ_LEN], Qwen2.5 VL/Omni, Qwen3.5 VL use 3D
        // position_ids [3, BATCH, SEQ_LEN] Copy postion ids with considering the 3D position_ids The caller
        // tensor is delta-relative during a continued prefill.
        auto last_dim = position_ids->get_shape().size() - 1;
        const uint32_t pos_src_offset = kvcache_desc.num_stored_tokens - m_continued_prefill_base;
        auto actual_position_ids_slice = util::make_tensor_slice(position_ids,
                                                                 static_cast<uint32_t>(last_dim),
                                                                 pos_src_offset,
                                                                 pos_src_offset + current_prompts_len);
        auto pos_ids_slice = util::make_tensor_slice(pos_ids_in_tensor,
                                                     static_cast<uint32_t>(last_dim),
                                                     static_cast<uint32_t>(chunk_prompt_len - current_prompts_len),
                                                     static_cast<uint32_t>(chunk_prompt_len));
        // Copy with proper stride handling
        NPUW_ASSERT(pos_ids_slice._ptr &&
                    "null slice of position IDs tensor — source tensor may be uninitialized or have wrong shape");
        actual_position_ids_slice->copy_to(pos_ids_slice._ptr);
    }
    const auto deepstack_it = m_prefill_in_ports.find(layer_names::deepstack_visual_embeds);
    // DeepStack (Qwen3-VL): scatter only the visual tokens that fall into the current
    // chunk. The chunk's visual_pos_masks slice gives their chunk-local positions, and
    // the deepstack rows for those tokens follow the visual tokens of earlier chunks.
    if (deepstack_it != m_prefill_in_ports.end()) {
        OPENVINO_ASSERT(deepstack_visual_embeds && visual_pos_masks,
                        "deepstack_visual_embeds and visual_pos_masks must be provided for DeepStack VLM prefill.");
        auto deepstack_local = m_prefill_request->get_tensor(deepstack_it->second);
        const auto seq_dim = static_cast<uint32_t>(visual_pos_masks->get_shape().size() - 1);
        auto chunk_mask = util::make_tensor_slice(visual_pos_masks,
                                                  seq_dim,
                                                  kvcache_desc.num_stored_tokens,
                                                  kvcache_desc.num_stored_tokens + current_prompts_len);
        visual_tokens_scattered += scatter_deepstack_visual_embeds(deepstack_visual_embeds,
                                                                   chunk_mask._ptr,
                                                                   deepstack_local,
                                                                   visual_tokens_scattered);
    }
    if (m_eagle3_ext.is_eagle3_model()) {
        m_eagle3_ext.prepare_inputs_for_chunk(m_prefill_request,
                                              m_prefill_in_ports,
                                              kvcache_desc.num_stored_tokens,
                                              current_prompts_len);
    }
    // Update history size for dynamic context:
    // dynamic attention selector needs history size to determin the past KV shape and attention mask shape
    // The base request is absent when a test factory builds plain sub-requests.
    if (m_prefill_base_request) {
        m_prefill_base_request->update_history_size(kvcache_desc.num_stored_tokens);
    }
    // Gemma4 E2B/E4B: copy the current chunk of per_layer_inputs right-aligned on seq_len dim.
    // Source shape: [1, input_prompt_len, num_layers, proj_dim]
    // Dest shape:   [1, chunk_prompt_len, num_layers, proj_dim] (static)
    if (per_layer_inputs) {
        auto dst = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::per_layer_inputs));
        util::copy_per_layer_inputs_chunk_to_right(per_layer_inputs,
                                                   dst,
                                                   kvcache_desc.num_stored_tokens - m_continued_prefill_base,
                                                   current_prompts_len);
    }
    // Gemma4-26B-A4B MoE: token_type_ids is [BATCH, SEQ_LEN].
    // clear the tail window only for last chunk, then right-align current tokens.
    if (m_prefill_in_ports.count(layer_names::token_type_ids)) {
        OPENVINO_ASSERT(token_type_ids,
                        "token_type_ids input is provided, but the prefill model does not have a token_type_ids port.");
        auto tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::token_type_ids));
        const auto total_len = tensor->get_size();
        if (current_prompts_len < chunk_prompt_len) {
            // Skip clear for full chunks since copy_n overwrites the whole window.
            std::fill_n(tensor->data<int64_t>() + total_len - chunk_prompt_len, chunk_prompt_len, int64_t{0});
        }
        std::copy_n(token_type_ids->data<int64_t>() + kvcache_desc.num_stored_tokens,
                    current_prompts_len,
                    tensor->data<int64_t>() + total_len - current_prompts_len);
    }
    // Fill the SWA attention mask for this chunk (prefill's past-KV buffer is not a ring).
    m_swa_cache->fill_attention_masks(m_prefill_request, m_prefill_in_ports, current_prompts_len, false);
    // Prepare KV blocks or bind memory for this chunk via strategy.
    m_kvcache_strategy->on_prefill_chunk_begin(current_prompts_len);
}

void ov::npuw::LLMInferRequest::infer_chunked_prefill(ov::SoPtr<ov::ITensor> input_ids,
                                                      ov::SoPtr<ov::ITensor> attention_mask,
                                                      ov::SoPtr<ov::ITensor> position_ids,
                                                      ov::SoPtr<ov::ITensor> token_type_ids,
                                                      ov::SoPtr<ov::ITensor> per_layer_inputs,
                                                      ov::SoPtr<ov::ITensor> visual_pos_masks,
                                                      ov::SoPtr<ov::ITensor> deepstack_visual_embeds) {
    LOG_DEBUG("Calling chunked inference for prefill model.");
    LOG_BLOCK();

    const PrefillChunkInputs inputs{input_ids,
                                    attention_mask,
                                    position_ids,
                                    token_type_ids,
                                    per_layer_inputs,
                                    visual_pos_masks,
                                    deepstack_visual_embeds};
    if (m_use_spatial_prefill && m_continued_prefill_base == 0) {
        infer_spatial_prefill(inputs);
        return;
    }
    if (m_use_spatial_prefill && !m_spatial_prefill_continuation_warned) {
        LOG_WARN("Spatial prefill falls back to chunk-major: continued prefill");
        m_spatial_prefill_continuation_warned = true;
    }

    const auto input_prompt_len = input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM];

    const uint64_t chunk_prompt_len = m_npuw_llm_compiled_model->m_prefill_chunk_size;

    // DeepStack (Qwen3-VL): the deepstack injection is scattered per chunk inside the loop
    // below, the same way attention_mask / input_ids are sliced for the current chunk.
    const auto deepstack_it = m_prefill_in_ports.find(layer_names::deepstack_visual_embeds);
    const bool has_deepstack = deepstack_it != m_prefill_in_ports.end();
    if (has_deepstack) {
        OPENVINO_ASSERT(deepstack_visual_embeds && visual_pos_masks,
                        "deepstack_visual_embeds and visual_pos_masks must be provided for DeepStack VLM prefill.");
    }

    auto attn_mask_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
    const auto token_type_ids_it = m_prefill_in_ports.find(layer_names::token_type_ids);
    const bool has_token_type_ids = token_type_ids_it != m_prefill_in_ports.end();
    if (has_token_type_ids) {
        OPENVINO_ASSERT(token_type_ids,
                        "token_type_ids input is provided, but the prefill model does not have a token_type_ids port.");
    }

    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;

    uint64_t remaining_prompts = input_prompt_len;

    auto* prefix_caching_helper = get_prefix_caching_helper(position_ids);
    const bool enable_prefix_caching = prefix_caching_helper != nullptr;
    PrefixCacheRestorationContext cache_context;
    if (enable_prefix_caching) {
        // Prepare and restore prefix cache using helper
        cache_context = prefix_caching_helper->prepare_and_restore(input_ids, input_prompt_len);
        remaining_prompts = cache_context.remaining_prompts;
    }

    // DeepStack rows are consumed in visual-token order across chunks; track how many have
    // already been scattered so each chunk continues where the previous one left off.
    size_t visual_tokens_scattered =
        has_deepstack ? count_visual_tokens_before(visual_pos_masks, kvcache_desc.num_stored_tokens) : 0u;

    const uint32_t start_offset = kvcache_desc.max_prompt_size - static_cast<uint32_t>(remaining_prompts);
    const uint32_t other_outs_accum_base = kvcache_desc.num_stored_tokens;
    if (other_outs_accum_base == 0 && start_offset > 0) {
        // Fresh prefill: zero the unwritten left-padding rows so stale data from a
        // previous, longer prompt isn't exposed.
        for (auto&& [port, dim] : m_prefill_other_outs_seqdims) {
            auto pad_slice =
                util::make_tensor_slice(m_prefill_other_outs_accum[port], static_cast<uint32_t>(dim), 0, start_offset);
            util::fill_tensor_bytes(pad_slice, 0u);
        }
    }
    while (remaining_prompts > 0) {
        // NB: input_ids can be either fp32(VLM) or i64(LLM)
        // The last chunk may not be completely filled if the actual length of the prompts is not evenly divisible by
        // the chunk size
        auto current_prompts_len = std::min(remaining_prompts, chunk_prompt_len);

        m_llm_profile["1/prefill:3a.prepare_chunk"].record([&]() {
            // Handle first chunk with prefix caching: populate attention mask for restored cache
            if (enable_prefix_caching && cache_context.restore_prefix_cache) {
                prefix_caching_helper->populate_attention_mask_for_restored_cache(attention_mask,
                                                                                  attn_mask_in_tensor,
                                                                                  kvcache_desc.num_stored_tokens);
                cache_context.restore_prefix_cache = false;
            }

            prepare_prefill_chunk(inputs, static_cast<uint32_t>(current_prompts_len), visual_tokens_scattered);
        });

        m_llm_profile["1/prefill:3b.infer"].record([&]() {
            m_prefill_request->infer();
        });

        m_llm_profile["1/prefill:3c.post_chunk"].record([&]() {
            accumulate_other_chunked_outputs(start_offset,
                                             static_cast<uint32_t>(current_prompts_len),
                                             kvcache_desc.num_stored_tokens - other_outs_accum_base,
                                             static_cast<uint32_t>(kvcache_desc.max_prompt_size));

            if (enable_prefix_caching) {
                prefix_caching_helper->store_computed_blocks(current_prompts_len,
                                                             cache_context.prompt_hashes,
                                                             cache_context.token_idx);
            }
        });

        const bool is_last_chunk = (remaining_prompts - current_prompts_len) <= 0;
        remaining_prompts -= current_prompts_len;
        kvcache_desc.num_stored_tokens += static_cast<uint32_t>(current_prompts_len);

        m_llm_profile["1/prefill:3d.update_kvcache"].record([&]() {
            // Finalise KV state after inference via strategy.
            m_kvcache_strategy->on_prefill_chunk_done(static_cast<uint32_t>(current_prompts_len), is_last_chunk);
            // Do not copy last computed chunk and preserve it in present k/v layer.
            if (!is_last_chunk) {
                // Attention mask and lincache update for intermediate chunks.
                copy_lincache(m_prefill_request, m_prefill_request, m_prefill_out_ports, m_prefill_in_ports);
                m_swa_cache->update_prefill(static_cast<uint32_t>(current_prompts_len));

                std::copy_n(
                    attn_mask_in_tensor->data<int64_t>() + attn_mask_in_tensor->get_size() - current_prompts_len,
                    current_prompts_len,
                    attn_mask_in_tensor->data<int64_t>() + kvcache_desc.num_stored_tokens - current_prompts_len);
            }
        });

        if (is_last_chunk) {
            LOG_DEBUG("All prompts have been prefilled in chunks");
            m_tokens_in_present_chunk = current_prompts_len;
            break;
        }
    }

    LOG_DEBUG("Done.");

    if (enable_prefix_caching) {
        prefix_caching_helper->print_cache_status();
    }
}

void ov::npuw::LLMInferRequest::infer_whole_prefill(ov::SoPtr<ov::ITensor> input_ids,
                                                    ov::SoPtr<ov::ITensor> attention_mask,
                                                    ov::SoPtr<ov::ITensor> position_ids,
                                                    ov::SoPtr<ov::ITensor> token_type_ids,
                                                    ov::SoPtr<ov::ITensor> per_layer_inputs,
                                                    ov::SoPtr<ov::ITensor> visual_pos_masks,
                                                    ov::SoPtr<ov::ITensor> deepstack_visual_embeds) {
    LOG_DEBUG("Calling inference for prefill model in a single launch.");
    LOG_BLOCK();

    m_llm_profile["1/prefill:3a.prepare"].record([&]() {
        // NB: padded_input can be either fp32(VLM) or i64(LLM)
        auto padded_input = m_prefill_request->get_tensor(m_prefill_in_ports.at(m_input_ids_name));
        std::copy_n(reinterpret_cast<uint8_t*>(input_ids->data()),
                    input_ids->get_byte_size(),
                    reinterpret_cast<uint8_t*>(padded_input->data()) + padded_input->get_byte_size() -
                        input_ids->get_byte_size());

        auto padded_attention_mask = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
        if (m_npuw_llm_compiled_model->m_attention_mask_is_4d_float) {
            stage_additive_attention_mask_for_prefill(attention_mask,
                                                      padded_attention_mask,
                                                      input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM]);
        } else {
            std::copy_n(attention_mask->data<int64_t>(),
                        attention_mask->get_size(),
                        padded_attention_mask->data<int64_t>() + padded_attention_mask->get_size() -
                            attention_mask->get_size());
        }

        if (token_type_ids) {
            auto padded_token_type_ids =
                m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::token_type_ids));

            std::fill_n(reinterpret_cast<uint8_t*>(padded_token_type_ids->data()), token_type_ids->get_byte_size(), 0);
            util::copy_to_right(token_type_ids, padded_token_type_ids);
        }

        if (m_position_ids_present) {
            auto padded_position_ids = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::position_ids));
            ov::npuw::util::pad_position_ids(padded_position_ids, position_ids);
        }

        if (const auto deepstack_it = m_prefill_in_ports.find(layer_names::deepstack_visual_embeds);
            deepstack_it != m_prefill_in_ports.end()) {
            OPENVINO_ASSERT(deepstack_visual_embeds && visual_pos_masks,
                            "deepstack_visual_embeds and visual_pos_masks must be provided for DeepStack VLM prefill.");
            auto deepstack_local = m_prefill_request->get_tensor(deepstack_it->second);
            scatter_deepstack_visual_embeds(deepstack_visual_embeds, visual_pos_masks, deepstack_local);
        }

        if (m_eagle3_ext.is_eagle3_model()) {
            m_eagle3_ext.prepare_inputs(m_prefill_request, m_prefill_in_ports);
        }

        // Gemma4: pass per_layer_inputs from external inputs into the prefill sub-request.
        // Shape is [1, seq_len, num_layers, proj_dim]; copy right-aligned on the seq_len dim.
        if (per_layer_inputs) {
            auto dst = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::per_layer_inputs));
            ov::npuw::util::copy_to_right(per_layer_inputs, dst);
        }

        m_swa_cache->fill_attention_masks(
            m_prefill_request,
            m_prefill_in_ports,
            static_cast<uint32_t>(input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM]),
            /*use_circular_layout=*/false);
    });

    m_llm_profile["1/prefill:3b.infer"].record([&]() {
        m_prefill_request->infer();
    });

    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    kvcache_desc.num_stored_tokens += static_cast<uint32_t>(input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM]);

    LOG_DEBUG("Done");
}

void ov::npuw::LLMInferRequest::sync_longrope_mode(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                                                   const PortsMap& in_ports,
                                                   const ov::SoPtr<ov::ITensor>& position_ids,
                                                   uint32_t num_cached_tokens) {
    const bool is_long = process_longrope_tables(request,
                                                 in_ports,
                                                 m_npuw_llm_compiled_model->m_longrope_tables,
                                                 position_ids,
                                                 m_npuw_llm_compiled_model->m_longrope_context_limit);
    if (is_long == m_longrope_long_mode) {
        return;
    }

    if (num_cached_tokens > 0u && m_npuw_llm_compiled_model->m_longrope_tables.has_long) {
        // The KV layouts this rewrite cannot turn are rejected when the model is
        // compiled (see LLMCompiledModel), so a crossing that gets this far has to
        // succeed for every live key: the strategy throws rather than leave the cache
        // half-turned, and m_longrope_long_mode below is only reached once it did not.
        m_llm_profile["longrope:rerotate_kv"].record([&]() {
            m_kvcache_strategy->rerotate_longrope_keys(request, in_ports, num_cached_tokens, is_long);
        });
    }

    // Only now do the cached keys really belong to this mode.
    m_longrope_long_mode = is_long;
}

void ov::npuw::LLMInferRequest::infer_prefill(ov::SoPtr<ov::ITensor> input_ids,
                                              ov::SoPtr<ov::ITensor> attention_mask,
                                              ov::SoPtr<ov::ITensor> position_ids,
                                              ov::SoPtr<ov::ITensor> token_type_ids,
                                              ov::SoPtr<ov::ITensor> per_layer_inputs,
                                              ov::SoPtr<ov::ITensor> visual_pos_masks,
                                              ov::SoPtr<ov::ITensor> deepstack_visual_embeds) {
    LOG_DEBUG("Calling inference for prefill model...");
    LOG_BLOCK();

    const auto prompt_length = input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM];
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    // In continuation mode the caller tensors hold only the delta; the combined
    // keep plus delta budget is validated by prepare_for_continued_prefill().
    if (m_continued_prefill_base == 0u && prompt_length > kvcache_desc.max_prompt_size) {
        OPENVINO_THROW("Input prompt is longer than configured \"NPUW_LLM_MAX_PROMPT_LEN\": ",
                       kvcache_desc.max_prompt_size,
                       ".\nPlease either setup bigger "
                       "\"NPUW_LLM_MAX_PROMPT_LEN\" or shorten the prompt.");
    }

    m_llm_profile["1/prefill:1.prepare_for_new_conversation"].record([&]() {
        if (m_continued_prefill_base > 0u) {
            prepare_for_continued_prefill(m_continued_prefill_base, input_ids, attention_mask, position_ids);
        } else {
            prepare_for_new_conversation(prompt_length);
        }
    });

    // One mode decision for the whole logical prompt - chunked prefill reuses it, as
    // the in-graph Select did when it was fed from these same position_ids. A fresh
    // conversation starts with a zeroed cache, so only a continued prefill can carry
    // keys rotated under the other mode into this call.
    sync_longrope_mode(m_prefill_request, m_prefill_in_ports, position_ids, m_continued_prefill_base);

    m_llm_profile["1/prefill:2.apply_lora"].record([&]() {
        apply_lora();
    });

    const bool use_chunk_prefill = m_npuw_llm_compiled_model->m_use_chunk_prefill;
    m_llm_profile["1/prefill:3.infer"].record([&]() {
        if (use_chunk_prefill) {
            infer_chunked_prefill(input_ids,
                                  attention_mask,
                                  position_ids,
                                  token_type_ids,
                                  per_layer_inputs,
                                  visual_pos_masks,
                                  deepstack_visual_embeds);
        } else {
            infer_whole_prefill(input_ids,
                                attention_mask,
                                position_ids,
                                token_type_ids,
                                per_layer_inputs,
                                visual_pos_masks,
                                deepstack_visual_embeds);
        }
    });

    m_llm_profile["1/prefill:4.lm_head"].record([&]() {
        if (m_lm_head_request) {
            LOG_DEBUG("Calling inference for LM head model.");
            m_lm_head_request->infer();
            m_logits = m_lm_head_request->get_tensor(m_lm_head_logits_port);
        } else {
            m_logits = m_prefill_request->get_tensor(m_prefill_out_ports.at(layer_names::logits));
        }

        for (auto&& [name, port] : m_prefill_out_ports) {
            if (name == layer_names::logits) {
                continue;
            }
            if (!m_prefill_other_outs_accum.empty() &&
                m_prefill_other_outs_accum.find(port) != m_prefill_other_outs_accum.end()) {
                m_other_outputs[name] = m_prefill_other_outs_accum[port];
            } else {
                m_other_outputs[name] = m_prefill_request->get_tensor(port);
            }
        }
    });

    m_generate_initialized = false;

    LOG_DEBUG("Done");
}

void ov::npuw::LLMInferRequest::validate_continued_position_ids(const ov::SoPtr<ov::ITensor>& position_ids,
                                                                uint32_t keep,
                                                                uint32_t delta_len) const {
    // A continued prefill is validated from the whole position id sequence, never from
    // a single scalar equality, which would become a second routing heuristic.
    OPENVINO_ASSERT(position_ids->get_shape().size() == 2u,
                    "Continued prefill: 3-D position ids cannot be validated as a linear sequence.");
    const auto* data = position_ids->data<int64_t>();
    const size_t count = position_ids->get_size();
    // A length mismatch must be a preflight rejection: it would otherwise only
    // surface inside the chunk loop, after the repack mutated the cache.
    OPENVINO_ASSERT(count == delta_len,
                    "Continued prefill: position ids must cover exactly the delta. Expected ",
                    delta_len,
                    " entries, got ",
                    count,
                    ".");
    const int64_t expected_start = m_first_position_id + static_cast<int64_t>(keep);
    OPENVINO_ASSERT(data[0] == expected_start,
                    "Continued prefill: position ids must start at the granted keep. Expected ",
                    expected_start,
                    ", got ",
                    data[0],
                    ".");
    for (size_t i = 1; i < count; ++i) {
        OPENVINO_ASSERT(data[i] == expected_start + static_cast<int64_t>(i),
                        "Continued prefill: position ids must be contiguous and strictly increasing.");
    }
}

void ov::npuw::LLMInferRequest::prepare_for_continued_prefill(uint32_t keep,
                                                              ov::SoPtr<ov::ITensor> input_ids,
                                                              ov::SoPtr<ov::ITensor> attention_mask,
                                                              ov::SoPtr<ov::ITensor> position_ids) {
    LOG_DEBUG("Continuing the conversation, keep=" << keep);

    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    const uint32_t delta_len = static_cast<uint32_t>(input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM]);

    // Validation first. Nothing here touches live tensors, bindings or counters,
    // and the command stays pending on failure, so a corrected retry may still
    // succeed.
    OPENVINO_ASSERT(m_npuw_llm_compiled_model->m_use_chunk_prefill, "Continued prefill requires chunked prefill.");
    OPENVINO_ASSERT(input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM] == delta_len,
                    "Continued prefill: the delta length does not fit the 32-bit token counters.");
    OPENVINO_ASSERT(delta_len >= 1u, "Continued prefill: the delta must not be empty.");
    const uint64_t total = static_cast<uint64_t>(keep) + delta_len;
    OPENVINO_ASSERT(total <= kvcache_desc.max_prompt_size,
                    "Continued prefill: keep (",
                    keep,
                    ") plus delta (",
                    delta_len,
                    ") exceeds NPUW_LLM_MAX_PROMPT_LEN (",
                    kvcache_desc.max_prompt_size,
                    ").");
    OPENVINO_ASSERT(attention_mask->get_size() == total,
                    "Continued prefill: attention mask must cover the whole history. Expected ",
                    total,
                    " entries, got ",
                    attention_mask->get_size(),
                    ".");
    validate_continued_position_ids(position_ids, keep, delta_len);

    // The strategy validates its own preconditions before moving any byte, so
    // mutation starts inside this call. An exception past that leaves the cache
    // in an unspecified state with the command still pending; the caller
    // recovers with reset() and the full history, the same recovery every
    // failing inference requires.
    m_kvcache_strategy->continue_prefill(keep, delta_len);

    // Zero only the prefill staging tensors. The KV state, the strategy and the
    // lincache are deliberately left alone, unlike prepare_for_new_conversation.
    zero_prefill_staging();

    // Restore the preserved prefix attention mask. Nothing else populates the first
    // keep positions before the first continued chunk, and without them the new tokens
    // could not attend to the preserved conversation at all.
    auto attn_mask_in_tensor = m_prefill_request->get_tensor(m_prefill_in_ports.at(layer_names::attention_mask));
    std::copy_n(attention_mask->data<int64_t>(), keep, attn_mask_in_tensor->data<int64_t>());

    m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens = keep;

    // Select the generate variant for the full logical prompt, matching what a fresh
    // full-history run of the same conversation would have chosen.
    bind_generate_variant(static_cast<int64_t>(total));
}

void ov::npuw::LLMInferRequest::infer_generate(ov::SoPtr<ov::ITensor> input_ids,
                                               ov::SoPtr<ov::ITensor> attention_mask,
                                               ov::SoPtr<ov::ITensor> position_ids,
                                               ov::SoPtr<ov::ITensor> per_layer_inputs) {
    LOG_DEBUG("Calling inference for generate model...");
    LOG_BLOCK();
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    uint32_t input_tokens_len = static_cast<uint32_t>(input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM]);
    if (input_tokens_len > kvcache_desc.max_generation_token_len) {
        OPENVINO_THROW("Input prompt length is greater than output \"NPUW_LLM_MAX_GENERATION_TOKEN_LEN\": ",
                       kvcache_desc.max_generation_token_len,
                       ".\nPlease adjust it.");
    }

    // Lazy variant switch: if the previous step exhausted the active variant's capacity,
    // switch now before preparing inputs for this step. Guarded by m_generate_initialized
    // because on the first step KV data is still in the prefill model and hasn't been
    // copied to the generate model yet by on_generate_kv_init().
    if (m_generate_initialized && kvcache_desc.num_stored_tokens >= get_current_variant_capacity()) {
        if (!try_switch_to_larger_variant()) {
            OPENVINO_THROW("KV-Cache is full: num_stored_tokens=",
                           kvcache_desc.num_stored_tokens,
                           " capacity=",
                           get_current_variant_capacity());
        }
    }

    // Eagle3: Check for sampling result from external pipeline via VariableState
    if (m_eagle3_ext.is_eagle3_model() && m_generate_initialized) {
        m_eagle3_ext.process_sampling_result_from_state(m_kvcache_request,
                                                        m_kvcache_in_ports,
                                                        kvcache_desc.num_stored_tokens,
                                                        kvcache_desc.v_tensors_transposed_gen,
                                                        kvcache_desc.dim);
    }

    m_llm_profile["N/generate:1.prepare"].record([&]() {
        if (!m_generate_initialized) {
            LOG_DEBUG("Copy kv-cache from prefill to generate model.");
            if (kvcache_desc.num_stored_tokens > 0) {
                m_kvcache_strategy->on_generate_kv_init();
                copy_lincache(m_prefill_request, m_kvcache_request, m_prefill_out_ports, m_kvcache_in_ports);
                m_swa_cache->copy_prefill_to_generate();
            }

            LOG_DEBUG("Prepare inputs.");
            namespace uu = ov::npuw::util;
            uu::fill_tensor_bytes(m_kvcache_request->get_tensor(m_kvcache_in_ports.at(m_input_ids_name)), 0u);
            auto generate_attention_mask =
                m_kvcache_request->get_tensor(m_kvcache_in_ports.at(layer_names::attention_mask));
            if (m_npuw_llm_compiled_model->m_attention_mask_is_4d_float) {
                fill_additive_attention_mask(generate_attention_mask);
            } else {
                uu::fill_tensor<int64_t>(generate_attention_mask, 0);
            }
            if (m_position_ids_present) {
                uu::fill_tensor<int64_t>(
                    m_kvcache_request->get_tensor(m_kvcache_in_ports.at(layer_names::position_ids)),
                    0);
            }

            m_generate_initialized = true;
        }

        // NB: KV-cache is full, further generation is impossible
        if (kvcache_desc.num_stored_tokens + input_tokens_len > kvcache_desc.total_size) {
            OPENVINO_THROW("KV-Cache is full.");
        }

        if (const auto deepstack_it = m_kvcache_in_ports.find(layer_names::deepstack_visual_embeds);
            deepstack_it != m_kvcache_in_ports.end()) {
            auto deepstack_local = m_kvcache_request->get_tensor(deepstack_it->second);
            // No visual tokens are generated during the generate stage
            std::fill_n(reinterpret_cast<uint8_t*>(deepstack_local->data()), deepstack_local->get_byte_size(), 0);
        }
        // The generate model's past-key inputs already hold the whole conversation at
        // this point, so a crossing of the context limit is repaired here rather than
        // leaving the cache rotated with coefficients this step no longer uses.
        sync_longrope_mode(m_kvcache_request, m_kvcache_in_ports, position_ids, kvcache_desc.num_stored_tokens);
        // FIXME: these tensors should be shared between the parent & child models
        // NB: input_ids can be either fp32(VLM) or i64(LLM)
        auto kv_input_ids = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(m_input_ids_name));
        // NOTE: As `input_tokens_len` can be less than the value of `max_generation_token_len`, which
        //       input layers of generation model are resized to, then we need to put
        //       `input_tokens_len` prompt to the right of `max_generation_token_len`-sized tensors.
        //       Attention mask should rule out all left unusable space.
        std::copy_n(reinterpret_cast<uint8_t*>(input_ids->data()),
                    input_ids->get_byte_size(),
                    reinterpret_cast<uint8_t*>(kv_input_ids->data()) + kv_input_ids->get_byte_size() -
                        input_ids->get_byte_size());

        // NOTE: Attention mask pattern for generate model requires the set of "1"
        //       units of length of the current prompt on the right (for present
        //       kv layers) and the set of "1" units of number of previously calculated
        //       tokens on the left (for past kv layers).
        auto kv_attn_mask = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(layer_names::attention_mask));
        if (m_npuw_llm_compiled_model->m_attention_mask_is_4d_float) {
            stage_additive_attention_mask_for_generate(attention_mask,
                                                       kv_attn_mask,
                                                       kvcache_desc.num_stored_tokens,
                                                       input_tokens_len,
                                                       kvcache_desc.max_generation_token_len);
        } else {
            stage_binary_attention_mask_for_generate(attention_mask,
                                                     kv_attn_mask,
                                                     kvcache_desc.num_stored_tokens,
                                                     input_tokens_len,
                                                     kvcache_desc.max_generation_token_len);
        }

        if (m_position_ids_present) {
            auto kv_pos_ids = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(layer_names::position_ids));
            ov::npuw::util::pad_position_ids(kv_pos_ids, position_ids);
        }

        if (m_eagle3_ext.is_eagle3_model()) {
            m_eagle3_ext.prepare_inputs(m_kvcache_request, m_kvcache_in_ports);
        }

        // Gemma4: pass per_layer_inputs from external inputs into the generate sub-request.
        // Shape is [1, 1, num_layers, proj_dim] during generate; copy right-aligned on seq_len dim.
        if (per_layer_inputs) {
            auto dst = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(layer_names::per_layer_inputs));
            ov::npuw::util::copy_to_right(per_layer_inputs, dst);
        }

        m_swa_cache->fill_attention_masks(m_kvcache_request,
                                          m_kvcache_in_ports,
                                          input_tokens_len,
                                          /*use_circular_layout=*/true);
    });

    m_llm_profile["N/generate:2.infer"].record([&]() {
        m_kvcache_request->infer();
    });
    kvcache_desc.num_stored_tokens += input_tokens_len;

    // Shared post-infer KV cache update for both lm_head and non-lm_head paths.
    auto do_update_kvcache = [&]() {
        m_llm_profile["N/generate:3.update_kvcache"].record([&]() {
            if (kvcache_desc.num_stored_tokens < kvcache_desc.total_size) {
                m_kvcache_strategy->on_generate_step_done(input_tokens_len);
                m_swa_cache->update_generate(input_tokens_len);
            }
        });
    };

    if (m_lm_head_request) {
        LOG_DEBUG("Calling inference for LM head model asynchronously");
        m_lm_head_request->start_async();
        do_update_kvcache();
        m_llm_profile["N/generate:4.copy_lincache"].record([&]() {
            copy_lincache(m_kvcache_request, m_kvcache_request, m_kvcache_out_ports, m_kvcache_in_ports);
        });
        m_llm_profile["N/generate:5.lm_head"].record([&]() {
            m_lm_head_request->wait();
            LOG_DEBUG("Calling inference for LM head model -- done.");

            m_logits = m_lm_head_request->get_tensor(m_lm_head_logits_port);
        });
    } else {
        do_update_kvcache();
        m_llm_profile["N/generate:4.copy_lincache"].record([&]() {
            copy_lincache(m_kvcache_request, m_kvcache_request, m_kvcache_out_ports, m_kvcache_in_ports);
        });

        m_logits = m_kvcache_request->get_tensor(m_kvcache_out_ports.at(layer_names::logits));
    }

    for (auto&& [name, port] : m_kvcache_out_ports) {
        if (name == layer_names::logits) {
            continue;
        }
        m_other_outputs[name] = m_kvcache_request->get_tensor(port);
    }

    LOG_DEBUG("Done");
}

void ov::npuw::LLMInferRequest::infer() {
    const auto& inputs = get_inputs();

    auto input_ids = get_tensor(ov::npuw::util::find_port_by_name(inputs, m_input_ids_name).value());
    auto attention_mask = get_tensor(ov::npuw::util::find_port_by_name(inputs, layer_names::attention_mask).value());

    auto position_ids = ov::npuw::util::TensorPtr();
    auto position_ids_opt = ov::npuw::util::find_port_by_name(inputs, layer_names::position_ids);
    if (position_ids_opt.has_value()) {
        position_ids = get_tensor(position_ids_opt.value());
    } else {
        // Sync num_stored_tokens before infer with external updates
        auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
        auto externally_set_num_stored_tokens = m_stored_tokens_state->get_num_stored_tokens();
        if (externally_set_num_stored_tokens > kvcache_desc.total_size) {
            OPENVINO_THROW("Number of updated stored tokens in KV-Cache is greater than total KV-Cache size.");
        }
        if (externally_set_num_stored_tokens < 0) {
            OPENVINO_THROW("Number of updated stored tokens is negative!");
        }
        if (externally_set_num_stored_tokens == 0) {
            m_first_run = true;
        }
        kvcache_desc.num_stored_tokens = static_cast<uint32_t>(externally_set_num_stored_tokens);

        // FIXME: ov::SoPtr<ov::ITensor>?
        position_ids =
            ov::make_tensor(ov::element::i64, ov::Shape{input_ids->get_shape()[0], input_ids->get_shape()[1]});
        std::iota(position_ids->data<int64_t>(),
                  position_ids->data<int64_t>() + position_ids->get_size(),
                  kvcache_desc.num_stored_tokens);
    }

    auto token_type_ids = ov::npuw::util::TensorPtr();
    if (auto type_ids_port = ov::npuw::util::find_port_by_name(inputs, layer_names::token_type_ids);
        type_ids_port.has_value()) {
        token_type_ids = get_tensor(type_ids_port.value());
    }

    auto visual_pos_masks = ov::npuw::util::TensorPtr();
    if (auto port = ov::npuw::util::find_port_by_name(inputs, layer_names::visual_pos_masks); port.has_value()) {
        visual_pos_masks = get_tensor(port.value());
    }

    auto deepstack_visual_embeds = ov::npuw::util::TensorPtr();
    if (auto port = ov::npuw::util::find_port_by_name(inputs, layer_names::deepstack_visual_embeds); port.has_value()) {
        deepstack_visual_embeds = get_tensor(port.value());
    }

    // Gemma4: Extract per_layer_inputs if present
    auto per_layer_inputs = ov::npuw::util::TensorPtr();
    if (auto per_layer_port = ov::npuw::util::find_port_by_name(inputs, layer_names::per_layer_inputs);
        per_layer_port.has_value()) {
        per_layer_inputs = get_tensor(per_layer_port.value());
    }

    // NB: For VLM, the "inputs_embeds" contains float values (embeddings)
    OPENVINO_ASSERT(ov::element::f32 == input_ids->get_element_type() ||
                    ov::element::i64 == input_ids->get_element_type());
    if (m_npuw_llm_compiled_model->m_attention_mask_is_4d_float) {
        OPENVINO_ASSERT(attention_mask->get_element_type().is_real(),
                        "4D additive attention_mask must use a floating-point element type.");
        OPENVINO_ASSERT(attention_mask->get_shape().size() == 4u, "4D additive attention_mask must be rank 4.");
    } else {
        OPENVINO_ASSERT(ov::element::i64 == attention_mask->get_element_type());
    }
    OPENVINO_ASSERT(ov::element::i64 == position_ids->get_element_type());

    // Eagle3: Store Eagle3 specific inputs with pre-validation
    if (m_eagle3_ext.is_eagle3_model()) {
        m_eagle3_ext.store_user_inputs(*this, inputs);
    }

    if (m_first_run) {
        // Most of the models have position_ids->data<int64_t>()[0] == 0 for the first infer
        // But gemma3 has it == 1
        // We need to store original first position id in order to distinguish between prefill and generate stage
        // While in most of the cases we need to do prefill only once, it is not true for chat mode
        // where we need to do prefill on each user input.
        m_first_position_id = position_ids->data<int64_t>()[0];
        m_first_run = false;
    }

    // Continuous prefill routing comes first. A granted keep is an explicit command, so
    // it must never be re-derived from position ids. A delta continuation starts at
    // exactly the cache end, which the legacy heuristic below would misroute to the
    // generate path with a speculative-decoding trim. The delta base doubles as the
    // continuation flag for infer_prefill and must not survive a failed turn, so it
    // is assigned on every inference.
    const auto continuation_cmd = m_continuation.pending();
    m_continued_prefill_base = continuation_cmd.value_or(0u);

    bool run_prefill = m_continued_prefill_base > 0u;
    if (!run_prefill && continuation_cmd.has_value()) {
        // A pending reset accepts only a complete prompt at cache position zero. A
        // mismatch raises and the reset stays pending, so no ordinary inference can
        // run until the caller supplies the required full prompt.
        const auto prompt_len = input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM];
        OPENVINO_ASSERT(attention_mask->get_size() == prompt_len,
                        "Continuous prefill reset: the attention mask must cover exactly the full "
                        "prompt. Expected ",
                        prompt_len,
                        " entries, got ",
                        attention_mask->get_size(),
                        ".");
        OPENVINO_ASSERT(position_ids->data<int64_t>()[0] == m_first_position_id,
                        "Continuous prefill reset: position ids must start at the request's "
                        "first-position baseline (",
                        m_first_position_id,
                        "), got ",
                        position_ids->data<int64_t>()[0],
                        ".");
        run_prefill = true;
    }

    // NB: Check the sequence length provided for input_ids
    //     and start position idx in order to distinguish prefill
    //     and generate stages.
    // Notes for Speculative Decoding:
    // 1. If model is a draft one in speculative decoding setting,
    //    we expect it to be launched for more than 1 token only once,
    //    while all other candidates to be generated consequentively
    //    on previous token output.
    // 2. If model is a main one in speculative decoding setting,
    //    then it can be launched on multiple tokens at every iteration.
    //    The first iteration will take the input prompt of variable
    //    length in range [0, NPUW_LLM_MAX_PROMPT_LEN], while others
    //    will be launched on variable number of candidates in range
    //    [0, NPUW_LLM_MAX_GENERATION_TOKEN_LEN].
    //    NPUW_LLM_MAX_GENERATION_TOKEN_LEN is much lesser than
    //    NPUW_LLM_MAX_PROMPT_LEN. So, for second and next iterations
    //    generate model will be utilized, that is reshaped to take
    //    NPUW_LLM_MAX_GENERATION_TOKEN_LEN tokens and output the same
    //    number of logits.
    // The outcome of two items is that prefill and generate stages
    //    can be safely differentiated by start position id for
    //    both main and draft models for most of LLMs.
    if (!continuation_cmd.has_value()) {
        run_prefill = input_ids->get_shape()[layer_ids::INPUT_IDS_SEQ_LEN_DIM] > 1 &&
                      position_ids->data<int64_t>()[0] == m_first_position_id;
    }

    if (run_prefill) {
        infer_prefill(input_ids,
                      attention_mask,
                      position_ids,
                      token_type_ids,
                      per_layer_inputs,
                      visual_pos_masks,
                      deepstack_visual_embeds);
        if (m_continuation.enabled()) {
            // Every committed prefill, fresh, reset or continued, publishes the new
            // history so the next proposal negotiates against it. The coordinator
            // answers get_state() while attached, so the legacy stored-tokens
            // mirror needs no update here.
            m_continuation.commit_prefill(m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens);
        }
    } else {
        // FIXME: Need to make the solution smarter.
        // Qwen2.5VL uses 3D position_ids but current `trim_kvcache_for_speculative_decoding`
        // doesn't take this into account and causes accuracy issues.
        // Speculative Decode isn't supposed to work with such position_ids currently.
        if (position_ids->get_shape().size() < 3) {
            trim_kvcache_for_speculative_decoding(position_ids);
        }
        infer_generate(input_ids, attention_mask, position_ids, per_layer_inputs);
        if (m_continuation.enabled()) {
            // Generate-produced KV never advances the prefill watermark.
            m_continuation.publish_generate(m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens);
        }
    }

    if (!position_ids_opt.has_value()) {
        // Sync num_stored_tokens after infer with internal updates
        m_stored_tokens_state->set_num_stored_tokens(m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens);
    }
}

ov::SoPtr<ov::ITensor> ov::npuw::LLMInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    const auto& port_names = port.get_names();

    if (port_names.count("logits") > 0) {
        if (!m_logits) {
            OPENVINO_THROW("Logits tensor is not available. Please run inference first.");
        }
        return m_logits;
    } else {
        for (auto&& [name, tensor] : m_other_outputs) {
            if (port_names.count(name) > 0) {
                if (!tensor) {
                    OPENVINO_THROW("Output tensor \"", name, "\" is not available. Please run inference first.");
                }
                return tensor;
            }
        }
    }

    return ov::ISyncInferRequest::get_tensor(port);
}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::LLMInferRequest::query_state() const {
    auto states = m_variableStates;

    if (m_stored_tokens_state) {
        states.push_back(m_stored_tokens_state);
    }

    // Add Eagle3 sampling state if available
    auto eagle3_state = m_eagle3_ext.get_sampling_state();
    if (eagle3_state) {
        states.push_back(eagle3_state);
    }

    return states;
}

int64_t ov::npuw::LLMInferRequest::get_external_stored_tokens() const {
    return m_stored_tokens_state->get_num_stored_tokens();
}

void ov::npuw::LLMInferRequest::publish_stored_tokens(int64_t num_tokens) {
    m_stored_tokens_state->set_num_stored_tokens(num_tokens);
}

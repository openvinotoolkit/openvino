// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "whisper_infer_request.hpp"

#include <algorithm>
#include <regex>

#include "../../../utils/include/intel_npu/utils/zero/zero_remote_tensor.hpp"
#include "../infer_request_utils.hpp"
#include "../logging.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"

namespace {

constexpr uint32_t INPUT_IDS_SEQ_LEN_DIM = 1;

}  // namespace

void ov::npuw::WhisperInferRequest::prepare_for_new_conversation() {
    ov::npuw::util::fill_tensor_bytes(m_prefill_request->get_tensor(m_prefill_in_ports.at(m_input_ids_name)), 0u);
    ov::npuw::util::fill_tensor<int64_t>(m_prefill_request->get_tensor(m_prefill_in_ports.at("attention_mask")), 0);
    ov::npuw::util::fill_tensor<int64_t>(m_kvcache_request->get_tensor(m_kvcache_in_ports.at("attention_mask")), 0);
    m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens = 0u;

    m_alignment_tensors.clear();
}

void ov::npuw::WhisperInferRequest::infer_prefill(ov::SoPtr<ov::ITensor> input_ids,
                                                  ov::SoPtr<ov::ITensor> enc_hidden_states) {
    LOG_DEBUG("Calling inference for Whisper prefill model...");
    LOG_BLOCK();

    // NB: input_ids for whisper: [token, token, pad, pad]
    auto padded_input = m_prefill_request->get_tensor(m_prefill_in_ports.at(m_input_ids_name));
    auto padded_attention_mask = m_prefill_request->get_tensor(m_prefill_in_ports.at("attention_mask"));
    auto encoder_hidden_states = m_prefill_request->get_tensor(m_prefill_in_ports.at("encoder_hidden_states"));

    // input_ids is dynamic, so compare the element count (not only the sequence length) with both buffers.
    OPENVINO_ASSERT(
        input_ids->get_size() <= padded_input->get_size() && input_ids->get_size() <= padded_attention_mask->get_size(),
        "Whisper input_ids size (",
        input_ids->get_size(),
        ") is longer than the compiled prefill input (",
        std::min(padded_input->get_size(), padded_attention_mask->get_size()),
        "). Please shorten the prompt.");
    OPENVINO_ASSERT(enc_hidden_states->get_byte_size() == encoder_hidden_states->get_byte_size(),
                    "Whisper encoder_hidden_states size (",
                    enc_hidden_states->get_byte_size(),
                    " bytes) does not match the compiled prefill input (",
                    encoder_hidden_states->get_byte_size(),
                    " bytes).");
    OPENVINO_ASSERT(input_ids->get_shape()[0] == 1,
                    "Input ids must have shape [1, seq_len], got ",
                    input_ids->get_shape());

    prepare_for_new_conversation();

    std::copy_n(input_ids->data<int64_t>(), input_ids->get_size(), padded_input->data<int64_t>());
    std::fill_n(padded_attention_mask->data<int64_t>(), input_ids->get_size(), 1u);

    auto remote_tensor = std::dynamic_pointer_cast<::intel_npu::ZeroRemoteTensor>(enc_hidden_states._ptr);
    void* enc_hidden_states_data = !remote_tensor ? enc_hidden_states->data() : remote_tensor->get_original_memory();
    std::copy_n(reinterpret_cast<uint8_t*>(enc_hidden_states_data),
                enc_hidden_states->get_byte_size(),
                reinterpret_cast<uint8_t*>(encoder_hidden_states->data()));

    m_prefill_request->infer();

    m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens +=
        static_cast<uint32_t>(input_ids->get_shape()[INPUT_IDS_SEQ_LEN_DIM]);
    m_need_copy_kvcache = true;

    m_logits = ov::npuw::util::make_tensor_slice(m_prefill_request->get_tensor(m_prefill_out_ports.at("logits")),
                                                 1u,
                                                 0u,
                                                 m_npuw_llm_compiled_model->m_kvcache_desc.num_stored_tokens);

    // For word-level timestamps. These real prefill outputs only carry their own indexed
    // qk_scores_N name (see add_cross_attention_qk_scaled_scores_outputs_for_whisper), never
    // the generic qk_scores marker - that marker only gets added to the fake outer-compiled-model
    // ports in llm_compiled_model.cpp. So key on the indexed name directly, not the marker.
    for (const auto& [_, port] : m_prefill_out_ports) {
        for (const auto& port_name : port.get_names()) {
            if (port_name.find(WhisperInferRequest::whisper_layer_names::qk_scores_) != std::string::npos) {
                m_alignment_tensors.insert({port_name, m_prefill_request->get_tensor(port)});
                break;
            }
        }
    }

    LOG_DEBUG("Done");
}

void ov::npuw::WhisperInferRequest::infer_generate(ov::SoPtr<ov::ITensor> input_ids) {
    LOG_DEBUG("Calling inference for Whisper generate model...");
    LOG_BLOCK();

    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    // NB: KV-cache is full, further generation is impossible
    if (kvcache_desc.num_stored_tokens == kvcache_desc.total_size) {
        OPENVINO_THROW("KV-Cache is full.");
    }

    if (m_need_copy_kvcache) {
        LOG_DEBUG("Copying kv-cache from prefill to generate model.");
        const std::size_t kStartOutputKVCacheLayers = 1u;
        const auto& kvcache_compiled = m_kvcache_request->get_compiled_model();
        // FIXME: Find only matching by names outputs and copy them, having previously checked that such inputs exist
        for (std::size_t i = 0; i < kvcache_compiled->outputs().size() - 1; ++i) {
            const auto& output_name = kvcache_compiled->outputs()[kStartOutputKVCacheLayers + i].get_any_name();
            auto prefill_out_tensor = m_prefill_request->get_tensor(m_prefill_out_ports.at(output_name));

            // Find self-attention KVcache tensors for Whisper, cross attn copy later
            if (output_name.find("decoder") == std::string::npos) {
                continue;
            }

            const auto& input_name = std::regex_replace(output_name, std::regex("present"), "past_key_values");
            if (m_kvcache_in_ports.find(input_name) == m_kvcache_in_ports.end()) {
                LOG_DEBUG("Input name " << input_name << " doesn't contain kv cache. Skipping.");
                continue;
            }

            auto kvcache_in_tensor = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(input_name));

            // FIXME: We don't need to fill whole tensor with 0s, but only tensor.size() - num_stored_tokens
            //        taking into account kvcache dimension.
            ov::npuw::util::fill_tensor<ov::float16>(kvcache_in_tensor, 0);

            const auto is_value_tensor = output_name.find("value") != std::string::npos;
            const auto kv_dim = [&](bool v_trans) -> uint32_t {
                return (is_value_tensor && v_trans) ? 3u : kvcache_desc.dim;
            };

            const auto& pre_kv_dim = kv_dim(kvcache_desc.v_tensors_transposed_pre);
            const auto& gen_kv_dim = kv_dim(kvcache_desc.v_tensors_transposed_gen);

            auto prefill_out_slice =
                ov::npuw::util::make_tensor_slice(prefill_out_tensor, pre_kv_dim, 0, kvcache_desc.num_stored_tokens);

            auto kvcache_in_slice =
                ov::npuw::util::make_tensor_slice(kvcache_in_tensor, gen_kv_dim, 0u, kvcache_desc.num_stored_tokens);
            ov::npuw::util::copy_tensor_by_dim(prefill_out_slice, kvcache_in_slice, pre_kv_dim, gen_kv_dim);
        }

        LOG_DEBUG("Copying cross attn key value for Whisper.");
        const auto& prefill_compiled = m_prefill_request->get_compiled_model();
        for (std::size_t i = 0; i < prefill_compiled->outputs().size() - 1; ++i) {
            const auto& output_name = prefill_compiled->outputs()[kStartOutputKVCacheLayers + i].get_any_name();
            auto prefill_out_tensor = m_prefill_request->get_tensor(m_prefill_out_ports.at(output_name));

            if (output_name.find("encoder") == std::string::npos) {
                continue;
            }

            const auto& input_name = std::regex_replace(output_name, std::regex("present"), "past_key_values");
            m_kvcache_request->set_tensor(m_kvcache_in_ports.at(input_name), prefill_out_tensor);
        }

        LOG_DEBUG("Prepare attention mask pattern.");
        // NB: Prepare attention mask to be in a format [0, 0, 0, 1, 1, 1, ..., 1, 0, 1]
        auto* attention_mask_data =
            m_kvcache_request->get_tensor(m_kvcache_in_ports.at("attention_mask"))->data<uint64_t>();
        auto attention_mask_size = m_kvcache_request->get_tensor(m_kvcache_in_ports.at("attention_mask"))->get_size();
        std::fill(attention_mask_data, attention_mask_data + kvcache_desc.num_stored_tokens, 0);
        std::fill(attention_mask_data + kvcache_desc.num_stored_tokens,
                  attention_mask_data + attention_mask_size - 2,
                  1);
        attention_mask_data[attention_mask_size - 2] = 0;
        attention_mask_data[attention_mask_size - 1] = 1;

        m_need_copy_kvcache = false;
    }

    auto kv_input_ids = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(m_input_ids_name));
    OPENVINO_ASSERT(input_ids->get_size() <= kv_input_ids->get_size(),
                    "Whisper generate input_ids size (",
                    input_ids->get_size(),
                    ") exceeds the compiled kv-cache input (",
                    kv_input_ids->get_size(),
                    ").");
    OPENVINO_ASSERT(input_ids->get_shape()[0] == 1,
                    "Input ids must have shape [1, seq_len], got ",
                    input_ids->get_shape());
    std::copy_n(input_ids->data<int64_t>(), input_ids->get_size(), kv_input_ids->data<int64_t>());

    auto kv_attn_mask = m_kvcache_request->get_tensor(m_kvcache_in_ports.at("attention_mask"));
    kv_attn_mask->data<int64_t>()[kvcache_desc.num_stored_tokens - 1] = 0;

    auto kv_cache_pos = m_kvcache_request->get_tensor(m_kvcache_in_ports.at("cache_position"));
    kv_cache_pos->data<int64_t>()[0] = kvcache_desc.num_stored_tokens;

    m_kvcache_request->infer();
    m_logits = m_kvcache_request->get_tensor(m_kvcache_out_ports.at("logits"));

    kvcache_desc.num_stored_tokens += 1;

    if (kvcache_desc.num_stored_tokens == kvcache_desc.total_size) {
        // KV-cache is full, but it's not expected, so force eos_token as WA
        std::cout << "[WARNING] Whisper model stuck (KVcache is full), not full audio chunk could be processed !"
                  << std::endl;
        float* logits_data = m_logits->data<float>();  // logits for generate model has shape [1, 1, vocab_size]
        logits_data[m_npuw_llm_compiled_model->m_eos_token_id] = std::numeric_limits<float>::infinity();
        return;
    }

    LOG_DEBUG("Write KV-cache for the new token to the correct input position for next iteration.");
    const std::size_t kStartOutputKVCacheLayers = 1u;
    const auto& kvcache_compiled = m_kvcache_request->get_compiled_model();
    // FIXME: Find only matching by names outputs and copy them, having previously checked that such inputs exist
    for (std::size_t i = 0; i < kvcache_compiled->outputs().size() - 1; ++i) {
        const auto& output_name = kvcache_compiled->outputs()[kStartOutputKVCacheLayers + i].get_any_name();
        const auto& input_name = std::regex_replace(output_name, std::regex("present"), "past_key_values");
        if (m_kvcache_in_ports.find(input_name) == m_kvcache_in_ports.end()) {
            LOG_DEBUG("Input name " << input_name << " doesn't contain kv cache. Skipping.");
            continue;
        }

        auto kvcache_in_tensor = m_kvcache_request->get_tensor(m_kvcache_in_ports.at(input_name));
        const auto& kv_dim = (output_name.find("value") != std::string::npos && kvcache_desc.v_tensors_transposed_gen)
                                 ? 3u
                                 : kvcache_desc.dim;
        auto kvcache_in_slice = ov::npuw::util::make_tensor_slice(kvcache_in_tensor,
                                                                  kv_dim,
                                                                  kvcache_desc.num_stored_tokens - 1,
                                                                  kvcache_desc.num_stored_tokens);
        auto kvcache_out_tensor = m_kvcache_request->get_tensor(m_kvcache_out_ports.at(output_name));
        ov::npuw::util::copy_tensor_by_dim(kvcache_out_tensor, kvcache_in_slice, kv_dim, kv_dim);
    }
    LOG_DEBUG("Done");
}

void ov::npuw::WhisperInferRequest::infer() {
    const auto& inputs = get_inputs();

    auto input_ids = get_tensor(ov::npuw::util::find_port_by_name(inputs, m_input_ids_name).value());
    OPENVINO_ASSERT(ov::element::i64 == input_ids->get_element_type());
    // Checked before the axis-1 indexing below so a rank-1 input_ids can't read out of bounds;
    // the batch == 1 check follows the size checks in infer_prefill()/infer_generate().
    OPENVINO_ASSERT(input_ids->get_shape().size() == 2,
                    "Input ids must have shape [1, seq_len], got ",
                    input_ids->get_shape(),
                    ".");

    auto encoder_hidden_states = get_tensor(ov::npuw::util::find_port_by_name(inputs, "encoder_hidden_states").value());
    OPENVINO_ASSERT(ov::element::f32 == encoder_hidden_states->get_element_type());

    const auto prompt_length = input_ids->get_shape()[INPUT_IDS_SEQ_LEN_DIM];
    // Sync num_stored_tokens before infer with external updates
    auto& kvcache_desc = m_npuw_llm_compiled_model->m_kvcache_desc;
    kvcache_desc.num_stored_tokens = static_cast<uint32_t>(get_external_stored_tokens());

    // NB: Check the sequence length provided for input_ids
    // in order to distinguish prefill / generate stages.
    // It's possible that for language detection, the first prefill
    // will be for a single token. So we also run prefill if
    // m_kvcache_desc.num_stored_tokens is 0.
    if (prompt_length != 1 || kvcache_desc.num_stored_tokens == 0) {
        infer_prefill(input_ids, encoder_hidden_states);
    } else {
        infer_generate(input_ids);
    }

    publish_stored_tokens(static_cast<int64_t>(kvcache_desc.num_stored_tokens));
}

// FIXME: Whisper Decompose SDPA
ov::SoPtr<ov::ITensor> ov::npuw::WhisperInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    const auto& port_names = port.get_names();

    if (port_names.count(whisper_layer_names::qk_scores) > 0) {
        for (auto name : port_names) {
            if (name.find(whisper_layer_names::qk_scores_) != std::string::npos) {
                auto alignment_tensor = m_alignment_tensors.at(name);
                if (!alignment_tensor) {
                    OPENVINO_THROW(
                        "Cross-attention qk scaled scores tensor is not available. Please run inference first.");
                }
                return alignment_tensor;
            }
        }
    }

    return ov::npuw::LLMInferRequest::get_tensor(port);
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reshape_to_static.hpp"

#include "../llm_eagle3_extension.hpp"
#include "../logging.hpp"
#include "../util.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/add.hpp"

namespace {

void reshape_to_static(std::shared_ptr<ov::Model> model,
                       const uint32_t input_size,
                       const uint32_t kvcache_size,
                       const ov::npuw::KVAxesPosition& kv_axes_position,
                       const uint32_t lora_rank,
                       const uint32_t lhs_seq_size = 0,
                       const bool is_prefill = false) {
    std::map<std::string, ov::PartialShape> new_shapes;
    for (const auto& input : model->inputs()) {
        const auto& input_name = input.get_any_name();
        ov::PartialShape new_shape;
        if (input_name.find("input_ids") != std::string::npos) {
            new_shape = ov::PartialShape({1, input_size});
        } else if (input_name.find("token_type_ids") != std::string::npos) {
            new_shape = ov::PartialShape({1, input_size});
        } else if (input_name.find("inputs_embeds") != std::string::npos) {
            // NB: VLMs case, model accepts inputs_embeds[BATCH, SEQ_LEN, EMB_SIZE]
            NPUW_ASSERT(input.get_partial_shape().size() == 3u);
            NPUW_ASSERT(input.get_partial_shape()[2].is_static());
            new_shape = ov::PartialShape({1, input_size, input.get_partial_shape()[2]});
        } else if (input_name.find(ov::npuw::util::kDeepstackVisualEmbedsParamName) != std::string::npos) {
            // NB: VLMs case (Qwen3-VL "DeepStack"). The parameter has shape
            // [num_deepstack_layers, num_visual_tokens, EMB_SIZE]: dim 0 selects one of
            // several intermediate ViT feature levels (consumed by Gather/select ops),
            // it is NOT a batch dimension. Both num_deepstack_layers and num_visual_tokens
            // are dynamic in the source model. The visual-token dim is made static to
            // input_size, while the layer dim must be resolved to its real (static) value -
            // collapsing it to 1 silently drops every deepstack level but the first.
            const auto& partial_shape = input.get_partial_shape();
            NPUW_ASSERT(partial_shape.size() == 3u);
            NPUW_ASSERT(partial_shape[2].is_static());
            ov::Dimension num_layers = partial_shape[0];
            if (!num_layers.is_static()) {
                // Resolve the number of deepstack layers from the parameter's consumers:
                // each deepstack level is read by exactly one consumer (a Gather/select
                // along dim 0), so the number of readers equals the number of levels.
                const size_t num_readers = input.get_target_inputs().size();
                if (num_readers > 0) {
                    num_layers = ov::Dimension(static_cast<int64_t>(num_readers));
                }
            }
            NPUW_ASSERT(num_layers.is_static());  // num_deepstack_layers must be resolved
            new_shape = ov::PartialShape({num_layers, input_size, partial_shape[2]});
        } else if (input_name.find("attention_mask") != std::string::npos) {
            const auto& mask_shape = input.get_partial_shape();
            if (mask_shape.rank().is_static() && mask_shape.size() == 4u && input.get_element_type().is_real()) {
                // 4D float additive mask layout: [B, 1, Q, K].
                new_shape = ov::PartialShape({1, 1, input_size, kvcache_size});
            } else {
                new_shape = ov::PartialShape({1, kvcache_size});
                if (lhs_seq_size && !is_prefill)
                    // NB: for whisper kvcache model attn mask should be size + 1
                    new_shape = ov::PartialShape({1, kvcache_size + 1});
            }
        } else if (input_name.find(ov::npuw::util::kVisualPosMasksParamName) != std::string::npos) {
            new_shape = ov::PartialShape({1, input_size});
        } else if (input_name.find("position_ids") != std::string::npos) {
            const auto partial_shape_size = input.get_partial_shape().size();
            // NB: Regular LLM uses 2D shapes, Qwen2.5 VL/Omni, Qwen3.5 VL use 3D shapes
            // The first dimension (3) represents the three components of position encoding: time, height, and width
            // enabling alignment across multimodal inputs like text, audio, and video
            // Update: Qwen3.5 has first dimension = 4.
            NPUW_ASSERT(partial_shape_size == 3u || partial_shape_size == 2u);
            auto first_dim_value = input.get_partial_shape()[0];
            new_shape = partial_shape_size == 3u ? ov::PartialShape({first_dim_value, 1, input_size})
                                                 : ov::PartialShape({1, input_size});
        } else if (input_name.find("cache_position") != std::string::npos) {
            // NB: Whisper case
            new_shape = ov::PartialShape({1});
        } else if (input_name.find("encoder_hidden_states") != std::string::npos) {
            // NB: Whisper case
            const auto& partial_shape = input.get_partial_shape();
            new_shape = partial_shape;
            new_shape[0] = 1;  // batch_dim
        } else if (ov::npuw::matchEagle3HiddenStatesString(input_name) ||
                   ov::npuw::matchEagle3TreeMaskString(input_name)) {
            new_shape = ov::npuw::Eagle3Extension::get_static_input(model, input, input_size, kvcache_size, is_prefill);
        } else if (ov::npuw::util::matchLoRAMatMulAString(input_name)) {
            new_shape = ov::PartialShape({lora_rank, input.get_partial_shape()[1]});
        } else if (ov::npuw::util::matchLoRAMatMulAlphaString(input_name)) {
            new_shape = ov::PartialShape({input.get_partial_shape()[0], lora_rank});
        } else if (ov::npuw::util::matchLoRAMatMulBString(input_name)) {
            new_shape = ov::PartialShape({input.get_partial_shape()[0], lora_rank});
        } else if (input_name.find("per_layer_inputs") != std::string::npos) {
            // NB: Gemma4 Per-Layer Embeddings (PLE): shape is [batch, seq_len, num_layers, proj_dim].
            // MoE models (e.g. 26B A4B) have proj_dim==0 and no PLE — parameter is dangling.
            // Dense models (E2B/E4B) may have dynamic num_layers/proj_dim in the partial_shape;
            // resolve them from the static sibling of the Add node that consumes this input.
            const auto& partial_shape = input.get_partial_shape();
            NPUW_ASSERT(partial_shape.size() == 4u);
            ov::Dimension num_layers = partial_shape[2];
            ov::Dimension proj_dim = partial_shape[3];
            if (proj_dim.is_static() && proj_dim.get_length() == 0) {
                // NB: MoE models (e.g. Gemma4 26B A4B) have projection_dim==0 and no PLE;
                // the parameter is dangling, so assign a zero-sized static shape directly.
                new_shape = ov::PartialShape({1, input_size, 0, 0});
            } else {
                for (const auto& target : input.get_target_inputs()) {
                    const auto* node = target.get_node();
                    if (!ov::is_type<ov::op::v1::Add>(node)) {
                        continue;
                    }
                    for (size_t i = 0; i < node->get_input_size(); ++i) {
                        if (i == target.get_index()) {
                            continue;
                        }
                        const auto sibling_shape = node->input(i).get_partial_shape();
                        if (sibling_shape.size() != 4u) {
                            continue;
                        }
                        if (!num_layers.is_static() && sibling_shape[2].is_static()) {
                            num_layers = sibling_shape[2];
                        }
                        if (!proj_dim.is_static() && sibling_shape[3].is_static()) {
                            proj_dim = sibling_shape[3];
                        }
                    }
                    if (num_layers.is_static() && proj_dim.is_static()) {
                        break;
                    }
                }
                NPUW_ASSERT(num_layers.is_static());  // num_layers must be resolved
                NPUW_ASSERT(proj_dim.is_static());    // projection_dim must be resolved
                new_shape = ov::PartialShape({1, input_size, num_layers, proj_dim});
            }
        } else if (ov::npuw::util::matchQSAStateString(input_name)) {
            new_shape = input.get_partial_shape();
            OPENVINO_ASSERT(new_shape.rank().is_static() && new_shape.size() >= 2,
                            "QSA index cache has an invalid rank: ",
                            input_name);
            NPUW_ASSERT(new_shape[0].is_dynamic() || new_shape[0].get_length() <= 1);
            new_shape[0] = 1;
            if (ov::npuw::util::isQSABlockIndexCache(input_name) && new_shape[1].is_dynamic()) {
                OPENVINO_ASSERT(new_shape.size() == 3 && new_shape[2].is_static(),
                                "QSA block-index cache must have shape [batch, blocks, head_dim]: ",
                                input_name,
                                " has ",
                                new_shape);
                const auto block_size = ov::npuw::util::qsaIndexBlockSize(model, input_name);
                new_shape[1] = static_cast<int64_t>(kvcache_size / block_size);
            }
        } else if (ov::npuw::util::matchLinCacheString(input_name)) {
            const auto& partial_shape = input.get_partial_shape();
            new_shape = partial_shape;
            // NOTE: Batch axes of KVCache and Linear Cache have same positions, however
            //       need to track that this assumption holds in future versions.
            const auto& shape_batch_dim = partial_shape[kv_axes_position.batch];
            NPUW_ASSERT(shape_batch_dim.is_dynamic() || shape_batch_dim.get_length() <= 1);
            new_shape[kv_axes_position.batch] = 1;  // batch_dim
        } else {
            const auto& partial_shape = input.get_partial_shape();
            new_shape = partial_shape;
            new_shape[kv_axes_position.batch] = 1;
            if (lhs_seq_size) {  // Whisper model
                new_shape[kv_axes_position.seq_len] = (input_name.find(".decoder") != std::string::npos)
                                                          ? kvcache_size - input_size  // kv_size for decoder
                                                          : lhs_seq_size;  // sequence size for encoder hidden states
            } else {                                                       // LLM/VLM
                new_shape[kv_axes_position.seq_len] = kvcache_size - input_size;
            }
        }
        new_shapes.emplace(input_name, new_shape);
    }
    model->reshape(new_shapes);
}

}  // namespace

namespace ov::npuw {

ReshapeToStatic::ReshapeToStatic(const uint32_t input_size,
                                 const uint32_t kvcache_size,
                                 const KVAxesPosition& kv_axes_position,
                                 const uint32_t lora_rank,
                                 const uint32_t lhs_seq_size,
                                 const bool is_prefill)
    : m_input_size(input_size),
      m_kvcache_size(kvcache_size),
      m_kv_axes_position(kv_axes_position),
      m_lora_rank(lora_rank),
      m_lhs_seq_size(lhs_seq_size),
      m_is_prefill(is_prefill) {}

bool ReshapeToStatic::run_on_model(const std::shared_ptr<ov::Model>& model) {
    reshape_to_static(model,
                      m_input_size,
                      m_kvcache_size,
                      m_kv_axes_position,
                      m_lora_rank,
                      m_lhs_seq_size,
                      m_is_prefill);

    return true;
}

}  // namespace ov::npuw

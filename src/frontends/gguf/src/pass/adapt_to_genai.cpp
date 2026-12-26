// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/gguf/adapt_to_genai.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "model_contract.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/frontend/gguf/make_stateful.hpp"
#include "openvino/frontend/gguf/tokenizer_metadata.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/sparse_attention.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/properties.hpp"
#include "pass/simplify_activation_shapes.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::pass {

namespace {

using std::make_shared;

// f16 lowest, matches genai's causal-mask "-inf" fill.
constexpr float NEG_INF = -65504.0f;

bool has_output_name(const std::shared_ptr<ov::op::v0::Result>& result, const std::string& name) {
    return result->get_friendly_name() == name || result->input_value(0).get_names().count(name) ||
           result->output(0).get_names().count(name);
}

// translate_get_rows's embedding-table lookup restores ggml's rank-4 form with a fixed
// Unsqueeze(axis=0), pinning the residual stream's leading axis to a literal 1 regardless of
// backend -- correct for SDPA, but wrong once SDPAToPagedAttention rewrites input_ids to rank-1
// [tokens]: PagedAttentionExtension needs Q/K/V's leading axis to become the real token count, not
// stay 1. That translator is shared with llama.cpp's own raw cgraph decoder (which never runs
// SDPAToPagedAttention and must keep the old, literal-1 layout), so this fix is genai-side only:
// move the restored axis from 0 to 1 for EVERY embedding-table lookup structurally rooted at
// "inp_tokens" -- not just the main "embd" (token_embd.weight) lookup, but also per-layer lookups
// like Gemma4's "pe_tok_flat" (per_layer_token_embd.weight). Matching by name suffix alone (the
// old approach) misses pe_tok_flat: it would then disagree with the fixed embd/projection branch
// on which axis holds the leading placeholder, and their eventual sum broadcasts to a spurious
// [tokens, tokens, ...] shape instead of [tokens, ...]. Axis 1, not 0, because attention's own
// "merge heads back" reshape (op_case 2 in reshape.cpp) already puts a literal 1 there and infers
// axis 2 from whatever is left, so the two must agree on which axis holds the placeholder for
// their sum (ffn_inp) to broadcast correctly; inserting at axis 1 also leaves the pre-PA layout
// numerically unchanged (indices' own leading axis is already 1 there), and still gives Q/K/V's
// leading axis room to become the real token count post-PA.
class FixEmbdAxis : public ov::pass::MatcherPass {
public:
    FixEmbdAxis() {
        using namespace ov::op;
        auto p_unsqueeze = ov::pass::pattern::wrap_type<v0::Unsqueeze>();

        ov::matcher_pass_callback callback = [](ov::pass::pattern::Matcher& m) {
            auto unsqueeze = m.get_match_root();

            if (!token_embedding_lookup(unsqueeze)) {
                return false;
            }

            auto res = unsqueeze->input_value(0);  // Gather's (or Convert's) output, rank 3
            auto axis_1 = v0::Constant::create(ov::element::i64, {1}, {1});
            auto fixed = make_shared<v0::Unsqueeze>(res, axis_1);
            fixed->set_friendly_name(unsqueeze->get_friendly_name());
            ov::copy_runtime_info(unsqueeze, fixed);
            unsqueeze->output(0).replace(fixed->output(0));
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(p_unsqueeze, "gguf::FixEmbdAxis"), callback);
    }
};

// llama.cpp selects the output rows (inp_out_ids) inside the last layer. GenAI selects the last
// token itself, right before the LM head (slice/gather-before-matmul), as it does for Optimum IRs.
// Drop the in-layer selection so the last layer keeps the same residual -> norm structure as the
// other layers; plugins' pattern-based passes (e.g. GPU gemma3 f32 residual) then match it.
class DropInpOutIdsRowSelect : public ov::pass::MatcherPass {
public:
    DropInpOutIdsRowSelect() {
        using namespace ov::op;
        using ov::pass::pattern::any_input;
        using ov::pass::pattern::wrap_type;

        auto p_inp_out_ids = wrap_type<v0::Parameter>([](const ov::Output<ov::Node>& output) -> bool {
            return output.get_names().count("inp_out_ids") != 0;
        });
        auto p_indices_squeeze = wrap_type<v0::Squeeze>({p_inp_out_ids, any_input()});
        auto p_data_squeeze = wrap_type<v0::Squeeze>({any_input(), any_input()});
        auto p_gather = wrap_type<v8::Gather>({p_data_squeeze, p_indices_squeeze, any_input()});
        auto p_unsqueeze = wrap_type<v0::Unsqueeze>({p_gather, any_input()});

        ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
            const auto& pm = m.get_pattern_value_map();
            const auto data = pm.at(p_data_squeeze).get_node_shared_ptr()->input_value(0);
            const auto producer = data.get_node_shared_ptr();
            ov::copy_runtime_info({producer,
                                   pm.at(p_data_squeeze).get_node_shared_ptr(),
                                   pm.at(p_gather).get_node_shared_ptr(),
                                   m.get_match_root()},
                                  producer);
            m.get_match_root()->output(0).replace(data);
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(p_unsqueeze, "gguf::DropInpOutIdsRowSelect"),
                         callback);
    }
};

// SDPAToPagedAttention redeclares embedding inputs as [tokens, ?] and unsqueezes them to
// [tokens, 1, ?]. Copying the leading dims and pinning the static trailing ones keeps the token
// axis statically 1 through the layer reshapes, so paged sparse attention sees static head widths.
void pin_trailing_dims(const std::shared_ptr<ov::op::v0::Parameter>& parameter) {
    using namespace ov::op;
    const auto& shape = parameter->get_partial_shape();
    if (shape.rank().is_dynamic() || shape.size() < 3)
        return;
    std::vector<int64_t> target{0, 0};
    for (size_t i = 2; i < shape.size(); ++i) {
        if (shape[i].is_dynamic())
            return;
        target.push_back(shape[i].get_length());
    }
    const auto consumers = parameter->output(0).get_target_inputs();
    const auto pinned =
        std::make_shared<v1::Reshape>(parameter, v0::Constant::create(ov::element::i64, {target.size()}, target), true);
    for (auto consumer : consumers)
        consumer.replace_source_output(pinned);
}

// llama.cpp applies the Gemma2 attention soft cap, which neither SDPA nor PagedAttention support, so
// FLASH_ATTN_EXT decomposes the attention and SDPAToPagedAttention finds no SDPA. Optimum IRs use SDPA
// without the soft cap (the HF SDPA attention ignores it); emit the same SDPA here.
class SoftCappedAttentionToSDPA : public ov::pass::MatcherPass {
public:
    SoftCappedAttentionToSDPA() {
        using namespace ov::op;
        using ov::pass::pattern::any_input;
        using ov::pass::pattern::optional;
        using ov::pass::pattern::wrap_type;

        auto is_order = [](const std::vector<int64_t>& order) {
            return [order](const ov::Output<ov::Node>& output) {
                const auto c = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
                return c && c->cast_vector<int64_t>() == order;
            };
        };
        auto is_scalar = [](const ov::Output<ov::Node>& output) {
            return output.get_partial_shape().is_static() && ov::shape_size(output.get_shape()) == 1;
        };
        auto plain_matmul = [](const ov::Output<ov::Node>& output) {
            const auto mm = ov::as_type_ptr<v0::MatMul>(output.get_node_shared_ptr());
            return mm && !mm->get_transpose_a() && !mm->get_transpose_b();
        };
        auto last_axis_softmax = [](const ov::Output<ov::Node>& output) {
            const auto softmax = ov::as_type_ptr<v8::Softmax>(output.get_node_shared_ptr());
            const auto rank = output.get_partial_shape().rank();
            return softmax && rank.is_static() &&
                   (softmax->get_axis() == -1 || softmax->get_axis() == rank.get_length() - 1);
        };
        auto is_real = [](const ov::Output<ov::Node>& output) {
            return output.get_element_type().is_real();
        };
        auto is_f16_to_f32 = [](const ov::Output<ov::Node>& output) {
            const auto convert = ov::as_type_ptr<v0::Convert>(output.get_node_shared_ptr());
            return convert && convert->get_input_element_type(0) == ov::element::f16 &&
                   convert->get_output_element_type(0) == ov::element::f32;
        };

        auto p_q = any_input(is_real);
        auto p_k = any_input(is_real);
        auto p_v = any_input(is_real);
        auto p_k_t =
            wrap_type<v1::Transpose>({optional<v0::Convert>(p_k), wrap_type<v0::Constant>(is_order({0, 1, 3, 2}))});
        auto p_qk = wrap_type<v0::MatMul>({optional<v0::Convert>(p_q), p_k_t}, plain_matmul);
        auto p_pre_scale = wrap_type<v0::Constant>(is_scalar);
        auto p_pre_scale_value = optional<v0::Convert>({p_pre_scale}, is_f16_to_f32);
        auto p_tanh = wrap_type<v0::Tanh>({wrap_type<v1::Multiply>({p_qk, p_pre_scale_value})});
        auto p_cap = wrap_type<v0::Constant>(is_scalar);
        auto p_cap_value = optional<v0::Convert>({p_cap}, is_f16_to_f32);
        auto p_mask = any_input();
        auto p_masked = wrap_type<v1::Add>({wrap_type<v1::Multiply>({p_tanh, p_cap_value}), p_mask});
        auto p_softmax = wrap_type<v8::Softmax>({p_masked}, last_axis_softmax);
        auto p_out = wrap_type<v0::MatMul>({p_softmax, optional<v0::Convert>(p_v)}, plain_matmul);
        auto p_order = wrap_type<v0::Constant>(is_order({0, 2, 1, 3}));
        auto p_root = wrap_type<v1::Transpose>({p_out, p_order});

        ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
            const auto root = m.get_match_root();
            const auto marker = root->get_rt_info().find(genai_soft_cap_removal_rt_key);
            if (marker == root->get_rt_info().end() || marker->second.as<std::string>() != "true")
                return false;
            const auto& pm = m.get_pattern_value_map();
            const auto q = pm.at(p_q), k = pm.at(p_k), v = pm.at(p_v), mask_in = pm.at(p_mask);
            const auto type = q.get_element_type();
            if (k.get_element_type() != type || v.get_element_type() != type)
                return false;

            const auto value = [&](const std::shared_ptr<ov::Node>& pattern) {
                return ov::as_type_ptr<v0::Constant>(pm.at(pattern).get_node_shared_ptr())->cast_vector<float>()[0];
            };
            const float scale = value(p_pre_scale) * value(p_cap);

            ov::NodeVector created;
            const auto add = [&](const std::shared_ptr<ov::Node>& node) {
                created.push_back(node);
                return node;
            };
            ov::Output<ov::Node> mask = mask_in;
            if (ov::as_type_ptr<v0::Convert>(mask.get_node_shared_ptr()))
                mask = mask.get_node_shared_ptr()->input_value(0);
            if (mask.get_element_type() != type)
                mask = add(std::make_shared<v0::Convert>(mask, type));

            const auto sdpa =
                add(std::make_shared<v13::ScaledDotProductAttention>(q,
                                                                     k,
                                                                     v,
                                                                     mask,
                                                                     add(v0::Constant::create(type, {}, {scale})),
                                                                     false));
            auto out = add(std::make_shared<v1::Transpose>(sdpa, pm.at(p_order)));
            if (root->get_output_element_type(0) != type)
                out = add(std::make_shared<v0::Convert>(out, root->get_output_element_type(0)));

            ov::NodeVector matched;
            for (const auto& [pattern, output] : pm) {
                const auto& node = output.get_node_shared_ptr();
                if (!ov::as_type_ptr<v0::Constant>(node) && output != q && output != k && output != v &&
                    output != mask_in && std::find(matched.begin(), matched.end(), node) == matched.end())
                    matched.push_back(node);
            }
            ov::copy_runtime_info(matched, created);
            out->set_friendly_name(root->get_friendly_name());
            ov::replace_node(root, out);
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(p_root, "gguf::SoftCappedAttentionToSDPA"),
                         callback);
    }
};

// Largest attention head size across the stateful KV caches (the ReadValue last dim). The
// frontend emits f16 KV caches mirroring llama.cpp, but the CPU plugin defaults
// KV_CACHE_PRECISION to u8 (dynamic-quantized) -- faster and accurate enough for the common
// head sizes used by llama/qwen/phi3/gpt-oss (64-128). For large head sizes the u8
// quantization injects enough per-step error to compound across autoregressive decode into
// divergence and eventually NaN (observed on gemma4, global-attention head_size=512).
int64_t max_kv_cache_head_size(const std::shared_ptr<ov::Model>& model) {
    int64_t max_hs = 0;
    for (const auto& op : model->get_ops()) {
        if (!ov::as_type_ptr<ov::op::v6::ReadValue>(op)) {
            continue;
        }
        const auto& ps = op->get_output_partial_shape(0);
        if (ps.rank().is_static() && ps[ps.rank().get_length() - 1].is_static()) {
            max_hs = std::max(max_hs, ps[ps.rank().get_length() - 1].get_length());
        }
    }
    return max_hs;
}

// HF Gemma4 and llama.cpp look up media positions as padding.
ov::Output<ov::Node> pad_media_placeholders(const ov::Model& model, const ov::Output<ov::Node>& ids) {
    const auto& rt_info = model.get_rt_info();
    const auto it = rt_info.find(gguf_tokenizer_metadata_key());
    if (it == rt_info.end())
        return ids;
    const auto& config = it->second.as<std::shared_ptr<GGUFTokenizerMetadata>>()->config;
    const auto tokens = config.find("tokens");
    if (tokens == config.end() || !tokens->second.is<std::vector<std::string>>())
        return ids;
    const auto p = config.find("padding_token_id");
    if (p == config.end())
        return ids;
    int64_t pad;
    {
        OPENVINO_ASSERT(p->second.is<ov::Tensor>(), "[GGUF] padding_token_id must be a tensor");
        const auto& value = p->second.as<ov::Tensor>();
        OPENVINO_ASSERT(value.get_size() == 1 && value.get_element_type().is_integral_number(),
                        "[GGUF] padding_token_id must contain one integral value");
        pad = ov::op::v0::Constant(value).cast_vector<int64_t>().front();
        OPENVINO_ASSERT(pad >= 0 && static_cast<uint64_t>(pad) < tokens->second.as<std::vector<std::string>>().size(),
                        "[GGUF] padding_token_id is outside the vocabulary");
    }
    ov::Output<ov::Node> media;
    const auto& vocabulary = tokens->second.as<std::vector<std::string>>();
    for (size_t id = 0; id < vocabulary.size(); ++id) {
        if (vocabulary[id] != "<|image|>" && vocabulary[id] != "<|video|>" && vocabulary[id] != "<|audio|>")
            continue;
        auto match = make_shared<ov::op::v1::Equal>(ids, ov::op::v0::Constant::create(ov::element::i64, {}, {id}));
        media = media.get_node() ? make_shared<ov::op::v1::LogicalOr>(media, match)->output(0) : match->output(0);
    }
    if (!media.get_node())
        return ids;
    return make_shared<ov::op::v1::Select>(media, ov::op::v0::Constant::create(ov::element::i64, {}, {pad}), ids);
}

// Shape simplification copies the tag to replacements and input squeezes; the last tagged node is the output.
void publish_decoder_layer_outputs(const std::shared_ptr<ov::Model>& model) {
    std::map<int64_t, std::shared_ptr<ov::Node>> layers;
    std::unordered_map<std::string, size_t> names;
    const auto ops = model->get_ordered_ops();
    for (const auto& node : ops) {
        ++names[node->get_friendly_name()];
        auto& info = node->get_rt_info();
        if (const auto it = info.find(decoder_layer_output_key()); it != info.end()) {
            layers[it->second.as<int64_t>()] = node;
            info.erase(it);
        }
    }
    if (layers.empty())
        return;
    std::string json = "{\"layers\":{";
    for (const auto& [layer, node] : layers) {
        if (names[node->get_friendly_name()] != 1)
            node->set_friendly_name(decoder_layer_output_key() + "." + std::to_string(layer));
        json += (json.back() == '{' ? "\"" : ",\"") + std::to_string(layer) + "\":{\"producer\":\"" +
                node->get_friendly_name() + "\",\"output_index\":0}";
    }
    model->set_rt_info(json + "}}", "hidden_states_decoder_layers");
}

}  // namespace

bool AdaptToGenAI::run_on_model(const std::shared_ptr<ov::Model>& model) {
    using namespace ov::op;

    for (const auto& output : model->outputs()) {
        if (output.get_names().count("embeddings"))
            return false;
    }
    auto contract = read_model_contract(model);
    OPENVINO_ASSERT(contract.genai, "[GGUF] missing GenAI model contract");
    const auto genai = *contract.genai;
    if (!contract.supports_genai_adaptation.value_or(genai.enabled))
        return false;

    // Token count is optional: custom builders may leave it unused, so conversion prunes it.
    // The remaining inputs identify a GGUF graph that has not already been adapted.
    auto inp_tokens = find_parameter(model, "inp_tokens");
    auto inp_pos = find_parameter(model, "inp_pos");
    auto self_kq_mask = find_parameter(model, "self_kq_mask");
    auto token_len_per_seq = find_parameter(model, "token_len_per_seq");
    const bool has_recurrent_states = model->get_rt_info().count(gguf_recurrent_states_key()) != 0;
    const auto operations = model->get_ops();
    for (const auto& name : contract.sequence_outputs) {
        const auto result =
            std::find_if(model->get_results().begin(), model->get_results().end(), [&](const auto& output) {
                return has_output_name(output, name);
            });
        OPENVINO_ASSERT(result != model->get_results().end(), "[GGUF] missing declared sequence output ", name);
        const auto rank = (*result)->input_value(0).get_partial_shape().rank();
        OPENVINO_ASSERT(rank.is_static() && (rank.get_length() == 3 || rank.get_length() == 4),
                        "[GGUF] sequence output requires rank 3 or 4: ",
                        name);
    }
    const auto has_gated_delta_net = [&] {
        return std::any_of(operations.begin(), operations.end(), [](const auto& node) {
            return ov::is_type<internal::GatedDeltaNet>(node);
        });
    };
    const bool batchable_recurrent =
        has_recurrent_states && (contract.batchable_recurrent ? *contract.batchable_recurrent : has_gated_delta_net());
    const bool recurrent_only = !inp_pos && !self_kq_mask && has_recurrent_states;
    if (!inp_tokens || (!recurrent_only && !self_kq_mask)) {
        return false;
    }

    OPENVINO_ASSERT(genai.causal_attention || !find_parameter(model, "self_kq_mask_swa") ||
                        !model->get_rt_info().count(gguf_swa_window_key()),
                    "[GGUF] noncausal sliding-window attention is not supported by GenAI adaptation");

    std::vector<std::pair<std::shared_ptr<v0::Result>, ModelContract::GenAIContract::AuxiliaryOutput>>
        auxiliary_outputs;
    for (const auto& output : genai.auxiliary_outputs) {
        std::shared_ptr<v0::Result> found;
        for (const auto& result : model->get_results()) {
            if (!result->input_value(0).get_names().count(output.source_tensor))
                continue;
            OPENVINO_ASSERT(!found, "[GGUF] ambiguous GenAI output port ", output.source_tensor);
            found = result;
        }
        OPENVINO_ASSERT(found && found != model->get_results().front(),
                        "[GGUF] missing GenAI auxiliary output port ",
                        output.source_tensor);
        auxiliary_outputs.emplace_back(found, output);
    }

    std::vector<std::shared_ptr<v0::Parameter>> preserved_inputs;
    for (const auto& input : genai.preserved_inputs) {
        auto parameter = find_parameter(model, input);
        OPENVINO_ASSERT(parameter, "[GGUF] missing preserved GenAI input ", input);
        if (std::find(preserved_inputs.begin(), preserved_inputs.end(), parameter) == preserved_inputs.end())
            preserved_inputs.push_back(std::move(parameter));
    }

    // Token-only lookups move to the embedding model. FixEmbdAxis replaces them, keeping names.
    std::string embedding_name, per_layer_name;
    int64_t per_layer_count = 0;
    if (m_mode != InputMode::IDS_TO_LOGITS) {
        for (const auto& node : operations) {
            const auto& rt_info = node->get_rt_info();
            if (rt_info.count("gguf.token_embedding")) {
                OPENVINO_ASSERT(embedding_name.empty(), "[GGUF] ambiguous token embedding boundary");
                embedding_name = node->get_friendly_name();
            }
            if (const auto it = rt_info.find("gguf.per_layer_token_embedding"); it != rt_info.end()) {
                OPENVINO_ASSERT(per_layer_name.empty(), "[GGUF] ambiguous per-layer token embedding boundary");
                per_layer_name = node->get_friendly_name();
                per_layer_count = it->second.as<int64_t>();
            }
        }
        if (embedding_name.empty() || per_layer_name.empty()) {
            const auto legacy =
                resolve_legacy_embedding_boundaries(model, embedding_name.empty(), per_layer_name.empty());
            if (legacy.token)
                embedding_name = legacy.token->get_friendly_name();
            if (legacy.per_layer) {
                per_layer_name = legacy.per_layer->get_friendly_name();
                per_layer_count = legacy.per_layer_count;
            }
        }
        OPENVINO_ASSERT(!embedding_name.empty(), "[GGUF] missing native token embedding boundary");
    }

    // Must run while these patterns can still structurally identify "embd" and the
    // inp_out_ids-rooted row-selection call sites.
    ov::pass::Manager self_correcting_axis_manager;
    self_correcting_axis_manager.register_pass<DropInpOutIdsRowSelect>();
    self_correcting_axis_manager.register_pass<FixEmbdAxis>();
    if (!m_keep_attention_soft_cap)
        self_correcting_axis_manager.register_pass<SoftCappedAttentionToSDPA>();
    self_correcting_axis_manager.run_passes(model);
    // Conversion can propagate the consumed marker to helper nodes.
    for (const auto& node : model->get_ops())
        node->get_rt_info().erase(genai_soft_cap_removal_rt_key);
    if (const auto inp_out_ids = find_parameter(model, "inp_out_ids")) {
        for (const auto& op : model->get_ordered_ops()) {
            for (const auto& input : op->input_values())
                OPENVINO_ASSERT(input.get_node() != inp_out_ids.get(),
                                "[GGUF] unsupported inp_out_ids row selection in ",
                                op->get_friendly_name());
        }
    }

    // Hashed n-gram embeddings (Qwen4) read the token history from a state. In
    // EMBEDS_TO_LOGITS mode, or when a split is requested, they move to a lookup model with
    // explicit history IO, as exported by optimum-intel: input_ids [B,T] and ngram_history
    // [B,n-1] (absolute ids, EOS for a new sequence) -> ngram_embeddings [B,T,1,W] and
    // new_ngram_history. The language model takes ngram_embeddings instead.
    std::shared_ptr<v0::Parameter> ngram_embeddings;
    if (m_mode == InputMode::EMBEDS_TO_LOGITS || m_split_ngram_embeddings) {
        for (const auto& node : model->get_ops()) {
            const auto gather = token_embedding_lookup(node);
            const auto indices = gather ? token_derived_indices(gather) : nullptr;
            if (!indices)
                continue;
            OPENVINO_ASSERT(!m_ngram_embedding_model, "[GGUF] more than one hashed n-gram embedding lookup");
            const auto heads = indices->get_rt_info().at("gguf.token_indices").as<int64_t>();
            const auto row_width = node->get_output_partial_shape(0)[3];
            OPENVINO_ASSERT(row_width.is_static(), "[GGUF] n-gram embedding rows require a static width");
            const int64_t width = heads * row_width.get_length();
            // The absolute history and the state that feeds it.
            std::shared_ptr<ov::Node> history;
            int64_t offset = 0;
            std::optional<int64_t> padding_token;
            std::vector<std::shared_ptr<ov::Node>> pending{indices};
            std::unordered_set<ov::Node*> visited;
            while (!pending.empty() && (!history || !padding_token)) {
                auto current = pending.back();
                pending.pop_back();
                if (!visited.insert(current.get()).second)
                    continue;
                const auto& info = current->get_rt_info();
                if (const auto it = info.find("gguf.token_history_offset"); !history && it != info.end()) {
                    history = current;
                    offset = it->second.as<int64_t>();
                }
                if (const auto padding = info.find("gguf.padding_token_id"); !padding_token && padding != info.end())
                    padding_token = padding->second.as<int64_t>();
                for (const auto& input : current->input_values())
                    pending.push_back(input.get_node_shared_ptr());
            }
            OPENVINO_ASSERT(history, "[GGUF] n-gram embedding lookup without a token history");
            OPENVINO_ASSERT(padding_token, "[GGUF] n-gram embedding lookup without a padding token");
            std::shared_ptr<v6::ReadValue> read;
            for (auto source = history->input_value(0).get_node_shared_ptr(); source && !read;) {
                read = ov::as_type_ptr<v6::ReadValue>(source);
                source = source->get_input_size() ? source->input_value(0).get_node_shared_ptr() : nullptr;
            }
            OPENVINO_ASSERT(read, "[GGUF] n-gram token history is not a state");
            std::shared_ptr<ov::op::util::AssignBase> assign;
            for (const auto& sink : model->get_sinks()) {
                const auto candidate = ov::as_type_ptr<ov::op::util::AssignBase>(sink);
                if (candidate && candidate->get_variable_id() == read->get_variable_id())
                    assign = candidate;
            }
            OPENVINO_ASSERT(assign, "[GGUF] n-gram token history has no update");
            const auto context = read->get_output_partial_shape(0)[1];

            auto history_ids = make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, context});
            name_output(history_ids, "ngram_history");
            history->output(0).replace(make_shared<v0::Convert>(history_ids, ov::element::i32)->output(0));
            auto new_history = make_shared<v1::Add>(make_shared<v0::Convert>(assign->input_value(0), ov::element::i64),
                                                    v0::Constant::create(ov::element::i64, {}, {offset}));
            auto rows = make_shared<v1::Reshape>(
                node,
                v0::Constant::create(ov::element::i64, {4}, {int64_t{0}, int64_t{-1}, int64_t{1}, width}),
                true);
            auto extracted = make_shared<ov::Model>(ov::OutputVector{rows, new_history},
                                                    ov::ParameterVector{inp_tokens, history_ids})
                                 ->clone();
            auto ids = make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
            name_output(ids, "input_ids");
            auto old_ids = extracted->get_parameters().front();
            old_ids->output(0).replace(make_shared<v0::Unsqueeze>(make_shared<v0::Convert>(ids, ov::element::i32),
                                                                  v0::Constant::create(ov::element::i64, {2}, {0, 1}))
                                           ->output(0));
            extracted->remove_parameter(old_ids);
            extracted->add_parameters({ids});
            extracted->output(0).get_tensor().set_names({"ngram_embeddings"});
            extracted->output(1).get_tensor().set_names({"new_ngram_history"});
            extracted->validate_nodes_and_infer_types();
            // The token that fills the history of a new sequence.
            extracted->set_rt_info(*padding_token, "ngram_padding_token_id");
            m_ngram_embedding_model = extracted;

            auto embeddings =
                make_shared<v0::Parameter>(node->get_output_element_type(0), ov::PartialShape{-1, -1, 1, width});
            ngram_embeddings = embeddings;
            name_output(embeddings, "ngram_embeddings");
            node->output(0).replace(
                make_shared<v1::Reshape>(
                    embeddings,
                    v0::Constant::create(ov::element::i64,
                                         {4},
                                         {int64_t{0}, int64_t{1}, int64_t{-1}, row_width.get_length()}),
                    true)
                    ->output(0));
            model->remove_sink(assign);
            model->remove_variable(read->get_variable());
            break;
        }
    }

    std::shared_ptr<v0::Parameter> inputs_embeds, per_layer_inputs;
    const auto hidden_name =
        genai.attention_context_input.empty() ? std::string{"hidden_states"} : genai.attention_context_input;
    auto native_hidden = find_parameter(model, hidden_name);
    std::shared_ptr<v0::Parameter> hidden_states;
    if (native_hidden && std::find(contract.sequence_inputs.begin(), contract.sequence_inputs.end(), hidden_name) ==
                             contract.sequence_inputs.end()) {
        OPENVINO_ASSERT(native_hidden->get_partial_shape().rank() == 4,
                        "[GGUF] native hidden-state input must have rank 4");
        const auto width = native_hidden->get_partial_shape()[3];
        hidden_states = make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, width});
        name_output(hidden_states, "hidden_states");
        native_hidden->output(0).replace(
            make_shared<v0::Unsqueeze>(hidden_states, v0::Constant::create(ov::element::i64, {1}, {1}))->output(0));
    }
    if (m_mode != InputMode::IDS_TO_LOGITS) {
        // rt_info can propagate to helper nodes, so rediscover the lookups by name.
        const auto find_boundary = [&](const std::string& name) {
            std::shared_ptr<ov::Node> found;
            for (const auto& node : model->get_ops()) {
                if (node->get_friendly_name() == name) {
                    OPENVINO_ASSERT(!found, "[GGUF] ambiguous embedding boundary ", name);
                    found = node;
                }
            }
            OPENVINO_ASSERT(found, "[GGUF] missing embedding boundary ", name);
            return found;
        };
        // Both lookups are [batch, 1, tokens, width].
        auto axis_1 = v0::Constant::create(ov::element::i64, {1}, {1});
        auto embedding = find_boundary(embedding_name);
        const auto width = embedding->get_output_partial_shape(0)[3].get_length();
        // Clone each lookup graph before rewiring the language model. Constants retain shared buffers.
        const auto extract = [&](const ov::Output<ov::Node>& lookup, const std::string& name, bool pad_media) {
            ov::ParameterVector parameters;
            std::unordered_set<const ov::Node*> visited;
            const auto collect = [&](const auto& self, const std::shared_ptr<ov::Node>& node) -> void {
                if (!visited.insert(node.get()).second)
                    return;
                if (auto parameter = ov::as_type_ptr<v0::Parameter>(node))
                    parameters.push_back(parameter);
                for (const auto& input : node->input_values())
                    self(self, input.get_node_shared_ptr());
            };
            collect(collect, lookup.get_node_shared_ptr());
            auto extracted = make_shared<ov::Model>(ov::OutputVector{lookup}, parameters)->clone();
            extracted->get_rt_info() = model->get_rt_info();
            auto ids = make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
            name_output(ids, "input_ids");
            auto lookup_ids = pad_media ? pad_media_placeholders(*model, ids) : ids->output(0);
            auto ids4 = make_shared<v0::Unsqueeze>(make_shared<v0::Convert>(lookup_ids, ov::element::i32),
                                                   v0::Constant::create(ov::element::i64, {2}, {0, 1}));
            auto old_ids = find_parameter(extracted, "inp_tokens");
            OPENVINO_ASSERT(old_ids, "[GGUF] extracted embedding lookup requires token IDs");
            old_ids->output(0).replace(ids4->output(0));
            extracted->remove_parameter(old_ids);
            extracted->add_parameters({ids});
            extracted->output(0).get_tensor().set_names({name});
            extracted->validate_nodes_and_infer_types();
            return extracted;
        };
        m_embedding_model = extract(make_shared<v0::Squeeze>(embedding, axis_1), "inputs_embeds", false);
        auto per_layer = per_layer_name.empty() ? nullptr : find_boundary(per_layer_name);
        int64_t per_layer_width = 0;
        if (per_layer) {
            const auto total = per_layer->get_output_partial_shape(0)[3].get_length();
            OPENVINO_ASSERT(per_layer_count > 0 && total % per_layer_count == 0,
                            "[GGUF] per-layer token embedding width does not match its layer count");
            per_layer_width = total / per_layer_count;
            // [batch, tokens, layers, width], as in optimum-intel.
            m_per_layer_embedding_model =
                extract(make_shared<v1::Reshape>(
                            make_shared<v0::Squeeze>(per_layer, axis_1),
                            v0::Constant::create(ov::element::i64,
                                                 {4},
                                                 {int64_t{0}, int64_t{0}, per_layer_count, per_layer_width}),
                            true),
                        "per_layer_inputs",
                        true);
        }
        inputs_embeds = make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, width});
        name_output(inputs_embeds, "inputs_embeds");
        auto lifted = make_shared<v0::Unsqueeze>(inputs_embeds, v0::Constant::create(ov::element::i64, {1}, {1}));
        embedding->output(0).replace(lifted->output(0));
        if (per_layer) {
            per_layer_inputs = make_shared<v0::Parameter>(per_layer->get_output_element_type(0),
                                                          ov::PartialShape{-1, -1, per_layer_count, per_layer_width});
            name_output(per_layer_inputs, "per_layer_inputs");
            // Lift like inputs_embeds; PA feeds [tokens, 1, layers, width].
            auto flat = make_shared<v1::Reshape>(per_layer_inputs,
                                                 v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}),
                                                 true);
            per_layer->output(0).replace(make_shared<v0::Unsqueeze>(flat, axis_1)->output(0));
        }
    }

    std::shared_ptr<v0::Parameter> deepstack_visual;
    std::shared_ptr<v0::Parameter> visual_mask;
    if (inputs_embeds) {
        if (auto deepstack = find_parameter(model, "deepstack_embeds")) {
            auto axis_0 = v0::Constant::create(ov::element::i64, {1}, {0});
            const auto count = deepstack->get_partial_shape()[1].get_length();
            const auto width = deepstack->get_partial_shape()[3].get_length();
            deepstack_visual = make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{count, -1, width});
            visual_mask = make_shared<v0::Parameter>(ov::element::boolean, ov::PartialShape{-1, -1});
            name_output(deepstack_visual, "deepstack_visual_embeds");
            name_output(visual_mask, "visual_pos_masks");
            auto dimensions = get_dimensions(inputs_embeds, {0, 1});
            auto total =
                make_shared<v1::ReduceProd>(dimensions, v0::Constant::create(ov::element::i64, {1}, {0}), false);
            auto target =
                make_shared<v0::Concat>(ov::OutputVector{v0::Constant::create(ov::element::i64, {1}, {count}),
                                                         make_shared<v0::Unsqueeze>(total, axis_0),
                                                         v0::Constant::create(ov::element::i64, {1}, {width})},
                                        0);
            auto empty = make_shared<v3::Broadcast>(v0::Constant::create(ov::element::f32, {}, {0}), target);
            auto mask = make_shared<v1::Reshape>(visual_mask, v0::Constant::create(ov::element::i64, {1}, {-1}), false);
            auto locations = make_shared<v3::NonZero>(mask, ov::element::i64);
            auto indices = make_shared<v1::Transpose>(locations, v0::Constant::create(ov::element::i64, {2}, {1, 0}));
            auto token_major =
                make_shared<v1::Transpose>(empty, v0::Constant::create(ov::element::i64, {3}, {1, 0, 2}));
            auto updates =
                make_shared<v1::Transpose>(deepstack_visual, v0::Constant::create(ov::element::i64, {3}, {1, 0, 2}));
            auto media_count = get_dimensions(indices, {0});
            auto valid_updates = make_shared<v8::Slice>(updates,
                                                        v0::Constant::create(ov::element::i64, {1}, {0}),
                                                        media_count,
                                                        v0::Constant::create(ov::element::i64, {1}, {1}),
                                                        axis_0);
            auto scattered = make_shared<v3::ScatterNDUpdate>(token_major, indices, valid_updates);
            auto batched_shape = make_shared<v0::Concat>(
                ov::OutputVector{dimensions, v0::Constant::create(ov::element::i64, {2}, {count, width})},
                0);
            auto batched = make_shared<v1::Reshape>(scattered, batched_shape, false);
            auto layer_major =
                make_shared<v1::Transpose>(batched, v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
            deepstack->output(0).replace(layer_major->output(0));
        }
    } else if (auto deepstack = find_parameter(model, "deepstack_embeds")) {
        const auto count = deepstack->get_partial_shape()[1].get_length();
        const auto width = deepstack->get_partial_shape()[3].get_length();
        auto tokens = find_parameter(model, "inp_tokens");
        OPENVINO_ASSERT(tokens, "[GGUF] DeepStack text mode requires token IDs");
        auto token_count = get_dimensions(tokens, {3});
        auto target =
            make_shared<v0::Concat>(ov::OutputVector{v0::Constant::create(ov::element::i64, {2}, {int64_t{1}, count}),
                                                     token_count,
                                                     v0::Constant::create(ov::element::i64, {1}, {width})},
                                    0);
        deepstack->output(0).replace(
            make_shared<v3::Broadcast>(v0::Constant::create(ov::element::f32, {}, {0}), target)->output(0));
    }
    if (inputs_embeds)
        contract = read_model_contract(model, inputs_embeds->get_partial_shape()[2].get_length());

    // ---- new genai inputs: input_ids / attention_mask / position_ids [b, seq] i64 ----
    // Recurrent state buffers currently hold one sequence. Keep that constraint explicit.
    auto input_ids = make_shared<v0::Parameter>(
        ov::element::i64,
        (has_recurrent_states && !batchable_recurrent) ? ov::PartialShape{1, -1} : ov::PartialShape{-1, -1});
    name_output(input_ids, "input_ids");
    auto attention_mask = make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    name_output(attention_mask, "attention_mask");
    const bool three_section_positions =
        genai.position_layout == ModelContract::GenAIContract::PositionLayout::THREE_AXIS;
    const bool multimodal_positions =
        m_mode == InputMode::EMBEDS_TO_LOGITS && model->get_rt_info().count(gguf_imrope_key());
    auto position_ids = make_shared<v0::Parameter>(
        ov::element::i64,
        multimodal_positions ? ov::PartialShape{three_section_positions ? 3 : 4, -1, -1} : ov::PartialShape{-1, -1});
    name_output(position_ids, "position_ids");
    std::shared_ptr<v0::Parameter> token_type_ids;
    // A builder-visible row type (inp_token_types) is fed from token_type_ids in both input modes.
    auto inp_token_types = find_parameter(model, "inp_token_types");
    if (inp_token_types || (inputs_embeds && contract.image_attention != ModelContract::ImageAttentionMode::CAUSAL)) {
        token_type_ids = make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
        name_output(token_type_ids, "token_type_ids");
    }

    // beam_idx (i32 [D]) is added by the make-stateful pass, next to the Gather that reads it; genai
    // sets it via set_tensor("beam_idx"). Keep that Parameter so its wiring is preserved. Its absence
    // means the model is not stateful, which the genai contract requires.
    auto beam_idx = find_parameter(model, "beam_idx");
    OPENVINO_ASSERT(beam_idx || ((recurrent_only || batchable_recurrent) && !model->get_variables().empty()),
                    "[gguf] AdaptToGenAI: model has no 'beam_idx' input, so it is not stateful. "
                    "Register a make-stateful transformation extension (e.g. "
                    "ov::frontend::gguf::pass::MakeStateful) before converting.");
    if (!beam_idx) {
        // GenAI sets beam_idx even for greedy decoding. Pure recurrent models have one fixed state
        // slot; batchable states (all of them, when no KV cache is written through SetRows) follow it.
        beam_idx = make_shared<v0::Parameter>(ov::element::i32,
                                              batchable_recurrent ? ov::PartialShape{-1} : ov::PartialShape{1});
        name_output(beam_idx, "beam_idx");
        model->add_parameters({beam_idx});
    }

    // ---- token_len_per_seq = number of tokens in input_ids -> [1] ----
    // The token count is the ELEMENT COUNT of input_ids, not any single dimension of it. genai feeds
    // [batch, seq] (batch == 1), but SDPAToPagedAttention rewrites this Parameter to rank-1 [tokens]
    // and splices an Unsqueeze(axis=1) in front of its consumers, making it [tokens, 1]. Reading
    // dim 1 would then yield 1 for every prompt, collapsing the causal mask and the logits to a
    // single token; reading dim 0 breaks the un-rewritten case. ReduceProd is correct under both.
    ov::Output<ov::Node> ids_shape = inputs_embeds ? get_dimensions(inputs_embeds, {0, 1})
                                                   : make_shared<v3::ShapeOf>(input_ids, ov::element::i64)->output(0);
    auto reduce_axis_0 = v0::Constant::create(ov::element::i64, {1}, {0});
    auto seq_len = make_shared<v1::ReduceProd>(ids_shape, reduce_axis_0, true);
    ov::Output<ov::Node> attention_shape = ids_shape;
    if (!genai.attention_context_input.empty()) {
        auto context = find_parameter(model, genai.attention_context_input);
        OPENVINO_ASSERT(context, "[GGUF] missing attention context input ", genai.attention_context_input);
        OPENVINO_ASSERT(context == native_hidden && hidden_states,
                        "[GGUF] attention context requires a hidden-state input");
        auto context_len = get_dimensions(hidden_states, {1});
        attention_shape =
            make_shared<v0::Concat>(ov::OutputVector{gather_dims(ids_shape, {0}),
                                                     make_shared<v1::Add>(gather_dims(ids_shape, {1}), context_len)},
                                    0);
        seq_len = make_shared<v1::ReduceProd>(attention_shape, reduce_axis_0, true);
    }
    if (token_len_per_seq)
        token_len_per_seq->output(0).replace(seq_len->output(0));

    // The two gguf rank-4 input kinds carry the (batch, tokens) pair on different axes, so they get
    // different lifts. Both are written so the genai Parameter's own leading dims flow through
    // instead of being replaced by literals -- that is the whole mechanism by which one graph serves
    // both attention backends (see the layout note on the class).
    //
    // INDEX vectors (inp_tokens, inp_out_ids): consumed by get_rows, which squeezes the two leading
    // axes and gathers rows. The gathered result inherits the indices' trailing 2D shape, so the
    // indices must present exactly the Parameter's own [batch, seq]: prepend two 1s.
    //   SDPA: [1,1,1,tokens] -> squeeze -> [1,tokens] -> embd [1,tokens,n_embd]
    //   PA  : [1,1,tokens,1] -> squeeze -> [tokens,1] -> embd [tokens,1,n_embd]
    auto ones_1_1 = v0::Constant::create(ov::element::i64, {2}, {1, 1});
    const auto shape_1_1_batch_seq = make_shared<v0::Concat>(ov::OutputVector{ones_1_1, ids_shape}, 0);

    // ACTIVATION-like inputs (inp_pos): consumed by make_sin_cos, which transposes {0,3,1,2} to put
    // the token axis at 1, yielding cos/sin [batch, tokens, 1, n_rot/2] that broadcast against the
    // roped [batch, heads, tokens, head_size]. special_zero's 0 copies dim 0 and -1 absorbs the rest.
    //   SDPA: [1,1,1,tokens] -> cos/sin [1,tokens,1,half]
    //   PA  : [tokens,1,1,1] -> cos/sin [tokens,1,1,half], which broadcasts against [tokens,H,1,S]
    const auto shape_keep0_1_1_rest = v0::Constant::create(ov::element::i64, {4}, {0, 1, 1, -1});

    auto tokens_i32 = make_shared<v0::Convert>(input_ids, ov::element::i32);
    auto tokens_4d = make_shared<v1::Reshape>(tokens_i32, shape_1_1_batch_seq, false);
    inp_tokens->output(0).replace(tokens_4d->output(0));
    if (inp_token_types) {
        auto types_i32 = make_shared<v0::Convert>(token_type_ids, ov::element::i32);
        inp_token_types->output(0).replace(make_shared<v1::Reshape>(types_i32, shape_1_1_batch_seq, false)->output(0));
    }

    ov::Output<ov::Node> pos_i32 = make_shared<v0::Convert>(position_ids, ov::element::i32);
    if (multimodal_positions) {
        if (three_section_positions) {
            auto first_section = make_shared<v8::Slice>(pos_i32,
                                                        v0::Constant::create(ov::element::i64, {1}, {0}),
                                                        v0::Constant::create(ov::element::i64, {1}, {1}),
                                                        v0::Constant::create(ov::element::i64, {1}, {1}),
                                                        v0::Constant::create(ov::element::i64, {1}, {0}));
            auto zeros = make_shared<v3::Broadcast>(v0::Constant::create(ov::element::i32, {}, {0}),
                                                    make_shared<v3::ShapeOf>(first_section));
            pos_i32 = make_shared<v0::Concat>(ov::OutputVector{pos_i32, zeros}, 0);
        } else {
            // Move the sequence section behind the three spatial sections.
            pos_i32 = make_shared<v8::Gather>(pos_i32,
                                              v0::Constant::create(ov::element::i64, {4}, {1, 2, 3, 0}),
                                              v0::Constant::create(ov::element::i64, {}, {0}));
        }
        // Preserve section-major positions within each sequence. PA moves tokens to
        // the leading activation axis, so each token then carries its four sections.
        auto section_shape =
            make_shared<v0::Concat>(ov::OutputVector{v0::Constant::create(ov::element::i64, {1}, {4}), ids_shape}, 0);
        pos_i32 = make_shared<v1::Transpose>(make_shared<v1::Reshape>(pos_i32, section_shape, false),
                                             v0::Constant::create(ov::element::i64, {3}, {1, 0, 2}));
    } else if (model->get_rt_info().count(gguf_imrope_key())) {
        auto zeros = make_shared<v3::Broadcast>(v0::Constant::create(ov::element::i32, {}, {0}),
                                                make_shared<v3::ShapeOf>(pos_i32));
        pos_i32 = make_shared<v0::Concat>(
            ov::OutputVector{pos_i32, pos_i32, pos_i32, three_section_positions ? zeros->output(0) : pos_i32},
            1);
    }
    auto pos_4d = make_shared<v1::Reshape>(pos_i32, shape_keep0_1_1_rest, true);
    if (inp_pos)
        inp_pos->output(0).replace(pos_4d->output(0));

    // Build one mask per sequence. Token positions exclude left padding, so keys
    // use cumulative non-padding positions rather than their physical column index.
    auto am_shape = make_shared<v3::ShapeOf>(attention_mask, ov::element::i64);
    auto kv_len = gather_dims(am_shape, {1});
    auto batch_len = gather_dims(ids_shape, {0});
    auto query_len = gather_dims(attention_shape, {1});
    // Cached tokens precede the current chunk in attention_mask.
    auto past_len = make_shared<v1::Subtract>(kv_len, query_len);
    auto one_1 = v0::Constant::create(ov::element::i64, {1}, {1});
    auto axis_1 = v0::Constant::create(ov::element::i64, {}, {1});
    auto one_i32 = v0::Constant::create(ov::element::i32, {}, {1});
    auto zero_f = v0::Constant::create(ov::element::f32, {}, {0.f});
    auto neg_f = v0::Constant::create(ov::element::f32, {}, {NEG_INF});
    const auto query_shape = make_shared<v0::Concat>(ov::OutputVector{batch_len, query_len, one_1}, 0);
    const auto key_shape = make_shared<v0::Concat>(ov::OutputVector{batch_len, one_1, kv_len}, 0);
    auto as_query_col = [&](const ov::Output<ov::Node>& value) {
        return make_shared<v1::Reshape>(value, query_shape, false);
    };
    auto as_key_row = [&](const ov::Output<ov::Node>& value) {
        return make_shared<v1::Reshape>(value, key_shape, false);
    };
    auto key_positions = make_shared<v1::Subtract>(
        make_shared<v0::CumSum>(make_shared<v0::Convert>(attention_mask, ov::element::i32), axis_1),
        one_i32);
    ov::Output<ov::Node> q_pos = make_shared<v0::Convert>(position_ids, ov::element::i32);
    if (multimodal_positions || !genai.attention_context_input.empty()) {
        // Spatial coordinates can repeat or decrease; causality follows token order.
        q_pos = make_shared<v8::Slice>(key_positions, past_len, kv_len, one_1, one_1);
    } else {
        // Callers may number positions from any origin (HF Gemma3 VLMs start at 1). Align the last
        // query, which left padding never covers, with its key so masks ignore a constant offset.
        auto minus_one = v0::Constant::create(ov::element::i64, {1}, {-1});
        auto end = v0::Constant::create(ov::element::i64, {1}, {std::numeric_limits<int64_t>::max()});
        auto last_query = make_shared<v8::Slice>(q_pos, minus_one, end, one_1, one_1);
        auto last_key = make_shared<v8::Slice>(key_positions, minus_one, end, one_1, one_1);
        q_pos = make_shared<v1::Add>(q_pos, make_shared<v1::Subtract>(last_key, last_query));
    }
    auto q_pos_col = as_query_col(q_pos);
    auto k_row = as_key_row(key_positions);
    auto to_mask_4d = [&](const ov::Output<ov::Node>& predicate) {
        return make_shared<v0::Unsqueeze>(make_shared<v1::Select>(predicate, zero_f, neg_f), one_1);
    };
    const auto causal = make_shared<v1::LessEqual>(k_row, q_pos_col);
    ov::Output<ov::Node> allowed =
        !genai.causal_attention ? make_shared<v3::Broadcast>(v0::Constant::create(ov::element::boolean, {}, {true}),
                                                             make_shared<v3::ShapeOf>(causal))
                                      ->output(0)
                                : causal->output(0);
    ov::Output<ov::Node> same_image;
    ov::Output<ov::Node> causal_or_query_image = causal;
    ov::Output<ov::Node> causal_or_key_image = causal;
    ov::Output<ov::Node> causal_or_same_group = causal;
    if (token_type_ids) {
        // Only patches within the same current image can attend bidirectionally.
        auto zeros = make_shared<v3::Broadcast>(v0::Constant::create(ov::element::i64, {}, {0}),
                                                make_shared<v0::Concat>(ov::OutputVector{batch_len, past_len}, 0));
        auto key_types = make_shared<v0::Concat>(ov::OutputVector{zeros, token_type_ids}, 1);
        auto non_image = make_shared<v1::Equal>(key_types, v0::Constant::create(ov::element::i64, {}, {0}));
        auto groups = make_shared<v0::CumSum>(make_shared<v0::Convert>(non_image, ov::element::i64), axis_1);
        auto query_groups = make_shared<v8::Slice>(groups, past_len, kv_len, one_1, one_1);
        auto same_group = make_shared<v1::Equal>(as_query_col(query_groups), as_key_row(groups));
        auto one = v0::Constant::create(ov::element::i64, {}, {1});
        auto query_image = make_shared<v1::Equal>(as_query_col(token_type_ids), one);
        auto key_image = make_shared<v1::Equal>(as_key_row(key_types), one);
        auto images = make_shared<v1::LogicalAnd>(query_image, key_image);
        same_image = make_shared<v1::LogicalAnd>(same_group, images);
        allowed = make_shared<v1::LogicalOr>(allowed, same_image);
        causal_or_query_image = make_shared<v1::LogicalOr>(causal, query_image);
        causal_or_key_image = make_shared<v1::LogicalOr>(causal, key_image);
        causal_or_same_group = make_shared<v1::LogicalOr>(causal, same_group);
    }
    auto valid_keys =
        make_shared<v1::NotEqual>(as_key_row(attention_mask), v0::Constant::create(ov::element::i64, {}, {0}));
    allowed = make_shared<v1::LogicalAnd>(allowed, valid_keys);
    auto mask_4d = to_mask_4d(allowed);
    if (self_kq_mask) {
        const bool causal_global =
            token_type_ids && contract.image_attention == ModelContract::ImageAttentionMode::SLIDING_ONLY;
        auto global_mask = causal_global ? to_mask_4d(make_shared<v1::LogicalAnd>(causal, valid_keys)) : mask_4d;
        self_kq_mask->output(0).replace(global_mask->output(0));
    }

    std::shared_ptr<v1::Select> sliding_mask;
    if (auto self_kq_mask_swa = find_parameter(model, "self_kq_mask_swa")) {
        ov::Output<ov::Node> swa_mask_4d = mask_4d->output(0);
        const auto& rt_info = model->get_rt_info();
        const auto swa_it = rt_info.find(gguf_swa_window_key());
        if (swa_it != rt_info.end()) {
            const auto window = swa_it->second.as<int64_t>();
            auto offset = v0::Constant::create(ov::element::i32, ov::Shape{}, {-static_cast<int32_t>(window)});
            auto query_positions = make_shared<v0::Unsqueeze>(q_pos_col, one_1);
            ov::Output<ov::Node> window_key_positions = make_shared<v0::Unsqueeze>(k_row, one_1);
            if (token_type_ids) {
                // Same-image keys bypass the window, matching Optimum-intel and existing PA semantics.
                window_key_positions = make_shared<v1::Select>(make_shared<v0::Unsqueeze>(same_image, one_1),
                                                               query_positions,
                                                               window_key_positions);
            }
            auto within_window =
                make_shared<v1::Greater>(window_key_positions, make_shared<v1::Add>(query_positions, offset));
            // Distribute causal OR image-group conditions into the exported-model PA mask pattern.
            auto mask =
                make_shared<v13::BitwiseAnd>(make_shared<v0::Unsqueeze>(causal_or_query_image, one_1), within_window);
            mask = make_shared<v13::BitwiseAnd>(mask, make_shared<v0::Unsqueeze>(causal_or_key_image, one_1));
            mask = make_shared<v13::BitwiseAnd>(make_shared<v0::Unsqueeze>(causal_or_same_group, one_1), mask);
            mask = make_shared<v13::BitwiseAnd>(mask, make_shared<v0::Unsqueeze>(valid_keys, one_1));
            auto shape = make_shared<v0::Concat>(ov::OutputVector{batch_len, one_1, query_len, kv_len}, 0);
            auto broadcast = make_shared<v3::Broadcast>(mask, shape);
            sliding_mask = make_shared<v1::Select>(broadcast, zero_f, neg_f);
            swa_mask_4d = sliding_mask;
        }
        self_kq_mask_swa->output(0).replace(swa_mask_4d);
    }
    if (sliding_mask) {
        // Move mask precision conversion into Select so the existing PA matcher can recognize it.
        for (const auto& node : model->get_ops()) {
            const auto convert = ov::as_type_ptr<v0::Convert>(node);
            if (!convert)
                continue;
            auto source = convert->input_value(0).get_node_shared_ptr();
            ov::NodeVector slices;
            while (ov::is_type<v8::Slice>(source)) {
                slices.push_back(source);
                source = source->input_value(0).get_node_shared_ptr();
            }
            if (source != sliding_mask)
                continue;
            const auto type = convert->get_destination_type();
            ov::Output<ov::Node> mask = make_shared<v1::Select>(sliding_mask->input_value(0),
                                                                v0::Constant::create(type, {}, {0}),
                                                                v0::Constant::create(type, {}, {NEG_INF}));
            for (auto it = slices.rbegin(); it != slices.rend(); ++it) {
                auto inputs = (*it)->input_values();
                inputs[0] = mask;
                mask = (*it)->clone_with_new_inputs(inputs);
            }
            ov::replace_output_update_name(convert->output(0), mask);
        }
    }

    // Token consumers that require a specific id at left-padded positions (hashed n-grams). They
    // remain here whenever the n-gram lookup stays in the model (IDS and text-embedding modes).
    for (const auto& node : model->get_ops()) {
        const auto it = node->get_rt_info().find("gguf.padding_token_id");
        if (it == node->get_rt_info().end())
            continue;
        auto current = make_shared<v8::Slice>(attention_mask, past_len, kv_len, one_1, one_1);
        auto ids =
            make_shared<v1::Select>(make_shared<v1::Equal>(current, v0::Constant::create(ov::element::i64, {}, {0})),
                                    v0::Constant::create(ov::element::i64, {}, {it->second.as<int64_t>()}),
                                    input_ids);
        auto ids_4d =
            make_shared<v1::Reshape>(make_shared<v0::Convert>(ids, ov::element::i32), shape_1_1_batch_seq, false);
        node->input(0).replace_source_output(ids_4d);
    }

    if (batchable_recurrent) {
        const auto& states = model->get_rt_info().at(gguf_recurrent_states_key()).as<std::vector<std::string>>();
        // Left-padding must not seed the causal convolution with padding embeddings. The
        // Slice -> Unsqueeze -> Convert order matches the gate EliminateConvPaddingMaskGating
        // removes for packed PagedAttention sequences.
        auto current_mask = make_shared<v8::Slice>(attention_mask, past_len, kv_len, one_1, one_1);
        auto recurrent_mask =
            make_shared<v0::Convert>(make_shared<v0::Unsqueeze>(current_mask, one_1), ov::element::f32);
        const auto feeds_convolution = [](const ov::Node& node) {
            const auto targets = node.output(0).get_target_inputs();
            return std::any_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& target) {
                return ov::is_type<v1::GroupConvolution>(target.get_node()) && target.get_index() == 0;
            });
        };
        for (const auto& node : model->get_ops()) {
            const auto read = ov::as_type_ptr<v6::ReadValue>(node);
            if (!read || std::find(states.begin(), states.end(), read->get_variable_id()) == states.end())
                continue;
            auto info = read->get_variable()->get_info();
            std::vector<int64_t> tail;
            for (size_t axis = 1; axis < info.data_shape.size(); ++axis)
                tail.push_back(info.data_shape[axis].is_static() ? info.data_shape[axis].get_length() : 0);
            auto initializer_shape = make_shared<v0::Concat>(
                ov::OutputVector{batch_len, v0::Constant::create(ov::element::i64, {tail.size()}, tail)},
                0);
            read->input(0).replace_source_output(
                make_shared<v3::Broadcast>(v0::Constant::create(info.data_type, {}, {0}), initializer_shape));
            info.data_shape[0] = ov::Dimension::dynamic();
            read->get_variable()->update(info);
            const auto consumers = read->output(0).get_target_inputs();
            auto reordered = make_shared<v8::Gather>(read, beam_idx, v0::Constant::create(ov::element::i64, {}, {0}));
            for (auto consumer : consumers) {
                consumer.replace_source_output(reordered);
                // A causal convolution window: [reordered state | current tokens].
                auto* window = ov::as_type<v0::Concat>(consumer.get_node());
                if (window && consumer.get_index() == 0 && window->get_input_size() == 2 && feeds_convolution(*window))
                    window->input(1).replace_source_output(
                        make_shared<v1::Multiply>(window->input_value(1), recurrent_mask));
            }
        }
    }

    // ---- logits: rank-4 [.., .., .., vocab] -> [b, seq, vocab] ----
    // Keep the input's batch dimension, including when beam search expands it.
    // Keep ownership while add_results() may reallocate the model's ResultVector below.
    const std::shared_ptr<ov::op::v0::Result> old_result = model->get_results()[0];
    // A model whose first output is a declared sequence output returns hidden states only.
    const bool has_logits =
        std::none_of(contract.sequence_outputs.begin(), contract.sequence_outputs.end(), [&](const auto& name) {
            return has_output_name(old_result, name);
        });
    ov::ResultVector auxiliary_results;
    if (has_logits) {
        auto logits_src = old_result->input_value(0);

        // genai's gather/slice-before-matmul only finds the LM head as Result <- MatMul (optionally
        // behind Add / Transpose / [Multiply ->] Divide -> Tanh -> Multiply) with a rank-3 input. Without it, PA
        // prefill projects every prompt token to vocab, which exhausts GPU memory at long context.
        std::shared_ptr<v0::MatMul> lm_head;
        std::vector<std::shared_ptr<ov::Node>> head_chain;  // ops between the head and the Result
        constexpr size_t max_head_chain = 5;
        for (auto out = logits_src; head_chain.size() < max_head_chain;) {
            const auto node = out.get_node_shared_ptr();
            if ((lm_head = ov::as_type_ptr<v0::MatMul>(node))) {
                break;
            }
            if (ov::is_type<v0::Unsqueeze>(node) || ov::is_type<v1::Reshape>(node)) {
                const auto axes = ov::as_type_ptr<v0::Constant>(node->get_input_node_shared_ptr(1));
                const bool restored_layout =
                    ov::is_type<v1::Reshape>(node) || (axes && axes->cast_vector<int64_t>() == std::vector<int64_t>{1});
                const auto head = ov::as_type_ptr<v0::MatMul>(node->get_input_node_shared_ptr(0));
                if (restored_layout && head && head->get_output_partial_shape(0).rank() == 3) {
                    ov::replace_output_update_name(node->output(0), head->output(0));
                    lm_head = head;
                }
                break;
            }
            if (!ov::is_type<v1::Multiply>(node) && !ov::is_type<v0::Tanh>(node)) {
                break;
            }
            head_chain.push_back(node);
            out = node->input_value(0);
        }
        const auto& hidden_ps = lm_head ? lm_head->get_input_partial_shape(0) : ov::PartialShape::dynamic();
        if (lm_head && hidden_ps.rank().is_static() && (hidden_ps.size() == 3 || hidden_ps.size() == 4) &&
            hidden_ps[hidden_ps.size() - 1].is_static() && lm_head->get_input_partial_shape(1).size() == 2) {
            const auto sequence_and_hidden_dims =
                v0::Constant::create(ov::element::i64,
                                     {2},
                                     {int64_t{-1}, hidden_ps[hidden_ps.size() - 1].get_length()});
            const auto hidden_3d_shape =
                make_shared<v0::Concat>(ov::OutputVector{batch_len, sequence_and_hidden_dims}, 0);
            auto hidden_3d =
                make_shared<v1::Reshape>(lm_head->input_value(0), hidden_3d_shape, false);  // [batch, seq, hidden]
            lm_head->input(0).replace_source_output(hidden_3d);
            lm_head->revalidate_and_infer_types();
            // Softcap: scalar constants keep the chain rank-3, and the scale feeding Tanh becomes x / cap.
            for (auto it = head_chain.rbegin(); it != head_chain.rend(); ++it) {
                auto node = *it;
                if (ov::is_type<v1::Multiply>(node)) {
                    const auto c = ov::as_type_ptr<v0::Constant>(node->get_input_node_shared_ptr(1));
                    if (c && ov::shape_size(c->get_shape()) == 1) {
                        const float value = c->cast_vector<float>()[0];
                        const bool first_scale =
                            std::next(it) != head_chain.rend() && ov::is_type<v0::Tanh>(*std::next(it));
                        const auto scalar =
                            v0::Constant::create(c->get_element_type(), {}, {first_scale ? 1.0f / value : value});
                        if (first_scale) {
                            auto div = make_shared<v1::Divide>(node->input_value(0), scalar);
                            ov::copy_runtime_info(node, div);
                            ov::replace_node(node, div);
                            continue;
                        }
                        if (head_chain.size() == 1 && lm_head->output(0).get_target_inputs().size() == 1) {
                            // Scale activations instead of weights to keep the compressed head visible to GenAI.
                            auto scaled_hidden = make_shared<v1::Multiply>(hidden_3d, scalar);
                            ov::copy_runtime_info(node, scaled_hidden);
                            lm_head->input(0).replace_source_output(scaled_hidden);
                            lm_head->revalidate_and_infer_types();
                            ov::replace_output_update_name(node->output(0), lm_head->output(0));
                            continue;
                        }
                        node->input(1).replace_source_output(scalar);
                    }
                }
                node->revalidate_and_infer_types();
            }
            logits_src = old_result->input_value(0);
        }

        ov::Output<ov::Node> logits = logits_src;
        if (logits_src.get_partial_shape().rank() != 3) {
            const auto vocab_dim =
                logits_src.get_partial_shape()[logits_src.get_partial_shape().rank().get_length() - 1];
            ov::Output<ov::Node> vocab =
                vocab_dim.is_static() ? v0::Constant::create(ov::element::i64, {1}, {vocab_dim.get_length()})->output(0)
                                      : get_dimensions(logits_src, {-1});
            auto batch_seq_flat =
                make_shared<v0::Concat>(ov::OutputVector{batch_len, v0::Constant::create(ov::element::i64, {1}, {-1})},
                                        0);
            logits = make_shared<v1::Reshape>(logits_src,
                                              make_shared<v0::Concat>(ov::OutputVector{batch_seq_flat, vocab}, 0),
                                              false);  // [batch, seq, vocab]
        }
        name_output(logits, "logits");
        auto new_result = make_shared<v0::Result>(logits);
        new_result->set_friendly_name("logits");
        // Result-owned name, so post-processing inserted before the Result keeps "logits".
        new_result->output(0).set_names({"logits"});

        auxiliary_results = model->get_results();
        if (genai.logits_first) {
            for (const auto& result : auxiliary_results)
                model->remove_result(result);
        } else {
            model->remove_result(old_result);
        }
        model->add_results({new_result});
    }
    for (const auto& [result, output] : auxiliary_outputs) {
        ov::Output<ov::Node> value = result->input_value(0);
        auto names = value.get_names();
        const auto& result_names = result->output(0).get_names();
        names.insert(result_names.begin(), result_names.end());
        if (output.squeeze_axis)
            value =
                make_shared<v0::Squeeze>(value, v0::Constant::create(ov::element::i64, {1}, {*output.squeeze_axis}));
        names.insert(output.name);
        name_output(value, output.name);
        value.set_names(names);
        result->input(0).replace_source_output(value);
        result->output(0).set_names({output.name});
    }
    if (has_logits && genai.logits_first)
        for (const auto& result : auxiliary_results)
            if (result != old_result)
                model->add_results({result});

    std::unordered_set<std::string> normalized;
    for (const auto& result : model->get_results()) {
        const auto source = result->input_value(0);
        const auto selected =
            std::find_if(contract.sequence_outputs.begin(), contract.sequence_outputs.end(), [&](const auto& name) {
                return has_output_name(result, name);
            });
        if (selected == contract.sequence_outputs.end())
            continue;
        auto names = source.get_names();
        const auto& result_names = result->output(0).get_names();
        names.insert(result_names.begin(), result_names.end());
        for (const auto& name : contract.sequence_outputs) {
            if (has_output_name(result, name))
                names.insert(name);
        }
        const auto shape = source.get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && (shape.size() == 3 || shape.size() == 4),
                        "[GGUF] sequence output requires rank 3 or 4: ",
                        *selected);
        auto width = get_dimensions(source, {-1});
        auto reshaped = make_shared<v1::Reshape>(
            source,
            make_shared<v0::Concat>(
                ov::OutputVector{batch_len, v0::Constant::create(ov::element::i64, {1}, {-1}), width},
                0),
            false);
        name_output(reshaped, *selected);
        reshaped->output(0).set_names(names);
        result->input(0).replace_source_output(reshaped);
        result->validate_and_infer_types();
        result->output(0).add_names(names);
        normalized.insert(names.begin(), names.end());
    }
    for (const auto& name : contract.sequence_outputs)
        OPENVINO_ASSERT(normalized.count(name), "[GGUF] missing declared sequence output ", name);

    // Swap the input list to the genai contract. beam_idx is kept as-is; every other old
    // gguf Parameter has had its output rewired (consumers now read the derived subgraph),
    // so removing it is safe.
    ov::ParameterVector kept{input_ids, attention_mask, position_ids};
    for (const auto& name : contract.sequence_inputs) {
        auto parameter = find_parameter(model, name);
        OPENVINO_ASSERT(parameter && parameter->get_partial_shape().rank() == 3,
                        "[GGUF] declared sequence input must be a rank-3 parameter: ",
                        name);
        kept.push_back(parameter);
    }
    for (const auto& p : {inputs_embeds,
                          per_layer_inputs,
                          ngram_embeddings,
                          token_type_ids,
                          deepstack_visual,
                          visual_mask,
                          hidden_states})
        if (p)
            kept.push_back(p);
    for (const auto& parameter : kept) {
        const auto& parameters = model->get_parameters();
        if (std::find(parameters.begin(), parameters.end(), parameter) == parameters.end())
            model->add_parameters({parameter});
    }
    const auto params_snapshot = model->get_parameters();  // copy: remove_parameter mutates the list
    for (const auto& p : params_snapshot) {
        if (std::find(preserved_inputs.begin(), preserved_inputs.end(), p) != preserved_inputs.end())
            continue;
        if (p != beam_idx && std::find(kept.begin(), kept.end(), p) == kept.end())
            model->remove_parameter(p);
    }

    // Pin the runtime KV-cache precision to f16 for large-head models so decode matches both
    // prefill and llama.cpp; mainstream small-head models keep the faster u8 default. This is a
    // consumer-side optimization policy (genai), not a property the frontend bakes into the model.
    constexpr int64_t kU8SafeHeadSize = 128;
    if (max_kv_cache_head_size(model) > kU8SafeHeadSize) {
        model->set_rt_info(ov::element::f16, {"runtime_options", ov::hint::kv_cache_precision.name()});
    }

    model->validate_nodes_and_infer_types();
    if (inputs_embeds) {
        // Detached nodes can still consume input_ids. Only reachable auxiliary branches
        // require it in the model's input contract; get_ops() excludes detached consumers.
        bool uses_ids = false;
        for (const auto& node : model->get_ops()) {
            for (const auto& input : node->input_values())
                uses_ids |= input.get_node() == input_ids.get();
        }
        if (!uses_ids)
            model->remove_parameter(input_ids);
    }
    ov::pass::Manager activation_shapes_manager;
    activation_shapes_manager.register_pass<SimplifyActivationShapes>();
    activation_shapes_manager.run_passes(model);
    publish_decoder_layer_outputs(model);
    // After SimplifyActivationShapes, which drops shape-preserving rank-3 reshapes.
    const auto& ops = model->get_ops();
    if (std::any_of(ops.begin(), ops.end(), [](const auto& node) {
            return ov::is_type<ov::op::v17::SparseAttention>(node);
        })) {
        for (const auto& p : {inputs_embeds, per_layer_inputs, ngram_embeddings, hidden_states})
            if (p)
                pin_trailing_dims(p);
    }
    return true;
}

}  // namespace ov::frontend::gguf::pass

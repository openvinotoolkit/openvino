// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>

#include "input_model.hpp"
#include "openvino/frontend/extension/telemetry.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::frontend::pytorch {

/// vLLM PagedAttention state shared by the PagedAttention translator calls of one translation session.
struct VLLMPagedAttentionState {
    // Shared PagedAttention side-channel Parameters, keyed by tag.
    std::map<std::string, std::shared_ptr<ov::op::v0::Parameter>> shared_params;
    // Shared PA inputs derived from seq_lens and query_start_loc (past_lens, max_context_len, ...).
    std::map<std::string, ov::Output<ov::Node>> shared_outputs;
    // Per-layer PagedAttention key/value by vLLM layer name, reused by the layers sharing that KV cache.
    std::map<std::string, std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>>> layer_kv;
    // PagedAttention calls without a constant layer_name, to give each a distinct tag.
    size_t unknown_layer_count{0};
};

/// For one call of convert and decode method of Frontend, it creates one TranslateSession object to save data for the
/// translation session: telemetry statistics, operation translators (including extensions) registered for this
/// translation session.
class TranslateSession {
public:
    TranslateSession(const frontend::InputModel::Ptr& input_model,
                     const std::unordered_map<std::string, CreatorFunction>& translator_map,
                     const std::shared_ptr<TelemetryExtension>& telemetry);
    ~TranslateSession();
    std::shared_ptr<Model> get_converted_model();
    std::shared_ptr<Model> translate_graph(const frontend::InputModel::Ptr& input_model);

    /// \brief Completely convert pytorch_model, creates PtFrameworkNode if not possible to convert node
    /// \param pytorch_model Input model
    /// \param external_tensor_map Is used for recursive calls of convert_pytorch_model and represent the external
    /// context which is visible from nested model. Empty external_tensor_map is used as an indication that this is a
    /// main body conversion.
    /// \return fully converted OV Model
    std::shared_ptr<Model> convert_pytorch_model(std::shared_ptr<TorchDecoder> pytorch_model,
                                                 const TensorMap& external_tensor_map = {},
                                                 const std::shared_ptr<pytorch::InputModel>& input_model = nullptr);

    /// \brief Returns reverseprop operations for direct operation
    Output<Node> get_reverseprop_op(const std::shared_ptr<TorchDecoder>& node,
                                    const Output<Node>& direct_op_output,
                                    const Output<Node>& value,
                                    const Output<Node>& base = {});

    /// \brief Writes pytorch tensor index into openvino tensor
    void encode_tensor_name(Output<Node> tensor_desc,
                            size_t tensor_idx,
                            const std::vector<std::string>& additional_names = {});

    /// \brief Gets pytorch tensor index from openvino tensor
    size_t decode_tensor_name(const Output<Node>& tensor_desc);

    struct AliasInfo {
        size_t base_id;
        std::shared_ptr<TorchDecoder> decoder;
        Output<Node> output;
        // Base value used to convert and replay a view.
        Output<Node> base_value;
        // Constructed containers hold references to distinct tensors, not views of input 0.
        std::vector<size_t> element_ids;
        bool same_tensor = false;
    };
    std::map<size_t, AliasInfo> m_may_be_alias;
    // Aliases of tuple elements returned by inlined subgraphs, keyed by tuple tensor id and element index and
    // registered when an element is selected.
    std::map<std::pair<size_t, int64_t>, AliasInfo> m_tuple_element_aliases;
    // Declared outputs of the last converted internal body which are views of its inputs: output index to input id.
    std::map<size_t, size_t> m_body_output_aliases;

    using NodeVisitor = std::function<void(std::shared_ptr<TorchDecoder>)>;

    /// \brief Converts a node, creates PtFrameworkNode if it is not possible
    /// \param node_visitor Converts nodes in the scope of context. When provided, it is used to convert the PyTorch
    /// decomposition of an operation which has no translator.
    OutputVector convert_node(const NodeContext& context, const NodeVisitor& node_visitor = nullptr);

    /// \brief Returns the vLLM PagedAttention state shared across translator calls of this session
    VLLMPagedAttentionState& get_vllm_paged_attention_state() {
        return m_pa_state;
    }

private:
    OutputVector convert_decomposition(const NodeContext& context, const NodeVisitor& node_visitor);

    const frontend::InputModel::Ptr m_input_model;
    const std::unordered_map<std::string, CreatorFunction>& m_translator_map;
    std::shared_ptr<TelemetryExtension> m_telemetry;
    std::shared_ptr<Model> m_ov_model;

    std::map<size_t, std::pair<size_t, Output<Node>>> m_counter_map;
    std::map<std::string, uint64_t> m_op_statistics;
    // Set per converted graph in convert_pytorch_model; the decoder type never varies within one.
    bool m_is_fx = false;
    VLLMPagedAttentionState m_pa_state;
};

}  // namespace ov::frontend::pytorch

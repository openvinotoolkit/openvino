// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "llm_compiled_model_utils.hpp"
#include "npuw/compiled_model.hpp"
#include "pa_dispatch.hpp"

namespace ov::npuw {

// Front-end for the dynamic PagedAttention model the GenAI CB pipeline
// deploys. The model is compiled 1:1 on the PA device (CPU, or GPU with
// OPENVINO_NPUW_PA_DEVICE=GPU), and its semi-static variants through NPUW: the
// repeated blocks fold onto NPU and every PA op stays on the PA device. The
// ports are the dynamic model's, so the pipeline reads the device-resolved KV
// cache geometry off them. With variants the dynamic model does not stay: the
// variants and the LM head serve every dispatch.
class PACompiledModel final : public ov::npuw::ICompiledModel {
public:
    PACompiledModel(const std::shared_ptr<ov::Model>& model,
                    const std::shared_ptr<const ov::IPlugin>& plugin,
                    const ov::AnyMap& properties);

    // The model the variants are reshaped from, made once, or none for a
    // model whose PA ops or sampled rows are not read as below.
    //
    // The CB pipeline's model takes its tokens in the batch position:
    // SDPAToPagedAttention unsqueezes input_ids and position_ids to
    // [tokens, 1]. The variants take them as [1, tokens] instead, so their
    // layers have the layout of the NPUW LLM models, [1, tokens, hidden],
    // which the NPU compiler and the NPUW patterns are written for. What reads
    // the tokens first, the PA ops and the pick of the sampled rows, keeps its
    // shapes through a Reshape. A model whose layers then do not keep the
    // token count gets no variants.
    //
    // Besides, bf16 weights become f16 and the PA settings computed from
    // Constants become Constants, one for all layers where they are alike.
    static std::shared_ptr<ov::Model> prepare_variant_model(const std::shared_ptr<ov::Model>& base_model);

    // The part of the model behind the pick of the sampled rows, the LM head,
    // for one row: it takes the hidden state of a sampled token and returns its
    // logits. The variants return the hidden states of their tokens instead.
    static std::shared_ptr<ov::Model> make_lm_head_model(const std::shared_ptr<ov::Model>& base_model);

    // The NPUW config the variants compile with: the NPU defaults of the LLM
    // path plus the partitioning above, under the caller's properties, with one
    // weights bank for all.
    static ov::AnyMap make_variant_config(const ov::AnyMap& properties,
                                          const std::string& pa_device,
                                          const std::string& weights_bank,
                                          const std::optional<util::NPUDesc>& npudesc);

    const std::vector<ov::Output<const ov::Node>>& inputs() const override;
    const std::vector<ov::Output<const ov::Node>>& outputs() const override;

    void export_model(std::ostream& stream) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

private:
    struct DynamicModel {
        std::string device;
        ov::SoPtr<ov::ICompiledModel> compiled;
    };
    static DynamicModel compile_dynamic(const std::shared_ptr<ov::Model>& model,
                                        const std::shared_ptr<const ov::IPlugin>& plugin,
                                        const ov::AnyMap& properties);
    static ov::SoPtr<ov::IRemoteContext> pa_device_context(const DynamicModel& dynamic);
    PACompiledModel(const std::shared_ptr<ov::Model>& model,
                    const std::shared_ptr<const ov::IPlugin>& plugin,
                    const ov::AnyMap& properties,
                    DynamicModel dynamic);

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    // The dynamic model, until the variants serve every dispatch: then its
    // ports and properties stay without it.
    ov::SoPtr<ov::ICompiledModel> m_compiled_model;
    std::vector<ov::Output<const ov::Node>> m_inputs;
    std::vector<ov::Output<const ov::Node>> m_outputs;
    ov::AnyMap m_properties;
    std::size_t m_block_size = 0u;

    // Keyed by chunk size.
    std::map<std::size_t, ov::SoPtr<ov::ICompiledModel>> m_semi_static_models;
    ov::SoPtr<ov::ICompiledModel> m_lm_head;
};

// Validates each dispatch, then splits every subsequence, and every decode
// batch, into chunks over the variants, largest first, and runs the LM head on
// the sampled rows. A model without variants runs each dispatch 1:1. Chunks fix only the token count: the
// cache is addressed through the caller's block tables, so nothing is padded.
class PAInferRequest final : public ov::ISyncInferRequest {
public:
    PAInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model,
                   ov::SoPtr<ov::IAsyncInferRequest> inner_request,
                   const std::map<std::size_t, ov::SoPtr<ov::ICompiledModel>>& variants,
                   const ov::SoPtr<ov::ICompiledModel>& lm_head,
                   std::size_t block_size);

    void infer() override;

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void check_tensors() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    struct ChunkRequest {
        ov::SoPtr<ov::IAsyncInferRequest> request;
        std::unordered_map<std::string, ov::Output<const ov::Node>> inputs;
        ov::Output<const ov::Node> hidden;
    };

    pa::Dispatch parse_dispatch() const;
    void log_dispatch_io(bool outputs) const;

    void infer_chunked(const pa::Dispatch& d);
    void run_chunk(ChunkRequest& chunk, const pa::Dispatch& d, int64_t global_start, int64_t n_chunk_tokens);

    ov::SoPtr<ov::IAsyncInferRequest> m_inner_request;
    std::size_t m_block_size = 0u;

    std::unordered_map<std::string, ov::Output<const ov::Node>> m_inputs_by_name;

    // Largest first. The caller's tensors stay in m_inner_request, or with no
    // dynamic model in this request.
    std::map<std::size_t, ChunkRequest, std::greater<std::size_t>> m_chunk_requests;
    ov::SoPtr<ov::IAsyncInferRequest> m_lm_head_request;

    // The chunked path's sampled rows and their logits, served by get_tensor().
    ov::SoPtr<ov::ITensor> m_sampled_hidden;
    ov::SoPtr<ov::ITensor> m_chunked_logits;
    bool m_serve_chunked_logits = false;
    const ov::Node* m_logits_node = nullptr;

    // No lock: one request, one user.
    std::size_t m_dispatch_idx = 0u;
};

}  // namespace ov::npuw

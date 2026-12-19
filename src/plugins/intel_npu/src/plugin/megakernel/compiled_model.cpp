// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/compiled_model.hpp"

#include <cstdint>

#include "megakernel/infer_request.hpp"
#include "megakernel/device/npu_device.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu::megakernel {

namespace {

// The ports of the stateful-LLM contract (input_ids or, for a package that takes embeddings, inputs_embeds, and
// attention_mask i64; logits); returns the logits' vocabulary size when the port states it, else 0. Other ports of a real
// GenAI IR (position_ids, beam_idx) are allowed and ignored.
std::size_t checkPorts(const ov::Model& model, std::uint32_t embedWidth) {
    auto named = [](const std::vector<ov::Output<const ov::Node>>& ports,
                    const char* name) -> const ov::Output<const ov::Node>* {
        for (const auto& p : ports) {
            if (p.get_names().count(name)) {
                return &p;
            }
        }
        return nullptr;
    };
    const auto ins = model.inputs();
    const auto outs = model.outputs();
    for (const char* n : {"input_ids", "attention_mask"}) {
        if (embedWidth != 0 && std::string(n) == "input_ids") {
            continue;
        }
        const auto* port = named(ins, n);
        OPENVINO_ASSERT(port, "Megakernel: the model has no input named ", n, " (it is not a stateful LLM)");
        OPENVINO_ASSERT(
            port->get_element_type() == ov::element::i64 || port->get_element_type() == ov::element::dynamic,
            "Megakernel: input ",
            n,
            " is ",
            port->get_element_type(),
            ", the megakernel path takes i64");
    }
    if (embedWidth != 0) {
        const auto* embeds = named(ins, "inputs_embeds");
        OPENVINO_ASSERT(embeds,
                        "Megakernel: the package takes embeddings but the model has no input named inputs_embeds");
        const auto shape = embeds->get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_dynamic() || shape.rank().get_length() == 3,
                        "Megakernel: inputs_embeds must be [batch, tokens, hidden]");
        if (shape.rank().is_static() && shape[2].is_static()) {
            OPENVINO_ASSERT(shape[2].get_length() == static_cast<std::int64_t>(embedWidth),
                            "Megakernel: inputs_embeds has ",
                            shape[2].get_length(),
                            " elements per token, the package takes ",
                            embedWidth);
        }
    }
    const auto* logits = named(outs, "logits");
    OPENVINO_ASSERT(logits, "Megakernel: the model has no output named logits (it is not a stateful LLM)");
    const auto shape = logits->get_partial_shape();
    return shape.rank().is_static() && shape.rank().get_length() > 0 && shape[shape.rank().get_length() - 1].is_static()
               ? static_cast<std::size_t>(shape[shape.rank().get_length() - 1].get_length())
               : 0;
}

}  // namespace

CompiledModel::CompiledModel(const std::shared_ptr<const ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             const ov::AnyMap& properties)
    : ov::ICompiledModel(model, plugin),
      m_model(model) {
    const auto text = [&](const char* key) {
        const auto it = properties.find(key);
        return it == properties.end() ? std::string() : it->second.as<std::string>();
    };
    const std::string package = text(package_key);
    OPENVINO_ASSERT(!package.empty(),
                    "Megakernel: compile property ",
                    package_key,
                    " (a package directory) is not set");

    const auto core = plugin->get_core();
    OPENVINO_ASSERT(core, "Megakernel: the plugin has no core (it must be loaded by an ov::Core)");
    const auto turbo = properties.find(ov::intel_npu::turbo.name());
    m_package = std::make_shared<Package>(
        package,
        npuDeviceFactory(core.get(), turbo != properties.end() && turbo->second.as<bool>()));
    if (const auto chunk = text("MEGAKERNEL_PREFILL_CHUNK"); !chunk.empty()) {
        const auto tokens = std::stoull(chunk);
        OPENVINO_ASSERT(tokens != 0, "Megakernel: MEGAKERNEL_PREFILL_CHUNK must be at least 1");
        m_package->setPrefillChunk(static_cast<std::size_t>(tokens));
    }

    const auto& manifest = m_package->manifest();
    const std::size_t portVocab = checkPorts(*model, manifest.embedWidth);
    // a package pads its vocabulary to a multiple of its tiles; the rows past the model's own are not tokens
    constexpr std::size_t kMaxVocabPadding = 1024;
    OPENVINO_ASSERT(portVocab == 0 || (portVocab <= manifest.vocab && manifest.vocab - portVocab < kMaxVocabPadding),
                    "Megakernel: the model's logits have ",
                    portVocab,
                    " entries, the package has ",
                    manifest.vocab,
                    ": this is not the model the package was made for");
    m_modelVocab = portVocab;
    OPENVINO_ASSERT(manifest.logitsRows == manifest.vocab,
                    "Megakernel: the package has a partial logits head: it is not a language model");
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    // NPUW_LLM_* are NPUW names that only GenAI's StatefulLLMPipeline reads on a device named "NPU" (the megakernel
    // path does not use them); drop them once GenAI takes the KV capacity from a device-neutral property. The package
    // has one capacity, maxSeq: 512 of it is reported as the response, the sum is what matters.
    constexpr std::uint32_t kMinResponse = 512;
    const std::uint32_t maxPrompt = static_cast<std::uint32_t>(m_package->manifest().maxSeq) - kMinResponse;
    if (name == ov::supported_properties.name()) {
        return decltype(ov::supported_properties)::value_type{
            ov::PropertyName{ov::supported_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::model_name.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::execution_devices.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::loaded_from_cache.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::optimal_number_of_infer_requests.name(), ov::PropertyMutability::RO},
            ov::PropertyName{"NPUW_LLM_MAX_PROMPT_LEN", ov::PropertyMutability::RO},
            ov::PropertyName{"NPUW_LLM_MIN_RESPONSE_LEN", ov::PropertyMutability::RO}};
    }
    if (name == ov::model_name.name()) {
        return decltype(ov::model_name)::value_type{m_model->get_friendly_name()};
    }
    if (name == ov::execution_devices.name()) {
        return decltype(ov::execution_devices)::value_type{"NPU"};
    }
    if (name == ov::loaded_from_cache.name()) {
        return false;
    }
    if (name == ov::optimal_number_of_infer_requests.name()) {
        return decltype(ov::optimal_number_of_infer_requests)::value_type{1};
    }
    if (name == "NPUW_LLM_MAX_PROMPT_LEN") {
        return maxPrompt;
    }
    if (name == "NPUW_LLM_MIN_RESPONSE_LEN") {
        return kMinResponse;
    }
    OPENVINO_THROW("Megakernel: unsupported compiled-model property ", name);
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

}  // namespace intel_npu::megakernel

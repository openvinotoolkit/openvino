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

// The ports of the stateful-LLM contract (attention_mask i64, input_ids i64 when the package takes ids; logits) and the
// model inputs the package declares (Manifest::inputs); returns the logits' vocabulary size when the port states it,
// else 0. Other ports of a real GenAI IR (position_ids, beam_idx) are allowed and ignored.
std::size_t checkPorts(const ov::Model& model, const Manifest& manifest) {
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
    for (const char* n : {kIdsPort, "attention_mask"}) {
        if (!manifest.hasIds && std::string(n) == kIdsPort) {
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
    for (const auto& in : manifest.inputs) {
        const auto* port = named(ins, in.port.c_str());
        OPENVINO_ASSERT(port,
                        "Megakernel: the package takes the model input ",
                        in.port,
                        " but the model has no input of that name");
        const auto type = port->get_element_type();
        OPENVINO_ASSERT(type == ov::element::dynamic || type == ov::element::f32 || type == ov::element::f16 ||
                            type == ov::element::i64 || type == ov::element::i32 || type == ov::element::u32,
                        "Megakernel: input ",
                        in.port,
                        " is ",
                        type,
                        ", the megakernel path takes f32, f16, i64, i32 or u32 for it");
        const auto shape = port->get_partial_shape();
        if (shape.rank().is_static()) {
            OPENVINO_ASSERT(shape.rank().get_length() >= 2,
                            "Megakernel: input ",
                            in.port,
                            " must be [batch, tokens, ...]");
            std::int64_t perToken = 1;
            bool known = true;
            for (std::int64_t d = 2; d < shape.rank().get_length(); ++d) {
                known = known && shape[d].is_static();
                perToken *= known ? shape[d].get_length() : 1;
            }
            OPENVINO_ASSERT(!known || perToken == static_cast<std::int64_t>(in.width),
                            "Megakernel: input ",
                            in.port,
                            " has ",
                            perToken,
                            " elements per token, the package takes ",
                            in.width);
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

    const auto& manifest = m_package->manifest();
    const std::size_t portVocab = checkPorts(*model, manifest);
    OPENVINO_ASSERT(portVocab == 0 || portVocab == manifest.modelVocab,
                    "Megakernel: the model's logits have ",
                    portVocab,
                    " entries, the package has ",
                    manifest.modelVocab,
                    ": this is not the model the package was made for");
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

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/compiled_model.hpp"

#include <cstdint>

#include "dsl/dsl_path.hpp"
#include "dsl/infer_request.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu::dsl {

namespace {

// The ports of the stateful-LLM contract (input_ids and attention_mask i64, logits); returns the logits' vocabulary size when the port states it, else 0.
// Other ports of a real GenAI IR (position_ids, beam_idx) are allowed and ignored.
std::size_t checkPorts(const ov::Model& model) {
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
        const auto* port = named(ins, n);
        OPENVINO_ASSERT(port, "DSL: the model has no input named ", n, " (it is not a stateful LLM)");
        OPENVINO_ASSERT(port->get_element_type() == ov::element::i64 || port->get_element_type() == ov::element::dynamic,
                        "DSL: input ",
                        n,
                        " is ",
                        port->get_element_type(),
                        ", the DSL path takes i64");
    }
    const auto* logits = named(outs, "logits");
    OPENVINO_ASSERT(logits, "DSL: the model has no output named logits (it is not a stateful LLM)");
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
    OPENVINO_ASSERT(!package.empty(), "DSL: compile property ", package_key, " (a package directory or an NPUDSL bundle) is not set");

    const auto core = plugin->get_core();
    OPENVINO_ASSERT(core, "DSL: the plugin has no core (it must be loaded by an ov::Core)");
    auto files = PackageFiles::open(std::filesystem::path(package), text("DSL_MODEL"));
    m_dslModel = std::make_shared<DslModel>(RunnerLib::load(), std::move(files), core.get());

    const auto& info = m_dslModel->info();
    const std::size_t portVocab = checkPorts(*model);
    OPENVINO_ASSERT(portVocab == 0 || portVocab == info.vocab,
                    "DSL: the model's logits have ",
                    portVocab,
                    " entries, the package has ",
                    info.vocab,
                    ": this is not the model the package was made for");
    OPENVINO_ASSERT(info.logits_rows == info.vocab, "DSL: the package has a partial logits head: it is not a language model");
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    // GenAI's StatefulLLMPipeline on NPU reads these: the device name must contain "NPU", the two lengths bound the KV cache
    constexpr std::uint32_t kMinResponse = 512;
    const std::uint32_t maxPrompt = static_cast<std::uint32_t>(m_dslModel->info().max_seq) - kMinResponse;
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
    OPENVINO_THROW("DSL: unsupported compiled-model property ", name);
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

}  // namespace intel_npu::dsl

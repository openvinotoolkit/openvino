// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Parse GGUF, select an architecture definition, and build a graph for the shared op translators.
// See docs/architectures.md for the builder layers and registration paths.

#include "gguf_builder.hpp"

#include <cmath>
#include <memory>
#include <set>
#include <sstream>
#include <type_traits>

#include "builder/api/metadata_store.hpp"
#include "builder/arch/decoder_builder.hpp"
#include "builder/arch_registry.hpp"
#include "builder/model_kind.hpp"
#include "gguf_graph.hpp"
#include "openvino/core/except.hpp"
#include "openvino/frontend/gguf/builder/model_builder.hpp"
#include "quant/gguf.hpp"

namespace ov::frontend::gguf {

namespace {

// Pull the `tokenizer.*` ggml metadata into an ov::AnyMap keyed by the sub-key after the last
// dot (e.g. "tokenizer.ggml.tokens" -> "tokens", "tokenizer.chat_template" -> "chat_template").
// Each GGUF metadata variant is mapped to the ov::Any types a downstream tokenizer builder
// consumes: std::string / std::vector<std::string> / ov::Tensor (arrays and shape-{} scalars).
ov::AnyMap extract_tokenizer_config(const std::unordered_map<std::string, GGUFMetaData>& metadata) {
    const std::string prefix = "tokenizer.";
    ov::AnyMap cfg;
    for (const auto& [key, value] : metadata) {
        if (key.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const auto sub_key = key.substr(key.find_last_of('.') + 1);
        std::visit(
            [&](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, std::monostate>) {
                    // skip empty
                } else {
                    cfg[sub_key] = v;
                }
            },
            value);
    }
    return cfg;
}

// The model's recommended sampling (`general.sampling.*`), in Hugging Face generation_config
// names. Values are strings so the entry survives IR serialization unchanged.
ov::AnyMap extract_generation_config(const GgufMetadata& metadata) {
    ov::AnyMap config;
    const auto put = [&](const std::string& name, double value) {
        if (!std::isfinite(value))
            return;
        std::ostringstream text;
        text << value;
        config[name] = text.str();
    };
    if (const auto top_k = metadata.get_int("general.sampling.top_k"))
        config["top_k"] = std::to_string(*top_k);
    for (const auto& [key, name] : {std::pair<const char*, const char*>{"top_p", "top_p"},
                                    {"min_p", "min_p"},
                                    {"temp", "temperature"},
                                    {"penalty_repeat", "repetition_penalty"}}) {
        if (const auto value = metadata.get_float(std::string("general.sampling.") + key))
            put(name, *value);
    }
    if (config.empty())
        return config;
    // llama.cpp samples unless the temperature is zero or negative.
    const auto temperature = metadata.get_float("general.sampling.temp");
    const bool do_sample = !temperature || *temperature > 0;
    config["do_sample"] = std::string(do_sample ? "true" : "false");
    if (!do_sample)
        config.erase("temperature");
    return config;
}

}  // namespace

GraphBuilder make_gguf_builder(GGUFLoad loaded, const ArchRegistry& registry) {
    auto data = std::make_shared<GGUFLoad>(std::move(loaded));
    auto& metadata = std::get<0>(*data);

    const detail::MetadataStore meta_store{metadata};
    const GgufMetadata meta_view(meta_store);
    if (meta_view.architecture() == "this model cannot be used as LLM, use it via --model-vocoder in TTS examples") {
        metadata["general.architecture"] = std::string("lfm2.audio_vocoder");
    }

    // Built-in and external definitions share selection, construction and postprocessing.
    // Family detection is only a diagnostic fallback; it must not reject a registered family.
    const auto definition = registry.find(meta_view);
    if (!definition) {
        OPENVINO_ASSERT(!is_qwen3_asr(meta_view),
                        "[GGUF] native GGUF builder does not support the Qwen3 ASR subtype tagged "
                        "'automatic-speech-recognition'. Register an ArchitectureExtension.");
        const auto kind = detect_model_kind(metadata);
        OPENVINO_ASSERT(kind == ModelKind::DECODER,
                        "[GGUF] no builder for ",
                        model_kind_name(kind),
                        "; the default catalog implements the decoder family. Register an ArchitectureExtension.");
        OPENVINO_THROW("[GGUF] native GGUF builder does not support architecture '",
                       meta_view.architecture(),
                       "'. Supported: ",
                       registry.describe_supported(),
                       ". Register an ArchitectureExtension.");
    }
    return [data, definition = *definition, projectors = registry.projectors()](
               const std::unordered_map<std::string, CreatorFunction>& translators,
               const std::string& component) {
        const auto& [metadata, weights, mmap] = *data;
        const detail::MetadataStore meta_store{metadata};
        const GgufMetadata meta_view(meta_store);
        detail::WeightStore weight_store{weights, &translators};
        BuildContext ctx{meta_view, meta_view.architecture(), &weight_store, &projectors};
        ctx.component = component;
        auto builder = definition.factory(ctx);
        OPENVINO_ASSERT(builder, "[GGUF] architecture handler '", definition.id, "' returned no builder");
        auto graph = builder->build();
        OPENVINO_ASSERT(graph, "[GGUF] architecture handler '", definition.id, "' returned no graph");
        OPENVINO_ASSERT(graph->component == component,
                        "[GGUF] architecture handler '",
                        definition.id,
                        "' does not implement component '",
                        component,
                        "'");
        graph->tokenizer_config = extract_tokenizer_config(metadata);
        if (auto generation_config = extract_generation_config(meta_view); !generation_config.empty())
            graph->model_rt_info.emplace("generation_config", std::move(generation_config));
        graph->architecture = meta_view.architecture();
        if (graph->mtp_draft)
            graph->mtp_draft->architecture = graph->architecture;
        return graph;
    };
}

namespace {

GraphBuilder make_file_builder(GGUFLoad loaded, const ArchRegistry& registry) {
    std::set<int64_t> types;
    for (const auto& entry : std::get<GgufWeightTable>(loaded)) {
        const auto type = entry.second.qtype;
        if (gguf_block_layout(type).items_per_block > 1)
            types.insert(static_cast<int64_t>(type));
    }
    auto builder = make_gguf_builder(std::move(loaded), registry);
    return [builder = std::move(builder), quantized_types = std::vector<int64_t>(types.begin(), types.end())](
               const auto& translators,
               const auto& component) {
        auto graph = builder(translators, component);
        graph->model_rt_info["quantized_types"] = quantized_types;
        if (graph->mtp_draft)
            graph->mtp_draft->model_rt_info["quantized_types"] = quantized_types;
        return graph;
    };
}

}  // namespace

GraphBuilder load_gguf_builder(const std::filesystem::path& file, const ArchRegistry& registry) {
    return make_file_builder(get_gguf_data(file), registry);
}

GraphBuilder load_gguf_builder(const std::vector<std::filesystem::path>& files, const ArchRegistry& registry) {
    return make_file_builder(get_gguf_data(files), registry);
}

}  // namespace ov::frontend::gguf

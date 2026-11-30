// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pa_compiled_model.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "intel_npu/config/npuw.hpp"
#include "llm_compiled_model_utils.hpp"
#include "logging.hpp"
#include "npuw_transformations/gpu_dynamic_pa_tokens.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "transformations/convert_precision.hpp"
#include "util.hpp"
#include "v1/subgraph_pipeline.hpp"

namespace {

// GPU, or one of several GPUs such as GPU.1.
bool is_gpu(const std::string& device) {
    return ov::npuw::util::starts_with(device, "GPU");
}

// The block size the CB pipeline gives the cache (its KVCacheManager): 32, or
// on a GPU the one in dim 2 of the value cache, 16 (256 with XAttention).
std::size_t cache_block_size(const std::string& device, const ov::ICompiledModel& compiled) {
    if (!is_gpu(device)) {
        return 32u;
    }
    for (const auto& input : compiled.inputs()) {
        if (input.get_any_name() == "value_cache.0") {
            return static_cast<std::size_t>(input.get_partial_shape()[2].get_length());
        }
    }
    return 0u;
}

constexpr std::array<std::size_t, 5> kChunkSizes = {1024u, 128u, 8u, 4u, 1u};

// The PA op takes its controls as i32; the lm_head gather index is i64.
template <typename T>
std::vector<T> read_vec(const ov::SoPtr<ov::ITensor>& tensor) {
    const auto* data = tensor->data<T>();
    return {data, data + tensor->get_size()};
}

template <typename T>
ov::SoPtr<ov::ITensor> make_vec_tensor(const std::vector<T>& vals) {
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::from<T>(), ov::Shape{vals.size()}));
    std::copy(vals.begin(), vals.end(), tensor->data<T>());
    return tensor;
}

// The inputs run_chunk can rebase per chunk. A model with any other input
// (embeddings, M-RoPE, per-layer block tables, eviction) runs every dispatch 1:1.
bool is_chunkable_pa_model(const std::shared_ptr<ov::Model>& model) {
    static const std::unordered_set<std::string> supported = {"input_ids",
                                                              "position_ids",
                                                              "past_lens",
                                                              "subsequence_begins",
                                                              "block_indices",
                                                              "block_indices_begins",
                                                              "max_context_len",
                                                              "score_aggregation_window",
                                                              "sampled_tokens_indices"};
    std::unordered_set<std::string> seen;
    for (const auto& input : model->inputs()) {
        const auto& name = input.get_any_name();
        if (ov::npuw::util::is_pa_kv_cache_name(name)) {
            continue;
        }
        if (supported.count(name) == 0) {
            return false;
        }
        seen.insert(name);
    }
    for (const char* required : {"input_ids",
                                 "position_ids",
                                 "past_lens",
                                 "subsequence_begins",
                                 "block_indices",
                                 "block_indices_begins",
                                 "max_context_len",
                                 "sampled_tokens_indices"}) {
        if (seen.count(required) == 0) {
            return false;
        }
    }
    // A flat token stream, which SDPAToPagedAttention unsqueezes for the layers.
    for (const char* name : {"input_ids", "position_ids"}) {
        const auto input = model->input(name);
        const auto& rank = input.get_partial_shape().rank();
        if (rank.is_dynamic() || rank.get_length() != 1) {
            return false;
        }
        for (const auto& reader : input.get_target_inputs()) {
            if (!ov::is_type<ov::op::v0::Unsqueeze>(reader.get_node())) {
                return false;
            }
        }
    }
    const auto& outputs = model->outputs();
    if (outputs.size() != 1 || outputs.front().get_any_name() != "logits") {
        return false;
    }
    const auto& lshape = outputs.front().get_partial_shape();
    return lshape.rank().is_static() && lshape.rank().get_length() == 3 && lshape[1].is_static() &&
           lshape[2].is_static();
}

// The target of a Reshape to `shape`, whose one dynamic dimension is the
// token count, or none if it has no such single dimension.
std::shared_ptr<ov::Node> reshape_target(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return nullptr;
    }
    std::vector<int64_t> target;
    for (const auto& dim : shape) {
        target.push_back(dim.is_static() ? dim.get_length() : -1);
    }
    if (std::count(target.begin(), target.end(), -1) != 1) {
        return nullptr;
    }
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{target.size()}, target);
}

// Copies of the ports of a compiled model, which outlive it.
std::vector<ov::Output<const ov::Node>> copy_ports(const std::vector<ov::Output<const ov::Node>>& ports, bool outputs) {
    std::vector<ov::Output<const ov::Node>> copies;
    for (const auto& port : ports) {
        auto param = std::make_shared<ov::op::v0::Parameter>(port.get_element_type(), port.get_partial_shape());
        param->output(0).get_tensor().set_names(port.get_names());
        std::shared_ptr<ov::Node> node = param;
        if (outputs) {
            node = std::make_shared<ov::op::v0::Result>(param);
        }
        node->set_friendly_name(port.get_node()->get_friendly_name());
        copies.emplace_back(node->output(0));
    }
    return copies;
}

// The Gather of the sampled rows before the LM head, the one reader of
// sampled_tokens_indices, or none.
std::shared_ptr<ov::Node> sampled_rows_gather(const std::shared_ptr<ov::Model>& model) {
    const auto readers = model->input("sampled_tokens_indices").get_target_inputs();
    if (readers.size() != 1 || !ov::is_type<ov::op::v8::Gather>(readers.begin()->get_node())) {
        return nullptr;
    }
    return readers.begin()->get_node()->shared_from_this();
}

bool same_value(const ov::op::v0::Constant& a, const ov::op::v0::Constant& b) {
    return a.get_element_type() == b.get_element_type() && a.get_shape() == b.get_shape() &&
           std::memcmp(a.get_data_ptr(), b.get_data_ptr(), a.get_byte_size()) == 0;
}

// GPU workaround. A GPU builds a PA op with its settings (scale, sliding
// window, alibi, sinks) taken from Constants, and the PA blocks of a variant
// fold into one body, which keeps a Constant only if it is the same in every
// layer. A model whose settings differ between layers runs 1:1 on a GPU.
bool pa_settings_alike(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::Node> first;
    for (const auto& node : model->get_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        if (!first) {
            first = node;
            continue;
        }
        for (std::size_t i = 3; i < node->get_input_size(); ++i) {
            const auto setting = node->get_input_node_shared_ptr(i);
            const auto first_setting = first->get_input_node_shared_ptr(i);
            if ((ov::is_type<ov::op::v0::Constant>(setting) || ov::is_type<ov::op::v0::Constant>(first_setting)) &&
                setting != first_setting) {
                return false;
            }
        }
    }
    return true;
}

std::shared_ptr<ov::Model> derive_pa_semi_static_model(const std::shared_ptr<ov::Model>& base_model,
                                                       std::size_t chunk_size) {
    auto derived = base_model->clone();
    // A variant returns the hidden states of its tokens: the pick of the
    // sampled rows and the LM head run in the LM head model.
    const auto sampled = derived->input("sampled_tokens_indices").get_node_shared_ptr();
    const auto logits = derived->get_results();
    derived->add_results({std::make_shared<ov::op::v0::Result>(sampled_rows_gather(derived)->input_value(0))});
    for (const auto& result : logits) {
        derived->remove_result(result);
    }
    derived->remove_parameter(ov::as_type_ptr<ov::op::v0::Parameter>(sampled));
    derived->reshape({{"input_ids", ov::PartialShape{1, static_cast<int64_t>(chunk_size)}},
                      {"position_ids", ov::PartialShape{1, static_cast<int64_t>(chunk_size)}}});
    for (const auto& node : derived->get_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node) && node->get_input_shape(0)[0] != chunk_size) {
            return nullptr;  // The layers do not keep the token count
        }
    }
    derived->set_friendly_name(base_model->get_friendly_name() + "_pa_token_" + std::to_string(chunk_size));
    return derived;
}

// Whether the model has its shapes static outside its PA ops and their inputs.
// A RoPE table cut to max_context_len, for one, is not.
bool static_outside_pa(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        for (const auto& output : node->outputs()) {
            if (output.get_partial_shape().is_dynamic()) {
                return false;
            }
        }
    }
    return true;
}

// GPU workaround. A GPU cannot build a PA op with a fixed token count, see
// GPUDynamicPATokens, so the PA blocks NPUW cuts out of a variant compile with a
// dynamic one. The blocks carry the "pa" tag, and this is their compile stage.
ov::npuw::v1::subgraphs::PatternRegistration compile_pa_blocks_with_dynamic_tokens() {
    ov::npuw::v1::subgraphs::PatternRegistration pa_blocks;
    pa_blocks.tag = "pa";
    pa_blocks.compile_stage = [](ov::npuw::v1::subgraphs::CompiledPipeline& pipeline,
                                 ov::npuw::v1::subgraphs::Context&) {
        pipeline.compile_executor = [](ov::npuw::v1::subgraphs::CompileContext& block) {
            const auto relaxed = block.model->clone();
            NPUW_ASSERT(ov::npuw::GPUDynamicPATokens().run_on_model(relaxed));
            block.compiled_model = block.compile_model(relaxed, "", block.devices);
        };
    };
    return pa_blocks;
}

struct SemiStaticModels {
    std::map<std::size_t, ov::SoPtr<ov::ICompiledModel>> variants;
    ov::SoPtr<ov::ICompiledModel> lm_head;
};

// The variants are NPUW models, partitioned by make_variant_config(). The LM
// head is one more, compiled for one row like the NPUW LLM shared head, with
// its weights in the same bank.
SemiStaticModels compile_pa_semi_static_variants(const std::shared_ptr<ov::Model>& base_model,
                                                 const std::shared_ptr<const ov::IPlugin>& plugin,
                                                 const ov::AnyMap& variant_config,
                                                 const std::string& pa_device) {
    ov::npuw::v1::subgraphs::PatternRegistry pa_blocks;
    ov::npuw::v1::subgraphs::ScopedPatternRegistration gpu_workaround;
    if (is_gpu(pa_device)) {
        gpu_workaround = pa_blocks.add(compile_pa_blocks_with_dynamic_tokens());
    }

    const auto prepared = ov::npuw::PACompiledModel::prepare_variant_model(base_model);
    if (prepared && is_gpu(pa_device) && !pa_settings_alike(prepared)) {
        LOG_WARN("PA: the PA settings differ between layers, which a GPU cannot fold; every dispatch runs 1:1");
        return {};
    }
    std::map<std::size_t, std::shared_ptr<ov::Model>> derived;
    for (const auto chunk_size : kChunkSizes) {
        auto variant = prepared ? derive_pa_semi_static_model(prepared, chunk_size) : nullptr;
        if (!variant) {
            LOG_WARN("PA: the model does not take its tokens as [1, tokens]; every dispatch runs 1:1");
            return {};
        }
        derived.emplace(chunk_size, std::move(variant));
    }

    // Every subgraph is a function, its weights in the shared bank, unless a
    // subgraph that is not repeated has a dynamic shape: then those keep their
    // weights in each variant.
    auto config = variant_config;
    if (!static_outside_pa(derived.begin()->second)) {
        LOG_INFO("PA: the model has dynamic shapes outside its PA ops; its unique subgraphs are no functions");
        config.erase(std::string(::intel_npu::NPUW_FUNCALL_FOR_ALL::key()));
    }
    SemiStaticModels compiled;
    for (const auto& [chunk_size, model] : derived) {
        compiled.variants.emplace(chunk_size,
                                  std::make_shared<ov::npuw::CompiledModel>(model, plugin, config, &pa_blocks));
        LOG_INFO("PA: compiled semi-static variant chunk_size=" << chunk_size << " through NPUW");
    }
    auto lm_head_config = config;
    lm_head_config.erase(std::string(::intel_npu::NPUW_FUNCALL_ASYNC::key()));
    lm_head_config[std::string(::intel_npu::NPUW_ONLINE_PIPELINE::key())] = std::string("NONE");
    compiled.lm_head =
        std::make_shared<ov::npuw::CompiledModel>(ov::npuw::PACompiledModel::make_lm_head_model(prepared),
                                                  plugin,
                                                  lm_head_config);
    LOG_INFO("PA: compiled the LM head through NPUW");
    return compiled;
}

}  // anonymous namespace

std::shared_ptr<ov::Model> ov::npuw::PACompiledModel::prepare_variant_model(
    const std::shared_ptr<ov::Model>& base_model) {
    for (const char* name : {"input_ids", "position_ids"}) {
        const auto& rank = base_model->input(name).get_partial_shape().rank();
        OPENVINO_ASSERT(rank.is_static() && rank.get_length() == 1, "PA: '", name, "' is not a 1-D token stream");
    }
    auto model = base_model->clone();

    // The variants share one weights bank, which tells weights apart by the
    // memory of their Constants. Clones share that memory, but a Constant NPUW
    // makes anew in each variant does not: it is freed with its variant and
    // the next one puts another weight there. NPUW converts bf16 weights that
    // way, so they are converted here, once, as the NPUW LLM path does.
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16).run_on_model(model);

    // The inputs that stay token-first, with the shapes they have for it.
    std::vector<std::pair<ov::Input<ov::Node>, ov::PartialShape>> token_first;
    std::vector<std::shared_ptr<ov::Node>> pa_ops;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        pa_ops.push_back(node);
        // Queries, keys and values: [tokens, heads * head_size].
        for (std::size_t i = 0; i < 3; ++i) {
            token_first.emplace_back(node->input(i), node->get_input_partial_shape(i));
        }
        // The settings a PA op computes from Constants become Constants. A
        // model with sliding window attention has such a window in some layers
        // and a Constant in the others, and the PA blocks must be alike to fold.
        for (std::size_t i = 3; i < node->get_input_size(); ++i) {
            if (const auto value = ov::util::get_constant_from_source(node->input_value(i))) {
                node->input(i).replace_source_output(value);
            }
        }
        // The result returns to the layers through a Reshape to
        // [tokens, 1, heads, head_size], now to [1, tokens, heads, head_size].
        for (const auto& reader : node->output(0).get_target_inputs()) {
            auto shape = reader.get_node()->get_output_partial_shape(0);
            if (!ov::is_type<ov::op::v1::Reshape>(reader.get_node()) || shape.size() != 4 || shape[1] != 1) {
                return nullptr;
            }
            std::swap(shape[0], shape[1]);
            const auto target = reshape_target(shape);
            if (!target) {
                return nullptr;
            }
            reader.get_node()->input(1).replace_source_output(target);
            // The Transpose that follows shares its order with the ones before
            // the PA op, which are in another block of a variant. It takes its own.
            for (const auto& transpose : reader.get_node()->output(0).get_target_inputs()) {
                if (ov::is_type<ov::op::v1::Transpose>(transpose.get_node())) {
                    const auto order = transpose.get_node()->input_value(1).get_node_shared_ptr();
                    transpose.get_node()->input(1).replace_source_output(
                        order->clone_with_new_inputs(order->input_values()));
                }
            }
        }
    }
    // The Gather of the sampled rows: [tokens, 1, hidden].
    const auto gather = sampled_rows_gather(model);
    if (!gather) {
        return nullptr;
    }
    token_first.emplace_back(gather->input(0), gather->get_input_partial_shape(0));

    // Settings alike in every layer become one Constant, which the folded PA
    // block keeps in its body.
    for (std::size_t i = 3; !pa_ops.empty() && i < pa_ops.front()->get_input_size(); ++i) {
        const auto first = ov::as_type_ptr<ov::op::v0::Constant>(pa_ops.front()->get_input_node_shared_ptr(i));
        const auto alike = [&](const std::shared_ptr<ov::Node>& op) {
            const auto setting = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(i));
            return setting && same_value(*setting, *first);
        };
        if (!first || !std::all_of(pa_ops.begin(), pa_ops.end(), alike)) {
            continue;
        }
        for (const auto& op : pa_ops) {
            op->input(i).replace_source_output(first);
        }
    }

    for (const char* name : {"input_ids", "position_ids"}) {
        const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(model->input(name).get_node_shared_ptr());
        param->set_partial_shape(ov::PartialShape{1, -1});
        for (const auto& unsqueeze : param->output(0).get_target_inputs()) {
            for (const auto& reader : unsqueeze.get_node()->output(0).get_target_inputs()) {
                reader.replace_source_output(param->output(0));
            }
        }
    }
    for (const auto& [input, shape] : token_first) {
        const auto target = reshape_target(shape);
        if (!target) {
            return nullptr;
        }
        input.replace_source_output(std::make_shared<ov::op::v1::Reshape>(input.get_source_output(), target, false));
    }
    model->validate_nodes_and_infer_types();
    return model;
}

std::shared_ptr<ov::Model> ov::npuw::PACompiledModel::make_lm_head_model(const std::shared_ptr<ov::Model>& base_model) {
    auto model = base_model->clone();
    const auto gather = sampled_rows_gather(model);
    OPENVINO_ASSERT(gather, "PA: no Gather of the sampled rows before the LM head");
    auto shape = gather->get_output_partial_shape(0);
    shape[0] = 1;
    auto rows = std::make_shared<ov::op::v0::Parameter>(gather->get_output_element_type(0), shape);
    gather->output(0).replace(rows->output(0));
    auto lm_head = std::make_shared<ov::Model>(model->get_results(),
                                               ov::ParameterVector{rows},
                                               base_model->get_friendly_name() + "_lm_head");
    lm_head->validate_nodes_and_infer_types();
    return lm_head;
}

ov::AnyMap ov::npuw::PACompiledModel::make_variant_config(const ov::AnyMap& properties,
                                                          const std::string& pa_device,
                                                          const std::string& weights_bank,
                                                          const std::optional<util::NPUDesc>& npudesc) {
    // The variants start from the NPU defaults of the NPUW LLM path. On top of
    // them every PA op is a block of its own, kept off NPU, and the static
    // subgraphs around them fold onto NPU and share one weights bank across
    // the variants, which are clones of one model. A variant returns the
    // hidden states of all its tokens, so there is no last token to slice out.
    // The caller's properties override these defaults, and extend the
    // compilation mode parameters.
    auto config = util::get_default_common_config(npudesc);
    config.erase(std::string(::intel_npu::NPUW_SLICE_OUT::key()));
    config[std::string(::intel_npu::NPUW_DEVICES::key())] = "NPU," + pa_device;
    if (is_gpu(pa_device)) {
        // GPU workaround. At f16 the GPU drops the convert F16IC puts on an
        // f16 input and adds a residual in place into the input buffer, which
        // crashes. With f32 links there is no such input.
        config[std::string(::intel_npu::NPUW_F16IC::key())] = std::string("NO");
    }
    config[std::string(::intel_npu::NPUW_ONLINE_PIPELINE::key())] = std::string("REP");
    config[std::string(::intel_npu::NPUW_ONLINE_ISOLATE::key())] = std::string("Op:PagedAttentionExtension/pa");
    config[std::string(::intel_npu::NPUW_ONLINE_AVOID::key())] = std::string("Op:PagedAttentionExtension/NPU");
    config[std::string(::intel_npu::NPUW_ONLINE_KEEP_BLOCKS_TAGGED::key())] = std::string("pa");
    // A variant is a plain NPUW model: the options of the other front-ends
    // (NPUW_LLM_* and the like) are not its own, and NPUW would reject them.
    ::intel_npu::OptionsDesc npuw_options;
    ::intel_npu::registerNPUWOptions(npuw_options);
    const auto compilation_mode_params = std::string(::intel_npu::COMPILATION_MODE_PARAMS::key());
    for (const auto& [key, value] : properties) {
        if (key.find("NPUW") != std::string::npos && !npuw_options.has(key)) {
            continue;
        }
        if (key == compilation_mode_params) {
            config[key] =
                ov::npuw::util::merge_compilation_mode_params(config[key].as<std::string>(), value.as<std::string>());
        } else {
            config[key] = value;
        }
    }

    // Nor does a partitioning the caller chose for the whole model apply to a
    // variant, or a device id: it names an NPU, and NPUW would hand it to the
    // PA device as well.
    config.erase(std::string(::intel_npu::NPUW_PLAN::key()));
    config.erase(ov::device::id.name());
    config[std::string(::intel_npu::NPUW_WEIGHTS_BANK::key())] = weights_bank;
    return config;
}

ov::npuw::PACompiledModel::DynamicModel ov::npuw::PACompiledModel::compile_dynamic(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    // An env var, not an option, so it stays out of user configs.
    const char* device_env = std::getenv("OPENVINO_NPUW_PA_DEVICE");
    const std::string device = (device_env != nullptr && device_env[0] != '\0') ? device_env : "CPU";
    OPENVINO_ASSERT(device == "CPU" || is_gpu(device),
                    "The PagedAttention device is CPU or a GPU, got OPENVINO_NPUW_PA_DEVICE=",
                    device);

    bool has_past_lens = false, has_cache = false;
    for (const auto& input : model->inputs()) {
        const auto& name = input.get_any_name();
        has_past_lens |= (name == "past_lens");
        has_cache |= ov::npuw::util::is_pa_kv_cache_name(name);
    }
    OPENVINO_ASSERT(has_past_lens && has_cache,
                    "PACompiledModel expects the continuous-batching PA model "
                    "(past_lens + key_cache/value_cache inputs)");

    // NPU* keys configure this plugin and DEVICE_ID names an NPU device; the
    // executing device would reject both. Everything else is forwarded.
    ov::AnyMap inner_config;
    for (const auto& [key, value] : properties) {
        if (ov::npuw::util::starts_with(key, "NPU") || key == ov::device::id.name()) {
            continue;
        }
        inner_config.emplace(key, value);
    }
    if (is_gpu(device)) {
        // GPU workaround. With its compressed cache, the default for a model
        // with 4-bit weights, a GPU gives NaN from a PA op of a fixed token
        // count, as the variants have them. An f16 cache does not, so the GPU
        // gets one unless the caller asks for a precision.
        inner_config.emplace(ov::hint::kv_cache_precision.name(), ov::element::f16);
    }

    LOG_INFO("PA: compiling the dynamic PA model 1:1 on " << device);
    auto compiled = plugin->get_core()->compile_model(model, device, inner_config);
    OPENVINO_ASSERT(compiled != nullptr, "PACompiledModel requires a valid inner compiled model");
    return {device, std::move(compiled)};
}

ov::npuw::PACompiledModel::PACompiledModel(const std::shared_ptr<ov::Model>& model,
                                           const std::shared_ptr<const ov::IPlugin>& plugin,
                                           const ov::AnyMap& properties)
    : PACompiledModel(model, plugin, properties, compile_dynamic(model, plugin, properties)) {}

// The ports are the inner model's, see inputs(). The CB pipeline allocates the
// cache pools from this model's context when the execution device is a GPU, so
// with PA on GPU the context is the dynamic model's, and holds the GPU plugin
// as long as it lives. The CPU has none.
ov::SoPtr<ov::IRemoteContext> ov::npuw::PACompiledModel::pa_device_context(const DynamicModel& dynamic) {
    if (!is_gpu(dynamic.device)) {
        return {};
    }
    auto context = dynamic.compiled->get_context();
    if (!context._so) {
        context._so = dynamic.compiled._so;
    }
    return context;
}

ov::npuw::PACompiledModel::PACompiledModel(const std::shared_ptr<ov::Model>& model,
                                           const std::shared_ptr<const ov::IPlugin>& plugin,
                                           const ov::AnyMap& properties,
                                           DynamicModel dynamic)
    : ov::npuw::ICompiledModel(nullptr, plugin, pa_device_context(dynamic)),
      m_compiled_model(std::move(dynamic.compiled)),
      m_block_size(cache_block_size(dynamic.device, *m_compiled_model)) {
    const auto& device = dynamic.device;
    if (is_chunkable_pa_model(model)) {
        OPENVINO_ASSERT(m_block_size > 0u, "PA: no cache block size for ", device);
        // One bank for all the variants, unless the caller names one.
        const auto bank_it = properties.find(std::string(::intel_npu::NPUW_WEIGHTS_BANK::key()));
        const auto caller_bank = bank_it == properties.end() ? std::string{} : bank_it->second.as<std::string>();
        const auto bank = caller_bank.empty() ? ov::npuw::util::generate_random_string() : caller_bank;
        auto variant_config =
            make_variant_config(properties, device, bank, util::extract_npu_descriptor(plugin, properties));
        // NPUW builds the PA blocks of the variants as new models, without the
        // rt_info runtime options the CPU may take its cache settings from and
        // without the 4-bit weights the GPU picks a u4 cache for. Both read the
        // same cache pools, so the variants take the dynamic model's effective
        // settings.
        const auto cache_keys = is_gpu(device) ? std::vector<std::string>{ov::hint::kv_cache_precision.name()}
                                               : std::vector<std::string>{ov::key_cache_precision.name(),
                                                                          ov::value_cache_precision.name(),
                                                                          ov::key_cache_group_size.name(),
                                                                          ov::value_cache_group_size.name()};
        for (const auto& key : cache_keys) {
            variant_config[key] = m_compiled_model->get_property(key);
        }
        auto compiled = compile_pa_semi_static_variants(model, plugin, variant_config, device);
        m_semi_static_models = std::move(compiled.variants);
        m_lm_head = std::move(compiled.lm_head);
    } else {
        LOG_INFO("PA: model is outside the chunkable flat-token contract; every dispatch runs 1:1");
    }
    LOG_INFO("PA: " << m_semi_static_models.size() << " semi-static variant(s), PA ops on " << device);
    if (m_semi_static_models.empty()) {
        return;
    }
    // The variants serve every dispatch. The dynamic model, which holds the
    // weights of the whole model, goes, and its ports and properties stay.
    m_inputs = copy_ports(m_compiled_model->inputs(), false);
    m_outputs = copy_ports(m_compiled_model->outputs(), true);
    const auto supported =
        m_compiled_model->get_property(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>();
    for (const auto& property : supported) {
        m_properties[property] = m_compiled_model->get_property(property);
    }
    m_compiled_model = {};
}

const std::vector<ov::Output<const ov::Node>>& ov::npuw::PACompiledModel::inputs() const {
    return m_compiled_model ? m_compiled_model->inputs() : m_inputs;
}

const std::vector<ov::Output<const ov::Node>>& ov::npuw::PACompiledModel::outputs() const {
    return m_compiled_model ? m_compiled_model->outputs() : m_outputs;
}

void ov::npuw::PACompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW_NOT_IMPLEMENTED("PACompiledModel does not support export_model()");
}

std::shared_ptr<const ov::Model> ov::npuw::PACompiledModel::get_runtime_model() const {
    OPENVINO_ASSERT(m_compiled_model, "PACompiledModel: the variants have no runtime model of one device");
    return m_compiled_model->get_runtime_model();
}

void ov::npuw::PACompiledModel::set_property(const ov::AnyMap& properties) {
    // A clear error instead of the executing device's "unsupported property".
    for (const auto& [key, value] : properties) {
        if (ov::npuw::util::starts_with(key, "NPU")) {
            OPENVINO_THROW("PACompiledModel: '", key, "' cannot be changed after the model is compiled");
        }
    }
    OPENVINO_ASSERT(m_compiled_model, "PACompiledModel: properties cannot be changed after the model is compiled");
    m_compiled_model->set_property(properties);
}

ov::Any ov::npuw::PACompiledModel::get_property(const std::string& name) const {
    // Everything but NPUW_PA is the executing device's, including
    // execution_devices, which the CB pipeline reads to pick its block size.
    if (name == std::string(::intel_npu::NPUW_PA::key())) {
        return true;
    }
    const auto get = [&](const std::string& key) {
        if (m_compiled_model) {
            return m_compiled_model->get_property(key);
        }
        const auto it = m_properties.find(key);
        OPENVINO_ASSERT(it != m_properties.end(), "PACompiledModel: unsupported property ", key);
        return it->second;
    };
    if (name == ov::supported_properties.name()) {
        auto props = get(name).as<std::vector<ov::PropertyName>>();
        props.emplace_back(std::string(::intel_npu::NPUW_PA::key()), ov::PropertyMutability::RO);
        return props;
    }
    return get(name);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::PACompiledModel::create_sync_infer_request() const {
    auto self = std::static_pointer_cast<const ov::ICompiledModel>(shared_from_this());
    auto inner_request = m_compiled_model ? m_compiled_model->create_infer_request() : nullptr;
    return std::make_shared<PAInferRequest>(self,
                                            std::move(inner_request),
                                            m_semi_static_models,
                                            m_lm_head,
                                            m_block_size);
}

ov::npuw::PAInferRequest::PAInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model,
                                         ov::SoPtr<ov::IAsyncInferRequest> inner_request,
                                         const std::map<std::size_t, ov::SoPtr<ov::ICompiledModel>>& variants,
                                         const ov::SoPtr<ov::ICompiledModel>& lm_head,
                                         std::size_t block_size)
    : ov::ISyncInferRequest(compiled_model),
      m_inner_request(std::move(inner_request)),
      m_block_size(block_size) {
    for (const auto& input : get_inputs()) {
        m_inputs_by_name.emplace(input.get_any_name(), input);
    }
    // Without the dynamic model the request holds the tensors, allocated empty
    // as a device request does, so the pipeline can resize them in place.
    if (!m_inner_request) {
        for (const auto& ports : {get_inputs(), get_outputs()}) {
            for (const auto& port : ports) {
                ov::ISyncInferRequest::set_tensor(
                    port,
                    ov::get_tensor_impl(ov::Tensor(port.get_element_type(), port.get_partial_shape().get_min_shape())));
            }
        }
    }

    for (const auto& [chunk_size, compiled] : variants) {
        ChunkRequest chunk;
        chunk.request = compiled->create_infer_request();
        OPENVINO_ASSERT(chunk.request != nullptr, "PA chunk model requires a valid infer request");
        for (const auto& input : compiled->inputs()) {
            chunk.inputs.emplace(input.get_any_name(), input);
        }
        chunk.hidden = compiled->outputs().front();
        m_chunk_requests.emplace(chunk_size, std::move(chunk));
    }
    if (!m_chunk_requests.empty()) {
        m_lm_head_request = lm_head->create_infer_request();
        m_logits_node = get_outputs().front().get_node();
    }
}

ov::npuw::pa::Dispatch ov::npuw::PAInferRequest::parse_dispatch() const {
    const auto get = [&](const char* name) {
        auto it = m_inputs_by_name.find(name);
        OPENVINO_ASSERT(it != m_inputs_by_name.end(), "PA model has no '", name, "' input");
        return get_tensor(it->second);
    };

    pa::Dispatch d;
    d.past_lens = read_vec<int32_t>(get("past_lens"));
    d.subsequence_begins = read_vec<int32_t>(get("subsequence_begins"));
    const auto mcl_vec = read_vec<int32_t>(get("max_context_len"));
    OPENVINO_ASSERT(!mcl_vec.empty(), "PA dispatch: max_context_len is not set");
    d.max_context_len = mcl_vec.front();

    // Embedding models have no input_ids; M-RoPE position_ids carry the token
    // count in the last dim.
    if (m_inputs_by_name.count("input_ids") > 0) {
        d.input_ids_size = static_cast<int64_t>(get("input_ids")->get_size());
    }
    const auto& pos_shape = get("position_ids")->get_shape();
    OPENVINO_ASSERT(!pos_shape.empty(), "PA dispatch: position_ids has no shape");
    d.position_ids_token_count = static_cast<int64_t>(pos_shape.back());

    // Eviction models carry per-layer block tables instead and run 1:1.
    if (m_inputs_by_name.count("block_indices") > 0) {
        d.has_block_table = true;
        d.block_indices = read_vec<int32_t>(get("block_indices"));
        d.block_indices_begins = read_vec<int32_t>(get("block_indices_begins"));
    }
    if (m_inputs_by_name.count("sampled_tokens_indices") > 0) {
        d.has_sampled_tokens = true;
        d.sampled_tokens_indices = read_vec<int64_t>(get("sampled_tokens_indices"));
    }
    return d;
}

void ov::npuw::PAInferRequest::run_chunk(ChunkRequest& chunk,
                                         const pa::Dispatch& d,
                                         int64_t global_start,
                                         int64_t n_chunk_tokens) {
    const auto set = [&](const char* name, const ov::SoPtr<ov::ITensor>& tensor) {
        auto it = chunk.inputs.find(name);
        OPENVINO_ASSERT(it != chunk.inputs.end(), "PA chunk model has no '", name, "' input");
        chunk.request->set_tensor(it->second, tensor);
    };
    const auto inner = [&](const char* name) {
        return get_tensor(m_inputs_by_name.at(name));
    };

    // The caller's tensors outlive this infer, so the chunk can view them.
    const auto slice = [&](const char* name, int64_t start, int64_t n) {
        return ov::npuw::util::view(inner(name), 0, static_cast<std::size_t>(start), static_cast<std::size_t>(n));
    };

    // A variant takes its tokens as [1, tokens], the dynamic model as [tokens].
    const auto tokens = [&](const char* name) {
        const auto view = slice(name, global_start, n_chunk_tokens);
        if (chunk.inputs.at(name).get_partial_shape().size() == 1) {
            return view;
        }
        const ov::Shape shape = {1, static_cast<std::size_t>(n_chunk_tokens)};
        return ov::get_tensor_impl(ov::Tensor(view->get_element_type(), shape, view->data()));
    };
    set("input_ids", tokens("input_ids"));
    set("position_ids", tokens("position_ids"));

    // The subsequences the chunk's tokens belong to, each past its tokens
    // before the chunk, with the blocks its context fills by the chunk's end,
    // as the pipeline gives them for a dispatch. A GPU sizes a prefill by the
    // length of the block table.
    const auto& sub = d.subsequence_begins;
    const auto first = static_cast<int32_t>(global_start);
    const auto last = static_cast<int32_t>(global_start + n_chunk_tokens);
    const auto block_size = static_cast<int32_t>(m_block_size);
    const auto seq = std::upper_bound(sub.begin(), sub.end(), first) - sub.begin() - 1;
    std::vector<int32_t> past_lens;
    std::vector<int32_t> subsequence_begins = {0};
    std::vector<int32_t> block_indices;
    std::vector<int32_t> block_indices_begins = {0};
    auto seq_end = seq;
    for (; sub[seq_end] < last; ++seq_end) {
        const auto begin = std::max(sub[seq_end], first);
        const auto end = std::min(sub[seq_end + 1], last);
        const auto past = d.past_lens[seq_end] + (begin - sub[seq_end]);
        past_lens.push_back(past);
        subsequence_begins.push_back(end - first);
        const auto blocks = d.block_indices.begin() + d.block_indices_begins[seq_end];
        block_indices.insert(block_indices.end(), blocks, blocks + (past + end - begin + block_size - 1) / block_size);
        block_indices_begins.push_back(static_cast<int32_t>(block_indices.size()));
    }
    set("past_lens", make_vec_tensor(past_lens));
    set("subsequence_begins", make_vec_tensor(subsequence_begins));
    set("block_indices", make_vec_tensor(block_indices));
    set("block_indices_begins", make_vec_tensor(block_indices_begins));
    if (m_inputs_by_name.count("score_aggregation_window") > 0) {
        set("score_aggregation_window", slice("score_aggregation_window", seq, seq_end - seq));
    }

    set("max_context_len", inner("max_context_len"));
    for (const auto& [name, port] : chunk.inputs) {
        if (ov::npuw::util::is_pa_kv_cache_name(name)) {
            chunk.request->set_tensor(port, get_tensor(m_inputs_by_name.at(name)));
        }
    }

    chunk.request->infer();

    // The hidden states of the sampled tokens in this chunk, in their rows of
    // the caller's output.
    const auto out = chunk.request->get_tensor(chunk.hidden);
    NPUW_ASSERT(out->get_element_type() == m_sampled_hidden->get_element_type());
    const auto row_bytes = m_sampled_hidden->get_element_type().size() * m_sampled_hidden->get_shape().back();
    const auto* src = static_cast<const uint8_t*>(out->data());
    auto* dst = static_cast<uint8_t*>(m_sampled_hidden->data());
    for (std::size_t i = 0; i < d.sampled_tokens_indices.size(); ++i) {
        const auto g = d.sampled_tokens_indices[i];
        if (g >= global_start && g < global_start + n_chunk_tokens) {
            std::memcpy(dst + i * row_bytes, src + (g - global_start) * row_bytes, row_bytes);
        }
    }
}

void ov::npuw::PAInferRequest::infer_chunked(const pa::Dispatch& d) {
    const auto rows = d.sampled_tokens_indices.size();
    const auto sized = [&](const ov::Output<const ov::Node>& port) {
        const auto& shape = port.get_partial_shape();
        return ov::get_tensor_impl(ov::Tensor(port.get_element_type(),
                                              ov::Shape{rows,
                                                        static_cast<std::size_t>(shape[1].get_length()),
                                                        static_cast<std::size_t>(shape[2].get_length())}));
    };
    const auto& lm_head = m_lm_head_request->get_compiled_model();
    m_sampled_hidden = sized(lm_head->inputs().front());
    m_chunked_logits = sized(get_outputs().front());

    const bool verbose = ov::npuw::get_log_level() >= ov::npuw::LogLevel::Verbose;
    std::ostringstream plan;

    const auto& sub = d.subsequence_begins;
    const auto is_decode = [&](int64_t seq) {
        return sub[seq + 1] - sub[seq] == 1;
    };
    for (int64_t s = 0, end = 0; s < d.sequences(); s = end) {
        // A sequence, or a decode batch: one-token sequences in a row.
        end = s + 1;
        while (is_decode(s) && end < d.sequences() && is_decode(end)) {
            ++end;
        }
        const auto seq_len = sub[end] - sub[s];
        int64_t off = 0;
        if (verbose) {
            plan << (s ? "; " : "") << "seq" << s << "=";
        }
        while (off < seq_len) {
            const auto remaining = seq_len - off;
            // The largest variant that fits, down to the 1-token one.
            const auto it = m_chunk_requests.lower_bound(static_cast<std::size_t>(remaining));
            NPUW_ASSERT(it != m_chunk_requests.end());
            const auto n = static_cast<int64_t>(it->first);
            if (verbose) {
                plan << (off ? "+" : "") << n;
            }
            run_chunk(it->second, d, sub[s] + off, n);
            off += n;
        }
    }
    if (verbose) {
        LOG_VERB("PA dispatch #" << m_dispatch_idx << ": chunked " << plan.str());
    }
    // One row at a time, as the LM head takes one.
    for (std::size_t row = 0; row < rows; ++row) {
        m_lm_head_request->set_tensor(lm_head->inputs().front(), ov::npuw::util::view(m_sampled_hidden, 0, row, 1));
        m_lm_head_request->set_tensor(lm_head->outputs().front(), ov::npuw::util::view(m_chunked_logits, 0, row, 1));
        m_lm_head_request->infer();
    }
}

void ov::npuw::PAInferRequest::log_dispatch_io(bool outputs) const {
    if (ov::npuw::get_log_level() < ov::npuw::LogLevel::Verbose) {
        return;
    }
    LOG_VERB("PA dispatch #" << m_dispatch_idx << (outputs ? " outputs:" : " inputs:"));
    LOG_BLOCK();
    for (const auto& port : outputs ? get_outputs() : get_inputs()) {
        const auto& name = port.get_any_name();
        if (ov::npuw::util::is_pa_kv_cache_name(name)) {
            continue;  // The cache pools, on a GPU device tensors
        }
        const auto tensor = get_tensor(port);
        LOG_VERB(name << ": " << ov::npuw::util::TensorBrief{tensor});
    }
}

void ov::npuw::PAInferRequest::infer() {
    log_dispatch_io(/*outputs=*/false);
    const auto dispatch = parse_dispatch();
    pa::validate_dispatch(dispatch, m_block_size, m_dispatch_idx);
    LOG_VERB("PA dispatch #" << m_dispatch_idx << ": " << dispatch.sequences() << " subsequence(s), "
                             << dispatch.tokens() << " token(s), " << dispatch.sampled_tokens_indices.size()
                             << " sampled");
    if (!m_chunk_requests.empty()) {
        infer_chunked(dispatch);
        m_serve_chunked_logits = true;
    } else {
        m_serve_chunked_logits = false;
        m_inner_request->infer();
    }
    log_dispatch_io(/*outputs=*/true);
    ++m_dispatch_idx;
}

ov::SoPtr<ov::ITensor> ov::npuw::PAInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    if (m_serve_chunked_logits && port.get_node() == m_logits_node) {
        return m_chunked_logits;
    }
    return m_inner_request ? m_inner_request->get_tensor(port) : ov::ISyncInferRequest::get_tensor(port);
}

void ov::npuw::PAInferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                                          const ov::SoPtr<ov::ITensor>& tensor) {
    if (m_inner_request) {
        m_inner_request->set_tensor(port, tensor);
    } else {
        ov::ISyncInferRequest::set_tensor(port, tensor);
    }
}

void ov::npuw::PAInferRequest::check_tensors() const {
    // The inner request checks its tensors itself, set_tensor() checks the others.
}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::PAInferRequest::query_state() const {
    return m_inner_request ? m_inner_request->query_state() : std::vector<ov::SoPtr<ov::IVariableState>>{};
}

std::vector<ov::ProfilingInfo> ov::npuw::PAInferRequest::get_profiling_info() const {
    return m_inner_request ? m_inner_request->get_profiling_info() : std::vector<ov::ProfilingInfo>{};
}

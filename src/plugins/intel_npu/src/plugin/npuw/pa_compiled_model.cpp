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
#include "npuw_transformations/pa_variant_layout.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "partitioning/traits.hpp"
#include "transformations/convert_precision.hpp"
#include "util.hpp"
#include "v1/subgraph_pipeline.hpp"

namespace {

// GPU, or one of several GPUs such as GPU.1.
bool is_gpu(const std::string& device) {
    return ov::npuw::util::starts_with(device, "GPU");
}

// The device the PA ops run on. An env var, not an option, so it stays out of
// user configs.
std::string pa_device() {
    const char* device_env = std::getenv("OPENVINO_NPUW_PA_DEVICE");
    const std::string device = (device_env != nullptr && device_env[0] != '\0') ? device_env : "CPU";
    OPENVINO_ASSERT(device == "CPU" || is_gpu(device),
                    "The PagedAttention device is CPU or a GPU, got OPENVINO_NPUW_PA_DEVICE=",
                    device);
    return device;
}

// The CB pipeline allocates the cache pools from this model's context when the
// execution device is a GPU, so with PA on a GPU the context is that GPU's.
ov::SoPtr<ov::IRemoteContext> pa_device_context(const std::shared_ptr<const ov::IPlugin>& plugin) {
    const auto device = pa_device();
    return is_gpu(device) ? plugin->get_core()->get_default_context(device) : ov::SoPtr<ov::IRemoteContext>{};
}

// The token counts of the variants. The one-token variant takes what the others leave.
constexpr std::array<std::size_t, 5> kChunkSizes = {1024u, 128u, 8u, 4u, 1u};
static_assert(kChunkSizes.back() == 1u);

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

// The inputs that carry one row per token, the ones a chunk takes its rows of.
constexpr std::array<const char*, 4> kTokenInputs = {"input_ids", "inputs_embeds", "per_layer_inputs", "position_ids"};

// The inputs run_chunk can rebase per chunk. A model with any other input
// (M-RoPE, token types, per-layer block tables, eviction) runs every dispatch 1:1.
bool is_chunkable_pa_model(const std::shared_ptr<ov::Model>& model) {
    static const std::unordered_set<std::string> supported = {"input_ids",
                                                              "inputs_embeds",
                                                              "per_layer_inputs",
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
    for (const char* required : {"position_ids",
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
    // The tokens come as ids, or as embeddings in a VLM.
    const bool embeds = seen.count("inputs_embeds") > 0;
    if (embeds == (seen.count("input_ids") > 0)) {
        return false;
    }
    // A flat token stream, which SDPAToPagedAttention unsqueezes for the layers.
    for (const char* name : {embeds ? "inputs_embeds" : "input_ids", "position_ids"}) {
        const auto input = model->input(name);
        const auto& rank = input.get_partial_shape().rank();
        if (rank.is_dynamic() || rank.get_length() != (input.get_any_name() == "inputs_embeds" ? 2 : 1)) {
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
    // [tokens, 1, vocab], the 1 dynamic when an input of the model has its dimensions all dynamic.
    return lshape.rank().is_static() && lshape.rank().get_length() == 3 && lshape[1].compatible(1) &&
           lshape[2].is_static();
}

// The block size of the PA device: dim 2 of a value cache, where neither the
// CPU nor a GPU puts quantization parameters. 0 when it is not static.
std::size_t pa_block_size(const ov::SoPtr<ov::ICompiledModel>& model) {
    for (const auto& input : model->inputs()) {
        if (ov::npuw::util::starts_with(input.get_any_name(), "value_cache.")) {
            const auto& shape = input.get_partial_shape();
            return shape.rank().is_static() && shape.size() == 4 && shape[2].is_static()
                       ? static_cast<std::size_t>(shape[2].get_length())
                       : 0u;
        }
    }
    return 0u;
}

// The Gather of the sampled rows before the LM head, the one reader of
// sampled_tokens_indices.
std::shared_ptr<ov::Node> sampled_rows_gather(const std::shared_ptr<ov::Model>& model) {
    const auto readers = model->input("sampled_tokens_indices").get_target_inputs();
    OPENVINO_ASSERT(readers.size() == 1 && ov::is_type<ov::op::v8::Gather>(readers.begin()->get_node()),
                    "PA: no Gather of the sampled rows before the LM head");
    return readers.begin()->get_node()->shared_from_this();
}

// A variant: the body with a token count.
std::shared_ptr<ov::Model> derive_pa_semi_static_model(const std::shared_ptr<ov::Model>& body, std::size_t chunk_size) {
    auto derived = body->clone();
    // The tokens are the second dimension of every input that carries them.
    std::map<std::string, ov::PartialShape> shapes;
    for (const char* name : kTokenInputs) {
        if (ov::npuw::util::has_input(derived, name)) {
            auto shape = derived->input(name).get_partial_shape();
            shape[1] = static_cast<int64_t>(chunk_size);
            shapes.emplace(name, shape);
        }
    }
    derived->reshape(shapes);
    // With a token count, only the PA ops and the caches they read stay dynamic.
    for (const auto& node : derived->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::Parameter>(node)) {
            continue;
        }
        if (ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            const auto& queries = node->get_input_partial_shape(0);
            OPENVINO_ASSERT(queries.is_static() && queries[0] == static_cast<int64_t>(chunk_size),
                            "PA: the layers do not keep the token count");
            continue;
        }
        for (const auto& output : node->outputs()) {
            OPENVINO_ASSERT(output.get_partial_shape().is_static(),
                            "PA: ",
                            node->get_friendly_name(),
                            " has a dynamic shape in the variant of ",
                            chunk_size,
                            " tokens");
        }
    }
    derived->set_friendly_name(body->get_friendly_name() + "_pa_token_" + std::to_string(chunk_size));
    return derived;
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
                                                 const ov::AnyMap& properties,
                                                 const ov::SoPtr<ov::ICompiledModel>& dynamic_model,
                                                 const std::string& pa_device) {
    ov::npuw::v1::subgraphs::PatternRegistry pa_blocks;
    ov::npuw::v1::subgraphs::ScopedPatternRegistration gpu_workaround;
    if (is_gpu(pa_device)) {
        gpu_workaround = pa_blocks.add(compile_pa_blocks_with_dynamic_tokens());
    }

    const auto parts =
        ov::npuw::PACompiledModel::split_lm_head(ov::npuw::PACompiledModel::prepare_variant_model(base_model));

    // One bank for all the variants, unless the caller names one.
    const auto bank_it = properties.find(std::string(::intel_npu::NPUW_WEIGHTS_BANK::key()));
    const auto caller_bank = bank_it == properties.end() ? std::string{} : bank_it->second.as<std::string>();
    const auto bank = caller_bank.empty() ? ov::npuw::util::generate_random_string() : caller_bank;
    auto config =
        ov::npuw::PACompiledModel::make_variant_config(properties,
                                                       pa_device,
                                                       bank,
                                                       ov::npuw::util::extract_npu_descriptor(plugin, properties));
    // NPUW builds the PA blocks of the variants as new models, without the
    // rt_info runtime options the CPU may take its cache settings from and
    // without the 4-bit weights the GPU picks a u4 cache for. Both read the
    // same cache pools, so the variants take the dynamic model's effective
    // settings.
    const auto cache_keys = is_gpu(pa_device) ? std::vector<std::string>{ov::hint::kv_cache_precision.name()}
                                              : std::vector<std::string>{ov::key_cache_precision.name(),
                                                                         ov::value_cache_precision.name(),
                                                                         ov::key_cache_group_size.name(),
                                                                         ov::value_cache_group_size.name()};
    for (const auto& key : cache_keys) {
        config[key] = dynamic_model->get_property(key);
    }
    // A folded PA block keeps a setting as a Constant only if it is tiny. The
    // larger ones, ALiBi slopes or sinks of many heads, would become inputs,
    // which no device takes, so such a model compiles every PA block as it is.
    const auto ops = parts.body->get_ordered_ops();
    if (std::any_of(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& node) {
            if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
                return false;
            }
            for (std::size_t i = ov::npuw::util::PAInput::Scale; i < node->get_input_size(); ++i) {
                const auto setting = ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(i));
                if (setting && !ov::npuw::partitioning::traits::is_tiny_shape(setting->get_shape())) {
                    return true;
                }
            }
            return false;
        })) {
        config[std::string(::intel_npu::NPUW_ONLINE_NO_FOLD::key())] = std::string("pa");
    }
    SemiStaticModels compiled;
    for (const auto chunk_size : kChunkSizes) {
        const auto variant = derive_pa_semi_static_model(parts.body, chunk_size);
        compiled.variants.emplace(chunk_size,
                                  std::make_shared<ov::npuw::CompiledModel>(variant, plugin, config, &pa_blocks));
        LOG_INFO("PA: compiled semi-static variant chunk_size=" << chunk_size << " through NPUW");
    }
    auto lm_head_config = config;
    lm_head_config.erase(std::string(::intel_npu::NPUW_FUNCALL_ASYNC::key()));
    lm_head_config[std::string(::intel_npu::NPUW_ONLINE_PIPELINE::key())] = std::string("NONE");
    compiled.lm_head = std::make_shared<ov::npuw::CompiledModel>(parts.lm_head, plugin, lm_head_config);
    LOG_INFO("PA: compiled the LM head through NPUW");
    return compiled;
}

}  // anonymous namespace

std::shared_ptr<ov::Model> ov::npuw::PACompiledModel::prepare_variant_model(
    const std::shared_ptr<ov::Model>& base_model) {
    auto model = base_model->clone();

    // The variants share one weights bank, which tells weights apart by the
    // memory of their Constants. Clones share that memory, but a Constant NPUW
    // makes anew in each variant does not: it is freed with its variant and
    // the next one puts another weight there. NPUW converts bf16 weights that
    // way, so they are converted here, once, as the NPUW LLM path does.
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16).run_on_model(model);

    // The devices take some PA settings only as Constants: a GPU its sliding
    // window, ALiBi slopes and sinks, the CPU its sinks. A model may compute
    // them from Constants, as Gemma-3 does for the window of its local layers.
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        for (std::size_t i = util::PAInput::Scale; i < node->get_input_size(); ++i) {
            if (ov::op::util::is_constant(node->get_input_node_ptr(i))) {
                continue;
            }
            if (const auto value = ov::util::get_constant_from_source(node->input_value(i))) {
                node->input(i).replace_source_output(value);
            }
        }
    }

    ov::npuw::PAVariantLayout().run_on_model(model);
    return model;
}

ov::npuw::PACompiledModel::Parts ov::npuw::PACompiledModel::split_lm_head(const std::shared_ptr<ov::Model>& model) {
    const auto gather = sampled_rows_gather(model);
    const auto sampled = model->input("sampled_tokens_indices").get_node_shared_ptr();
    const auto hidden = gather->input_value(0);

    // The LM head takes one sampled row where the Gather was.
    auto shape = gather->get_output_partial_shape(0);
    shape[0] = 1;
    auto row = std::make_shared<ov::op::v0::Parameter>(gather->get_output_element_type(0), shape);
    gather->output(0).replace(row->output(0));
    // With tied embeddings the LM head and the body read one table, through
    // the same nodes. The LM head, a few ops, is cloned so that it shares none:
    // NPUW partitions a model by what reads its nodes. Its Constants still
    // share their memory with the body's.
    Parts parts;
    parts.lm_head = std::make_shared<ov::Model>(model->get_results(),
                                                ov::ParameterVector{row},
                                                model->get_friendly_name() + "_lm_head")
                        ->clone();
    parts.lm_head->validate_nodes_and_infer_types();

    // The body returns what the Gather read, the hidden states of all the tokens.
    ov::ParameterVector parameters;
    for (const auto& parameter : model->get_parameters()) {
        if (parameter != sampled) {
            parameters.push_back(parameter);
        }
    }
    parts.body = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(hidden)},
                                             parameters,
                                             model->get_friendly_name());
    return parts;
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
    const auto compilation_mode_params = std::string(::intel_npu::COMPILATION_MODE_PARAMS::key());
    for (const auto& [key, value] : properties) {
        if (key == compilation_mode_params) {
            config[key] =
                ov::npuw::util::merge_compilation_mode_params(config[key].as<std::string>(), value.as<std::string>());
        } else {
            config[key] = value;
        }
    }

    // A device id names an NPU, and NPUW would hand it to the PA device as well.
    config.erase(ov::device::id.name());
    config[std::string(::intel_npu::NPUW_WEIGHTS_BANK::key())] = weights_bank;
    return config;
}

ov::npuw::PACompiledModel::PACompiledModel(const std::shared_ptr<ov::Model>& model,
                                           const std::shared_ptr<const ov::IPlugin>& plugin,
                                           const ov::AnyMap& properties)
    : ov::npuw::ICompiledModel(nullptr, plugin, pa_device_context(plugin)) {
    // The ports are the inner model's, see inputs().
    const auto device = pa_device();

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
    m_compiled_model = plugin->get_core()->compile_model(model, device, inner_config);
    OPENVINO_ASSERT(m_compiled_model != nullptr, "PACompiledModel requires a valid inner compiled model");
    m_block_size = pa_block_size(m_compiled_model);

    if (is_chunkable_pa_model(model)) {
        auto compiled = compile_pa_semi_static_variants(model, plugin, properties, m_compiled_model, device);
        m_semi_static_models = std::move(compiled.variants);
        m_lm_head = std::move(compiled.lm_head);
    } else {
        LOG_INFO("PA: model is outside the chunkable flat-token contract; every dispatch runs 1:1");
    }
    LOG_INFO("PA: " << m_semi_static_models.size() << " semi-static variant(s), PA ops on " << device);
}

const std::vector<ov::Output<const ov::Node>>& ov::npuw::PACompiledModel::inputs() const {
    return m_compiled_model->inputs();
}

const std::vector<ov::Output<const ov::Node>>& ov::npuw::PACompiledModel::outputs() const {
    return m_compiled_model->outputs();
}

void ov::npuw::PACompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW_NOT_IMPLEMENTED("PACompiledModel does not support export_model()");
}

std::shared_ptr<const ov::Model> ov::npuw::PACompiledModel::get_runtime_model() const {
    return m_compiled_model->get_runtime_model();
}

void ov::npuw::PACompiledModel::set_property(const ov::AnyMap& properties) {
    // A clear error instead of the executing device's "unsupported property".
    for (const auto& [key, value] : properties) {
        if (ov::npuw::util::starts_with(key, "NPU")) {
            OPENVINO_THROW("PACompiledModel: '", key, "' cannot be changed after the model is compiled");
        }
    }
    m_compiled_model->set_property(properties);
}

ov::Any ov::npuw::PACompiledModel::get_property(const std::string& name) const {
    // Everything but NPUW_PA is the executing device's, including
    // execution_devices, which the CB pipeline reads to pick its block size.
    if (name == std::string(::intel_npu::NPUW_PA::key())) {
        return true;
    }
    if (name == ov::supported_properties.name()) {
        auto props = m_compiled_model->get_property(name).as<std::vector<ov::PropertyName>>();
        props.emplace_back(std::string(::intel_npu::NPUW_PA::key()), ov::PropertyMutability::RO);
        return props;
    }
    return m_compiled_model->get_property(name);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::PACompiledModel::create_sync_infer_request() const {
    auto self = std::static_pointer_cast<const ov::ICompiledModel>(shared_from_this());
    auto inner_request = m_compiled_model->create_infer_request();
    OPENVINO_ASSERT(inner_request != nullptr, "PACompiledModel requires a valid inner infer request");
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
        return m_inner_request->get_tensor(it->second);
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
        return m_inner_request->get_tensor(m_inputs_by_name.at(name));
    };

    // The caller's tensors outlive this infer, so the chunk can view them.
    const auto slice = [&](const char* name, int64_t start, int64_t n) {
        return ov::npuw::util::view(inner(name), 0, static_cast<std::size_t>(start), static_cast<std::size_t>(n));
    };

    // A variant takes its tokens as [1, tokens, ...], the caller's rows as they are.
    for (const char* name : kTokenInputs) {
        const auto port = chunk.inputs.find(name);
        if (port == chunk.inputs.end()) {
            continue;
        }
        const auto rows = slice(name, global_start, n_chunk_tokens);
        NPUW_ASSERT(rows->is_continuous());
        set(name, ov::get_tensor_impl(ov::Tensor(rows->get_element_type(), port->second.get_shape(), rows->data())));
    }

    // The chunk is a dispatch of its own. Its tokens may be a part of one
    // subsequence (a prefill) or several whole ones (a decode batch): each
    // comes past its tokens before the chunk, with its block table.
    const auto& sub = d.subsequence_begins;
    const auto first = static_cast<int32_t>(global_start);
    const auto last = static_cast<int32_t>(global_start + n_chunk_tokens);
    const auto seq = std::upper_bound(sub.begin(), sub.end(), first) - sub.begin() - 1;
    std::vector<int32_t> past_lens;
    std::vector<int32_t> subsequence_begins = {0};
    std::vector<int32_t> block_indices;
    std::vector<int32_t> block_indices_begins = {0};
    auto seq_end = seq;
    for (; sub[seq_end] < last; ++seq_end) {
        past_lens.push_back(d.past_lens[seq_end] + std::max(first - sub[seq_end], 0));
        subsequence_begins.push_back(std::min(sub[seq_end + 1], last) - first);
        // The blocks of the subsequence up to the end of the chunk, not its whole
        // table: a GPU sizes the first call of a sequence by the table it gets,
        // and reads that many tokens.
        const auto table = d.block_indices.begin() + d.block_indices_begins[seq_end];
        auto blocks = d.block_indices_begins[seq_end + 1] - d.block_indices_begins[seq_end];
        if (m_block_size > 0u) {
            const auto block_size = static_cast<int32_t>(m_block_size);
            const auto context = past_lens.back() + subsequence_begins.back() - *(subsequence_begins.end() - 2);
            blocks = std::min(blocks, (context + block_size - 1) / block_size);
        }
        block_indices.insert(block_indices.end(), table, table + blocks);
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
            chunk.request->set_tensor(port, m_inner_request->get_tensor(m_inputs_by_name.at(name)));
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
    const auto shape_of = [&](const ov::Output<const ov::Node>& port) {
        const auto& shape = port.get_partial_shape();
        return ov::Shape{rows,
                         static_cast<std::size_t>(shape[1].get_length()),
                         static_cast<std::size_t>(shape[2].get_length())};
    };
    const auto& lm_head = m_lm_head_request->get_compiled_model();
    const auto& hidden = lm_head->inputs().front();
    const auto& logits = lm_head->outputs().front();
    m_sampled_hidden = ov::get_tensor_impl(ov::Tensor(hidden.get_element_type(), shape_of(hidden)));
    if (m_bound_logits) {
        m_bound_logits->set_shape(shape_of(logits));
        m_chunked_logits = m_bound_logits;
    } else {
        m_chunked_logits = ov::get_tensor_impl(ov::Tensor(logits.get_element_type(), shape_of(logits)));
    }

    const bool verbose = ov::npuw::get_log_level() >= ov::npuw::LogLevel::Verbose;
    std::ostringstream plan;

    // A subsequence goes through the largest variants that fit what is left of
    // it. A sequence that is generating is a subsequence of one token, however
    // many sequences generate. The one-token subsequences in a row are taken
    // together: four sequences generating are one run of the four-token
    // variant, not four runs of the one-token variant.
    const auto& sub = d.subsequence_begins;
    const auto has_one_token = [&](int64_t s) {
        return sub[s + 1] - sub[s] == 1;
    };
    for (int64_t s = 0, end = 0; s < d.sequences(); s = end) {
        end = s + 1;
        while (has_one_token(s) && end < d.sequences() && has_one_token(end)) {
            ++end;
        }
        for (int64_t first = sub[s]; first < sub[end];) {
            // Largest first, and the last variant takes one token.
            const auto chunk = std::find_if(m_chunk_requests.begin(), m_chunk_requests.end(), [&](const auto& c) {
                return static_cast<int64_t>(c.first) <= sub[end] - first;
            });
            const auto size = static_cast<int64_t>(chunk->first);
            if (verbose) {
                plan << " " << first << ":" << size;
            }
            run_chunk(chunk->second, d, first, size);
            first += size;
        }
    }
    if (verbose) {
        LOG_VERB("PA dispatch #" << m_dispatch_idx << ": chunked, first token:size" << plan.str());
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
        const auto tensor = outputs && m_serve_chunked_logits ? m_chunked_logits : m_inner_request->get_tensor(port);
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
    return m_inner_request->get_tensor(port);
}

void ov::npuw::PAInferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                                          const ov::SoPtr<ov::ITensor>& tensor) {
    if (m_logits_node != nullptr && port.get_node() == m_logits_node) {
        m_bound_logits = tensor;
    }
    m_inner_request->set_tensor(port, tensor);
}

void ov::npuw::PAInferRequest::check_tensors() const {
    // Tensors live in the inner request, which checks them itself.
}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::PAInferRequest::query_state() const {
    return m_inner_request->query_state();
}

std::vector<ov::ProfilingInfo> ov::npuw::PAInferRequest::get_profiling_info() const {
    return m_inner_request->get_profiling_info();
}

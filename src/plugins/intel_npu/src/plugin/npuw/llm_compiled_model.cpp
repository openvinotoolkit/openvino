// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "llm_compiled_model.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "embedding/embedding_infer_request.hpp"
#include "embedding/encoder_embedding_infer_request.hpp"
#include "embedding/prepare_embedding_model.hpp"
#include "embedding/redirect_new_kv_to_output.hpp"
#include "embedding/remove_empty_kv_inputs.hpp"
#include "infer_request_utils.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "llm_compiled_model_utils.hpp"
#include "llm_infer_request.hpp"
#include "logging.hpp"
#include "moe_transformations/llm_moe.hpp"
#include "npuw_transformations/add_position_ids_param.hpp"
#include "npuw_transformations/broadcast_u2_zero_point.hpp"
#include "npuw_transformations/convert_kvcache_to_precision.hpp"
#include "npuw_transformations/convert_sparse_attention_to_dense.hpp"
#include "npuw_transformations/cut_lm_head.hpp"
#include "npuw_transformations/detect_causal_mask.hpp"
#include "npuw_transformations/duplicate_shared_kv_concat.hpp"
#include "npuw_transformations/insert_vocab_sub128.hpp"
#include "npuw_transformations/lora_stateful_to_stateless.hpp"
#include "npuw_transformations/mask_linear_attention_padding.hpp"
#include "npuw_transformations/optimize_lincache_layout.hpp"
#include "npuw_transformations/optimize_value_tensors.hpp"
#include "npuw_transformations/patch_sliding_window_mask.hpp"
#include "npuw_transformations/propagate_slice.hpp"
#include "npuw_transformations/remove_token_type_ids.hpp"
#include "npuw_transformations/replace_deepstack_scatter_with_add.hpp"
#include "npuw_transformations/reshape_sliced_head_to_static.hpp"
#include "npuw_transformations/reshape_to_static.hpp"
#include "npuw_transformations/restore_u2_gather_dequant.hpp"
#include "npuw_transformations/rewrite_gqa_attention_mask.hpp"
#include "npuw_transformations/right_align_mask_slice_for_conv.hpp"
#include "npuw_transformations/shrink_sliding_window_kv_cache.hpp"
#include "npuw_transformations/slice_out_embeds.hpp"
#include "npuw_transformations/split_kvcache_into_blocks.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/util/node_util.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "partitioning/patterns/pre_compute.hpp"
#include "partitioning/patterns/sdpa.hpp"
#include "serialization.hpp"
#include "transformations/convert_precision.hpp"
#include "util.hpp"
#include "whisper/prepare_whisper_model.hpp"
#include "whisper/whisper_infer_request.hpp"

namespace {
template <typename T, typename = std::enable_if_t<std::is_integral<T>::value>>
T align_to(T value, T alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}
template <typename T, typename = std::enable_if_t<std::is_integral<T>::value>>
bool is_aligned_to(T value, T alignment) {
    return value % alignment == 0;
}

bool is_4d_float_attention_mask(const std::shared_ptr<const ov::Model>& model) {
    const auto attention_mask =
        ov::npuw::util::find_port_by_name(model->inputs(), ov::npuw::LLMInferRequest::layer_names::attention_mask);

    // Models without an attention_mask input (e.g. the Whisper decoder) keep the binary-mask flow.
    if (!attention_mask) {
        return false;
    }

    const auto elem_type = attention_mask->get_element_type();
    const auto pshape = attention_mask->get_partial_shape();
    const bool is_int_or_bool = elem_type == ov::element::i64 || elem_type == ov::element::i32 ||
                                elem_type == ov::element::u64 || elem_type == ov::element::u32 ||
                                elem_type == ov::element::boolean;
    const bool is_float = elem_type.is_real();

    if (!pshape.rank().is_static()) {
        OPENVINO_ASSERT(is_int_or_bool,
                        "NPUW LLM only supports dynamic-rank attention_mask for integer/bool masks. "
                        "Got floating attention_mask with dynamic rank.");
        return false;
    }

    const auto rank = pshape.rank().get_length();
    // A 2D mask keeps the binary-mask flow whatever its element type; the infer request validates the type.
    if (rank == 2) {
        return false;
    }
    if (rank == 4 && is_float) {
        return true;
    }

    OPENVINO_THROW("Unsupported attention_mask contract for NPUW LLM. Expected either 2D attention_mask "
                   "or 4D float attention_mask, but got rank=",
                   rank,
                   ", element type=",
                   elem_type,
                   ".");
}

std::shared_ptr<ov::Model> cut_lm_head(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::Model> lm_head_model = nullptr;
    ov::npuw::CutLMHead(lm_head_model).run_on_model(model);
    if (lm_head_model) {
        lm_head_model->set_friendly_name(model->get_friendly_name() + "_lm_head");
    }
    model->validate_nodes_and_infer_types();

    return lm_head_model;
}

bool is_cw_compressed(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::string> rt_info_path = {"nncf", "weight_compression", "group_size"};
    if (!model->has_rt_info(rt_info_path)) {
        // NB: Model isn't compressed by NNCF - skip
        return false;
    }
    auto group_size = model->get_rt_info<int>(rt_info_path);
    if (group_size == -1) {
        // NB: Enable DQ for CW quantized models
        return true;
    }
    return false;
}

bool is_int8_compressed(const std::shared_ptr<ov::Model>& model) {
    const std::vector<std::string> rt_info_path = {"nncf", "weight_compression", "mode"};
    if (!model->has_rt_info(rt_info_path)) {
        return false;
    }
    return model->get_rt_info<std::string>(rt_info_path).find("int8") != std::string::npos;
}

// Zero point decomposition for weights-as-inputs dequantization, where the zero point and the scale are
// also model inputs (DynamicDequantize becomes Dequantize). Supported starting from compiler 8.5
// (EISW-229457).
bool compiler_supports_dynamic_zp_decomposition(const int64_t compiler_ver) {
    return compiler_ver >= ONEAPI_MAKE_VERSION(8, 5);
}

// NPU37XX (Meteor Lake) compiles the weights-as-inputs LM head with an asymmetric vocabulary to SHAVE-only
// DynamicDequantize: its zero point decomposition does not handle the 3D MatMul the head becomes there, regardless
// of the compiler version (about 1300 ms instead of about 30 ms per token with the shared vocabulary).
bool platform_supports_shared_vocab(const std::string& arch) {
    const auto platform =
        arch != ov::intel_npu::Platform::AUTO_DETECT ? ov::intel_npu::Platform::standardize(arch) : arch;
    return platform != ov::intel_npu::Platform::NPU3720;
}

using ov::npuw::util::extract_npu_descriptor;
using ov::npuw::util::get_default_common_config;
using ov::npuw::util::NPUDesc;
using ov::npuw::util::query_compiler_version;

std::optional<ov::Any> pop_option(ov::AnyMap& config, const std::string& option_name) {
    if (auto it = config.find(option_name); it != config.end()) {
        std::optional<ov::Any> found = std::make_optional(it->second);
        config.erase(it);
        return found;
    }
    return std::nullopt;
}

std::pair<bool, std::string> apply_weights_bank_name_if_not_exist(ov::AnyMap& config, const std::string& bank_name) {
    auto it = config.find("NPUW_WEIGHTS_BANK");
    if (it != config.end()) {
        if (it->second.as<std::string>().empty()) {
            NPUW_ASSERT(false && "NPUW_WEIGHTS_BANK is empty in the provided config! Please use non-empty name to "
                                 "share the model weights.");
        }
        return {false, it->second.as<std::string>()};
    } else {
        config["NPUW_WEIGHTS_BANK"] = bank_name;
    }
    return {true, bank_name};
}

void assign_model_sharing_context_for_bank(
    ov::AnyMap& config,
    const std::string& bank_name,
    std::unordered_map<std::string, std::shared_ptr<ov::weight_sharing::Context>>& shared_ctxs) {
    if (shared_ctxs.count(bank_name) == 0) {
        shared_ctxs[bank_name] = std::make_shared<ov::weight_sharing::Context>();
        LOG_INFO("Created an OV Weight Sharing Context for weights bank: " << bank_name << ", total contexts count: "
                                                                           << shared_ctxs.size());
    }

    config[ov::internal::model_sharing_context.name()] = shared_ctxs[bank_name];
}

ov::AnyMap get_default_prefill_config(const std::shared_ptr<ov::Model>& model, const std::optional<NPUDesc>& npudesc) {
    auto config = get_default_common_config(npudesc);
    // Specify NPUW DQ if Compiler DQ is not enabled
    if (!npudesc.has_value() || !npudesc->compiler_dq) {
        if (is_cw_compressed(model)) {
            config.emplace("NPUW_DQ", "YES");
        } else {
            config.emplace("NPUW_PMM", "NO");
        }
    }
    return config;
}

ov::AnyMap get_default_generate_config(const std::optional<NPUDesc>& npudesc,
                                       const ::intel_npu::npuw::llm::GenerateHint hint) {
    auto config = get_default_common_config(npudesc);
    if (hint == ::intel_npu::npuw::llm::GenerateHint::BEST_PERF) {
        config.emplace("NPUW_ONLINE_PIPELINE", "NONE");
    }
    if (hint == ::intel_npu::npuw::llm::GenerateHint::FAST_COMPILE) {
        config.emplace("NPUW_UNFOLD_IREQS", "YES");
    }
    // Specify NPUW DQ if Compiler DQ is not enabled
    if (!npudesc.has_value() || !npudesc->compiler_dq) {
        config.emplace("NPUW_DQ", "YES");
    }
    // We don't need slice out for kv cache model, especially for speculative decoding which need
    // to generate more than 1 token for each inference
    config.erase("NPUW_SLICE_OUT");
    return config;
}

ov::AnyMap get_default_lm_head_config(const std::optional<NPUDesc>& npudesc) {
    auto config = get_default_common_config(npudesc);
    config.erase("NPUW_SLICE_OUT");
    config.erase("NPUW_FUNCALL_ASYNC");
    config.emplace("NPUW_ONLINE_PIPELINE", "NONE");
    return config;
}

void merge_config_with(ov::AnyMap& lhs, const ov::AnyMap& rhs) {
    for (const auto& [key, value] : rhs) {
        // NB: Overwrite the value if key already exists
        if (auto it = lhs.find(key); it != lhs.end()) {
            it->second = value;
        } else {
            lhs.emplace(key, value);
        }
    }
}

void convert_prefill_inputs_to_f16(std::shared_ptr<ov::Model>& model, const ov::AnyMap& config) {
    const auto f16ic = config.find("NPUW_F16IC");
    const bool use_f16ic = f16ic == config.end()
                               ? ::intel_npu::NPUW_F16IC::defaultValue()
                               : ::intel_npu::OptionParser<bool>::parse(f16ic->second.as<std::string>());
    const auto pipeline = config.find("NPUW_ONLINE_PIPELINE");
    if (!use_f16ic || (pipeline != config.end() && pipeline->second.as<std::string>() == "NONE")) {
        return;
    }

    bool changed = false;
    for (const auto* name : {ov::npuw::LLMInferRequest::layer_names::inputs_embeds,
                             ov::npuw::LLMInferRequest::layer_names::per_layer_inputs}) {
        const auto input = ov::npuw::util::find_port_by_name(std::as_const(*model).inputs(), name);
        if (!input || input->get_element_type() != ov::element::f32 || input->get_target_inputs().empty()) {
            continue;
        }
        const auto& shape = input->get_shape();
        if (std::find(shape.begin(), shape.end(), 0u) != shape.end()) {
            continue;
        }
        const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(model->input(name).get_node_shared_ptr());
        const auto targets = param->output(0).get_target_inputs();
        param->set_element_type(ov::element::f16);
        param->validate_and_infer_types();
        auto convert = std::make_shared<ov::op::v0::Convert>(param, ov::element::f32);
        convert->set_friendly_name(std::string(name) + "/f16_to_f32");
        for (auto target : targets) {
            target.replace_source_output(convert->output(0));
        }
        changed = true;
        LOG_INFO("Using f16 for prefill input " << name);
    }
    if (changed) {
        model->validate_nodes_and_infer_types();
    }
}

void split_llm_properties(const ov::AnyMap& properties, ov::AnyMap& llm_properties, ov::AnyMap& other_properties) {
    for (auto it = properties.begin(); it != properties.end(); ++it) {
        if (it->first.find("NPUW_LLM") != it->first.npos || it->first.find("NPUW_WHISPER") != it->first.npos) {
            llm_properties.insert(*it);
        } else {
            other_properties.insert(*it);
        }
    }
}

// Decide on using fused flash attention tile based on provided option and NPU capabilities.
// If hardware supports and attention hint is set to HFA, then we can use fused flash attention implementation
// automatically, unless user explicitly disables it via NPUW_ATTN_HFA_FUSED=NO option.
void resolve_hfa_fused_attention(::intel_npu::Config& cfg,
                                 ov::AnyMap& other_props,
                                 const std::optional<NPUDesc>& npudesc) {
    uint32_t max_prompt_len = align_to(cfg.get<::intel_npu::NPUW_LLM_MAX_PROMPT_LEN>(), 64u);
    const auto prefill_attn_hint_provided = cfg.has<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>();
    const auto hfa_fused_npu_supported = npudesc.has_value() && npudesc->support_flash_attention_tile;
    const auto prompt_length_supported =
        max_prompt_len >= 4096;  // HFA fused attention tile is optimal prompt length >= 4096

    // If NPUW_LLM_PREFILL_ATTENTION_HINT was not provided, set HFA automatically
    // when the hardware and prompt length favor the fused flash attention tile implementation
    if (!prefill_attn_hint_provided && hfa_fused_npu_supported && prompt_length_supported) {
        cfg.update({{"NPUW_LLM_PREFILL_ATTENTION_HINT", "HFA"}});
        LOG_INFO("Auto-selected NPUW_LLM_PREFILL_ATTENTION_HINT to HFA");
    }

    const auto is_hfa =
        cfg.get<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>() == ::intel_npu::npuw::llm::AttentionHint::HFA;
    if (other_props.count("NPUW_ATTN_HFA_FUSED") == 0 && is_hfa && hfa_fused_npu_supported) {
        other_props["NPUW_ATTN_HFA_FUSED"] = "YES";
        LOG_INFO("Set NPUW_ATTN_HFA_FUSED to YES");
    }
}

void refine_dynamic_props(ov::AnyMap& llm_properties, const std::optional<NPUDesc>& npudesc) {
    if (!npudesc) {
        // No NPU device detected - no idea about the actual capabilities.
        return;
    }

    if (llm_properties.count(ov::intel_npu::npuw::llm::prefill_chunk_size.name())) {
        // The chunk size value is enforced by the config, keep it
        return;
    }

    if (npudesc->compiler_ver < ONEAPI_MAKE_VERSION(7, 22)) {
        // Specify larger chunk size for older compiler versions
        LOG_VERB("Default the prefill chunk size to 1024");
        llm_properties["NPUW_LLM_PREFILL_CHUNK_SIZE"] = 1024;
    }
}

void update_config_for_whisper(ov::AnyMap& config) {
    config.erase("NPUW_SLICE_OUT");
}

void disable_ws_for_int8_whisper(ov::AnyMap& config) {
    config.erase("NPUW_FUNCALL_FOR_ALL");
    config.erase("NPUW_FOLD");
    config.erase("NPUW_FOLD_ONLY");
    config.erase("NPUW_CWAI");
}

void update_config_for_text_embed(ov::AnyMap& config) {
    config.erase("NPUW_SLICE_OUT");
}

std::map<std::string, std::string> any_copy(const ov::AnyMap& params) {
    std::map<std::string, std::string> result;
    for (auto&& value : params) {
        result.emplace(value.first, value.second.as<std::string>());
    }
    return result;
}

// Partitioning turns the Sub128 shifts of a shared vocabulary into one i8 closure only in function
// subgraphs that go through Partitioner::optimize(): NPUW_FOLD and NPUW_FUNCALL_FOR_ALL, with
// NPUW_HOST_GATHER on. NPUW_CWAI is not enough: it is used only without NPUW_FOLD, and its pipeline does not
// run optimize(), so the shifts would stay in the function body. Without a closure the shifts reach the
// compiler as they are: no memory is saved, and the LM head becomes several times slower.
// The options are read with the option set of the stage itself, to get the same defaults and values.
bool vocab_is_closure(const ov::AnyMap& stage_config) {
    ov::AnyMap selected;
    for (const auto key : {::intel_npu::NPUW_FOLD::key(),
                           ::intel_npu::NPUW_FUNCALL_FOR_ALL::key(),
                           ::intel_npu::NPUW_HOST_GATHER::key()}) {
        if (const auto it = stage_config.find(std::string(key)); it != stage_config.end()) {
            selected.insert(*it);
        }
    }
    auto options_desc = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*options_desc);
    ::intel_npu::Config stage_cfg(options_desc);
    stage_cfg.update(any_copy(selected));
    return stage_cfg.get<::intel_npu::NPUW_FOLD>() && stage_cfg.get<::intel_npu::NPUW_FUNCALL_FOR_ALL>() &&
           stage_cfg.get<::intel_npu::NPUW_HOST_GATHER>();
}

// Without an NPU descriptor, the default stays.
bool lm_head_supports_asym_wai(const std::shared_ptr<const ov::IPlugin>& plugin,
                               const std::optional<NPUDesc>& npudesc,
                               const ov::AnyMap& lm_head_config) {
    if (!npudesc.has_value()) {
        return true;
    }
    if (!platform_supports_shared_vocab(npudesc->arch)) {
        LOG_INFO("LM head weights-as-inputs is off: not supported on NPU37XX.");
        return false;
    }
    const auto compiler_ver = query_compiler_version(plugin, lm_head_config);
    if (!compiler_supports_dynamic_zp_decomposition(compiler_ver)) {
        LOG_INFO("LM head weights-as-inputs is off: it needs NPU compiler 8.5 or newer, the compiler is "
                 << ONEAPI_VERSION_MAJOR(compiler_ver) << "." << ONEAPI_VERSION_MINOR(compiler_ver) << ".");
        return false;
    }
    return true;
}

// The LM head reading its vocabulary as inputs computes the rows with an f16-subnormal scale as zero when the
// compiler dynamic quantization is off (e.g. Mistral-7B v0.2, gpt-oss-20b).
bool lm_head_has_f16_subnormal_scale(const std::shared_ptr<ov::Model>& lm_head_model) {
    for (const auto& node : lm_head_model->get_ordered_ops()) {
        if (ov::npuw::util::has_f16_subnormal(ov::as_type_ptr<ov::op::v0::Constant>(node))) {
            LOG_INFO("LM head weights-as-inputs is off: the LM head has f16-subnormal constants.");
            return true;
        }
    }
    return false;
}

// Detect Gemma-4 E2B/E4B by a consumed "per_layer_inputs" input with nonzero PLE dim.
// Gemma4 26B A4B (MoE) also has this input, but dangling (proj_dim==0, unconsumed).
bool has_per_layer_inputs(const std::shared_ptr<ov::Model>& model) {
    for (const auto& input : model->inputs()) {
        const auto& input_name = input.get_any_name();
        if (input_name.find("per_layer_inputs") == std::string::npos) {
            continue;
        }
        const auto& partial_shape = input.get_partial_shape();
        if (partial_shape.size() != 4u) {
            continue;
        }
        const auto& proj_dim = partial_shape[3];
        if (proj_dim.is_static() && proj_dim.get_length() == 0) {
            // Dangling PLE (e.g. Gemma4 26B A4B MoE) - not a real per-layer input.
            LOG_DEBUG("Found per_layer_inputs parameter with proj_dim==0 (dangling PLE, MoE model), skipping - "
                      << input_name);
            continue;
        }
        if (input.get_target_inputs().empty()) {
            // Not actually consumed anywhere in the graph.
            LOG_DEBUG("Found per_layer_inputs parameter with no consumers, skipping - " << input_name);
            continue;
        }
        LOG_INFO("Detected cross-group KV sharing model (Gemma-4 E2B/E4B): "
                 "found consumed per_layer_inputs parameter with nonzero PLE dim - "
                 << input_name);
        return true;
    }
    return false;
}

ov::element::Type choose_kv_cache_storage_type(const std::shared_ptr<ov::Model>& model,
                                               const ::intel_npu::Config& cfg,
                                               ov::AnyMap& other_props) {
    auto kv_kache_storage_type = ov::element::f16;

    // kv-cache-precision changes to fp8 does make sense unconditionally only if LPT passes succesfully applied
    if (cfg.get<::intel_npu::NPUW_LLM_OPTIMIZE_FP8>()) {
        kv_kache_storage_type = ov::npuw::optimize_kv_cache_storage(model);
    }

    auto kv_cache_precision_hint = pop_option(other_props, ov::hint::kv_cache_precision.name());
    // ov::kv_cache_precision hint can additionally change kv-cache precision, but it might lead to less accurate
    // results
    if (kv_cache_precision_hint.has_value()) {
        auto suggested_kv_cache_precision = kv_cache_precision_hint.value().as<ov::element::Type>();
        if (kv_kache_storage_type != suggested_kv_cache_precision) {
            LOG_WARN("KV-cache precision HINT: " << suggested_kv_cache_precision << " applied");
            kv_kache_storage_type = suggested_kv_cache_precision;
        }
    }

    return kv_kache_storage_type;
}

std::shared_ptr<ov::Model> check_and_cut_lm_head(const std::shared_ptr<ov::Model>& m, const ::intel_npu::Config& cfg) {
    bool shared_head_enabled = cfg.get<::intel_npu::NPUW_LLM_SHARED_HEAD>();
    std::shared_ptr<ov::Model> lm_head_model = nullptr;
    if (shared_head_enabled) {
        LOG_DEBUG("Trying to separate Vocabulary matrix multiplication op into additional model...");
        lm_head_model = cut_lm_head(m);
        if (lm_head_model) {
            LOG_INFO("Three-model pipeline will be created: LM head will be shared between prefill and generate.");
        } else {
            LOG_WARN("Three-model pipeline is requested, but LM head cutting is failed,"
                     " two-model pipeline will be created!");
        }
    } else {
        LOG_INFO("Two-model pipeline will be created.");
    }

    return lm_head_model;
}

std::map<std::string, std::vector<std::size_t>> find_other_dynamic_outputs(const std::shared_ptr<ov::Model>& model) {
    std::map<std::string, std::vector<std::size_t>> other_dynamic_outputs;
    for (const auto& output : model->outputs()) {
        // Filter logits, as we are collecting only "other" than logits outputs.
        if (output.get_names().count(ov::npuw::LLMCompiledModel::layer_names::logits)) {
            LOG_VERB("Skipping output port " << output.get_index() << " as it is identified as logits." << std::endl);
            continue;
        }

        const auto& shape = output.get_partial_shape();
        if (!shape.is_dynamic()) {
            continue;
        }

        std::vector<std::size_t> dynamic_dims_ids;
        for (auto dim_it = shape.begin(); dim_it != shape.end(); ++dim_it) {
            if (dim_it->is_dynamic()) {
                dynamic_dims_ids.push_back(std::distance(shape.begin(), dim_it));
            }
        }
        OPENVINO_ASSERT(!dynamic_dims_ids.empty() && "Dynamic output should have at least one dynamic dimension");
        const auto& output_name = output.get_any_name();
        other_dynamic_outputs[output_name] = dynamic_dims_ids;
        LOG_VERB("Find other dynamic output with name \"" << output_name << "\" at port: " << output << " with shape: "
                                                          << shape << " with dynamic dimension indices: ");
        if ((ov::npuw::get_log_level() >= ov::npuw::LogLevel::Verbose)) {
            for (const auto& dim_id : dynamic_dims_ids) {
                LOG_VERB("    - " << dim_id);
            }
        }
    }
    return other_dynamic_outputs;
}

std::map<ov::Output<const ov::Node>, std::size_t> find_other_outputs_with_seqdim(
    const std::shared_ptr<ov::npuw::ICompiledModel_v0>& compiled_model,
    const std::map<std::string, std::vector<std::size_t>>& other_dynamic_outputs,
    const std::size_t expected_seqdim_value) {
    std::map<ov::Output<const ov::Node>, std::size_t> other_outputs_with_seqdim;
    const auto& cm_outs = compiled_model->outputs();
    for (const auto& [name, dynamic_dims] : other_dynamic_outputs) {
        const auto& output_name = name;
        if (auto it = std::find_if(cm_outs.begin(),
                                   cm_outs.end(),
                                   [&output_name](const ov::Output<const ov::Node>& output) {
                                       return output.get_names().count(output_name) > 0;
                                   });
            it != cm_outs.end()) {
            const auto& port = *it;
            const auto& static_shape = port.get_partial_shape();
            OPENVINO_ASSERT(static_shape.is_static() && "Model should have static shape at this point");

            auto matched_dyn_dim = dynamic_dims.front();
            std::size_t match_count = 0;
            // NB: Only one previous dynamic dimension will be reshaped to the stated sequence length.
            //     Batch size has been also a dynamic dimension prevously, but it is expected to be
            //     reshaped to 1, so it won't be equal to the max sequence length in the prefill model.
            for (const auto& dim : dynamic_dims) {
                OPENVINO_ASSERT(dim < static_shape.size(),
                                "Dimension index " + std::to_string(dim) +
                                    " is out of range for the static shape of output port: " + port.get_any_name());
                if (static_shape[dim] == expected_seqdim_value) {
                    matched_dyn_dim = dim;
                    ++match_count;
                }
            }

            if (match_count == 0) {
                // NB: such an output is not accumulated across chunks, so in chunked prefill
                //     it will only hold the value computed from the last processed chunk.
                LOG_WARN("No dynamic dimension matched the max sequence length for output port: "
                         << port.get_any_name()
                         << ", assuming that given output doesn't need accumulation. "
                            "Its value will reflect only the last processed prefill chunk.");
                continue;
            }

            // Assert that only one match is found:
            OPENVINO_ASSERT(match_count == 1,
                            "Only one dynamic dimension is expected to be reshaped to the max sequence length, but "
                            "found " +
                                std::to_string(match_count) + " matches for output port: " + port.get_any_name());
            other_outputs_with_seqdim.emplace(port, matched_dyn_dim);
        } else {
            LOG_WARN("Output port with name: " << name
                                               << " was marked as dynamic additional output to the \"logits\","
                                                  "but it wasn't found in outputs of prefill model!");
        }
    }
    return other_outputs_with_seqdim;
}

}  // namespace

std::vector<std::shared_ptr<ov::Model>> ov::npuw::LLMCompiledModel::create_generate_model_variants(
    const std::shared_ptr<ov::Model>& generate_model,
    const KVAxesPosition& axes,
    const uint32_t whisper_lhs_seq_size) {
    const uint32_t total_kv_size = m_kvcache_desc.total_size;
    OPENVINO_ASSERT(total_kv_size >= m_kvcache_desc.max_prompt_size,
                    "KV cache total size ",
                    total_kv_size,
                    " is smaller than max_prompt_size ",
                    m_kvcache_desc.max_prompt_size,
                    ".");
    const uint32_t min_response_len = total_kv_size - m_kvcache_desc.max_prompt_size;
    const uint32_t max_generation_token_len = m_kvcache_desc.max_generation_token_len;
    const bool enable_generate_pyramid = m_cfg.get<::intel_npu::NPUW_LLM_GENERATE_PYRAMID>();

    // Check if generate pyramid feature is enabled
    if (enable_generate_pyramid) {
        LOG_INFO("Generate pyramid feature is ENABLED");
        LOG_INFO(
            "Creating multiple generate model variants with stepping: 1K+min_response_len, 2K+min_response_len, etc.");

        // Determine KV cache size steps: (1K + min_response_len), (2K + min_response_len), (4K + min_response_len), (8K
        // + min_response_len), etc.
        std::vector<uint32_t> kv_size_steps;
        for (uint32_t base_size = 1024; base_size + min_response_len <= total_kv_size; base_size *= 2) {
            kv_size_steps.push_back(base_size + min_response_len);
        }
        // Always include the total size if it's not already in the list
        if (kv_size_steps.empty() || kv_size_steps.back() < total_kv_size) {
            kv_size_steps.push_back(total_kv_size);
        }

        LOG_DEBUG("KV cache size variants: ");
        for (const auto& size : kv_size_steps) {
            LOG_DEBUG("  - " << size);
        }

        // Store the sizes for runtime selection
        m_kvcache_sizes = std::move(kv_size_steps);
    } else {
        LOG_INFO("KV cache variants feature is DISABLED - using single model");
        // Use only the total size (traditional single-model approach)
        m_kvcache_sizes = {total_kv_size};
    }

    // Create generate model variants
    LOG_INFO("Creating " << m_kvcache_sizes.size() << " generate model variants...");
    std::vector<std::shared_ptr<ov::Model>> generate_model_variants;
    generate_model_variants.reserve(m_kvcache_sizes.size());

    for (size_t i = 0; i < m_kvcache_sizes.size(); ++i) {
        const uint32_t kv_size = m_kvcache_sizes[i];

        auto generate_variant = (kv_size == total_kv_size) ? generate_model : generate_model->clone();
        LOG_DEBUG("Variant " << (i + 1) << "/" << m_kvcache_sizes.size() << " (size=" << kv_size
                             << "): reshaping to static");

        // Reshape to target size
        ov::npuw::ReshapeToStatic(max_generation_token_len, kv_size, axes, m_max_lora_rank, whisper_lhs_seq_size)
            .run_on_model(generate_variant);

        // The pass treats attention_mask as a 2D 0/1 mask, which an additive 4D float mask is not.
        if (!m_attention_mask_is_4d_float) {
            ov::npuw::RewriteGQAAttentionMask().run_on_model(generate_variant);
        }

        if (m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK>()) {
            // Must run after ReshapeToStatic, before OptimizeValueTensors (V-tensor optimization).
            // No-op (returns false) for models without sliding-window attention layers.
            ov::npuw::ShrinkSlidingWindowKVCache swa_pass(kv_size, max_generation_token_len, axes);
            if (swa_pass.run_on_model(generate_variant)) {
                // m_swa_window_size was already set from the prefill model earlier in the
                // constructor; here we only verify every generate variant agrees with it.
                OPENVINO_ASSERT(m_swa_window_size == swa_pass.window_size(),
                                "SWA window size mismatch: ",
                                m_swa_window_size,
                                " vs ",
                                swa_pass.window_size());
                LOG_INFO("ShrinkSlidingWindowKVCache applied to generate variant (kv_size="
                         << kv_size << ", max_generation_token_len=" << max_generation_token_len
                         << ", window_size=" << m_swa_window_size << ")");
            }
        }

        // Set unique name for this variant
        generate_variant->set_friendly_name(generate_model->get_friendly_name() + "_kv" + std::to_string(kv_size));
        generate_model_variants.push_back(generate_variant);
    }
    LOG_INFO("Created all generate model variants");

    return generate_model_variants;
}

std::shared_ptr<ov::npuw::ICompiledModel_v0> ov::npuw::LLMCompiledModel::make_compiled_model(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    return std::dynamic_pointer_cast<ov::npuw::ICompiledModel_v0>(
        ov::npuw::ICompiledModel::create(model, plugin, properties));
}

void ov::npuw::LLMCompiledModel::compile_generate_model_variants(
    const std::vector<std::shared_ptr<ov::Model>>& generate_model_variants,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& generate_config) {
    // Compile multiple generate model variants with different sizes
    LOG_INFO("Compiling " << m_kvcache_sizes.size() << " generate model variants...");
    m_generate_compiled_variants.reserve(m_kvcache_sizes.size());

    for (size_t i = 0; i < m_kvcache_sizes.size(); ++i) {
        const uint32_t kv_size = m_kvcache_sizes[i];
        LOG_DEBUG("Compiling generate variant " << (i + 1) << "/" << m_kvcache_sizes.size()
                                                << " with size: " << kv_size);

        // Use the already prepared variant model
        auto& generate_variant = generate_model_variants[i];

        // Compile the variant
        auto compiled_variant = m_compiled_model_factory(generate_variant, plugin, generate_config);
        NPUW_ASSERT(compiled_variant && "Can't create ov::npuw::CompiledModel for generate variant!");

        m_generate_compiled_variants.push_back(compiled_variant);
        LOG_DEBUG("Successfully compiled generate variant with size: " << kv_size);
    }

    // Keep the original compiled model for backward compatibility (using the largest size).
    // Encoder embedding models have no generate variants (prefill-only); leave it null.
    if (!m_generate_compiled_variants.empty()) {
        m_kvcache_compiled = m_generate_compiled_variants.back();
    }
}

ov::npuw::LLMCompiledModel::LLMCompiledModel(const std::shared_ptr<ov::Model>& model,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             const ov::AnyMap& properties,
                                             CompiledModelFactory factory)
    : ov::npuw::ICompiledModel(model, plugin),
      m_name(model->get_friendly_name()),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc),
      m_compiled_model_factory(std::move(factory)) {
    LOG_DEBUG("Creating LLMCompiledModel");
    LOG_BLOCK();
    ::intel_npu::registerNPUWLLMOptions(*m_options_desc);

    ov::AnyMap npuw_llm_props;
    ov::AnyMap other_props;
    split_llm_properties(properties, npuw_llm_props, other_props);
    const auto npudesc = extract_npu_descriptor(plugin, other_props);
    auto use_eagle_key = pop_option(other_props, std::string("NPUW_EAGLE"));

    // Remove map-valued section configs before m_cfg.update(any_copy(...)), since Config expects string options.
    auto prefill_config_opt = pop_option(npuw_llm_props, std::string("NPUW_LLM_PREFILL_CONFIG"));
    auto generate_config_opt = pop_option(npuw_llm_props, std::string("NPUW_LLM_GENERATE_CONFIG"));
    auto prefill_config_addition = pop_option(npuw_llm_props, std::string("++NPUW_LLM_PREFILL_CONFIG"));
    auto generate_config_addition = pop_option(npuw_llm_props, std::string("++NPUW_LLM_GENERATE_CONFIG"));
    // Also make these maps for third: lm head model, in case it will be created:
    auto lm_head_config_opt = pop_option(npuw_llm_props, std::string("NPUW_LLM_SHARED_HEAD_CONFIG"));
    auto lm_head_config_addition = pop_option(npuw_llm_props, std::string("++NPUW_LLM_SHARED_HEAD_CONFIG"));

    m_cfg.update(any_copy(npuw_llm_props));

    // m_cfg should be updated before checking for optimize_fp8, because affect the decision on kv-cache storage type
    auto kv_kache_storage_type = choose_kv_cache_storage_type(model, m_cfg, other_props);

    // Solely used for serialization at the moment
    m_non_llm_props = other_props;

    refine_dynamic_props(npuw_llm_props, npudesc);
    m_cfg.update(any_copy(npuw_llm_props));

    resolve_hfa_fused_attention(m_cfg, other_props, npudesc);

    m_is_whisper = m_cfg.get<::intel_npu::NPUW_WHISPER>();
    if (m_is_whisper) {
        m_cfg.update({{"NPUW_LLM_SHARED_HEAD", "NO"}});
        m_cfg.update({{"NPUW_LLM_PREFILL_CHUNK_SIZE", "0"}});
        m_cfg.update({{"NPUW_LLM_CACHE_ROPE", "NO"}});

        m_eos_token_id = m_cfg.get<::intel_npu::NPUW_WHISPER_EOS_TOKEN>();
    }

    m_is_eagle = use_eagle_key.value_or(false).as<bool>() == true;
    if (m_is_eagle) {
        LOG_INFO("Eagle3 speculative decoding mode enabled");
    }

    // NB: PREFILL_HINT is now compatible with the PREFILL_CONFIG section, unlike for
    // the generate model they're not mutually exclusive
    const ::intel_npu::npuw::llm::PrefillHint prefill_hint = m_cfg.get<::intel_npu::NPUW_LLM_PREFILL_HINT>();
    m_prefill_chunk_size = m_cfg.get<::intel_npu::NPUW_LLM_PREFILL_CHUNK_SIZE>();
    m_use_chunk_prefill = (prefill_hint == ::intel_npu::npuw::llm::PrefillHint::DYNAMIC && m_prefill_chunk_size > 0);

    uint32_t max_prompt_len = align_to(m_cfg.get<::intel_npu::NPUW_LLM_MAX_PROMPT_LEN>(), 64u);
    const uint32_t min_response_len = align_to(m_cfg.get<::intel_npu::NPUW_LLM_MIN_RESPONSE_LEN>(), 64u);
    uint32_t max_generation_token_len = m_cfg.get<::intel_npu::NPUW_LLM_MAX_GENERATION_TOKEN_LEN>();
    if (max_generation_token_len != 1) {
        max_generation_token_len = align_to(max_generation_token_len, 8u);
    }

    // If chunk size covers the entire prompt, just follow the static behavior.
    // Otherwise, use chunking and align the prompt size to the chunk size.
    if (m_use_chunk_prefill) {
        if (m_prefill_chunk_size >= max_prompt_len) {
            m_use_chunk_prefill = false;
        } else {
            const auto is_power_of_two = [](uint64_t n) {
                return n > 0 && (n & (n - 1)) == 0;
            };
            if (!is_power_of_two(m_prefill_chunk_size)) {
                OPENVINO_THROW("Configuration Error: chunk size (",
                               m_prefill_chunk_size,
                               ") is not power of 2. Please adjust NPUW_LLM_PREFILL_CHUNK_SIZE.");
            }
            max_prompt_len = align_to(max_prompt_len, static_cast<uint32_t>(m_prefill_chunk_size));
        }

        m_enable_prefix_caching = m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_PREFIX_CACHING>();
        if (m_enable_prefix_caching) {
            LOG_INFO("Prefix caching is enabled");
            m_prefix_caching_block_size = m_cfg.get<::intel_npu::NPUW_LLM_PREFIX_CACHING_BLOCK_SIZE>();
            if (!is_aligned_to(static_cast<uint32_t>(m_prefill_chunk_size),
                               static_cast<uint32_t>(m_prefix_caching_block_size))) {
                LOG_INFO("Prefix caching block size is adjusted to " << m_prefill_chunk_size);
                m_prefix_caching_block_size = m_prefill_chunk_size;
            }
            m_prefix_caching_max_num_blocks = m_cfg.get<::intel_npu::NPUW_LLM_PREFIX_CACHING_MAX_NUM_BLOCKS>();
            LOG_INFO("Prefix caching block size: " << m_prefix_caching_block_size);
            LOG_INFO("Prefix caching maximum number of blocks: " << m_prefix_caching_max_num_blocks);
        }
    }

    const uint32_t batch_dim = m_cfg.get<::intel_npu::NPUW_LLM_BATCH_DIM>();
    const uint32_t seq_len_dim = m_cfg.get<::intel_npu::NPUW_LLM_SEQ_LEN_DIM>();
    KVAxesPosition axes{batch_dim, seq_len_dim};

    m_attention_mask_is_4d_float = is_4d_float_attention_mask(model);
    if (m_attention_mask_is_4d_float) {
        LOG_INFO("Detected 4D float attention_mask contract [B, 1, Q, K] for NPUW LLM path.");
        if (m_use_chunk_prefill) {
            OPENVINO_THROW_NOT_IMPLEMENTED("4D float attention_mask mode does not support chunked prefill yet. "
                                           "Please disable chunked prefill by setting NPUW_LLM_PREFILL_CHUNK_SIZE >= "
                                           "NPUW_LLM_MAX_PROMPT_LEN or by using NPUW_LLM_PREFILL_HINT=STATIC.");
        }
        if (m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_PREFIX_CACHING>()) {
            OPENVINO_THROW_NOT_IMPLEMENTED(
                "4D float attention_mask mode does not support NPUW_LLM_ENABLE_PREFIX_CACHING yet.");
        }
        if (m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK>()) {
            OPENVINO_THROW_NOT_IMPLEMENTED(
                "4D float attention_mask mode does not support NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK yet.");
        }
    }

    std::map<std::string, std::vector<std::size_t>> other_dynamic_outputs;
    if (m_use_chunk_prefill) {
        LOG_VERB("Find all models outputs besides logits that also have dynamic shapes to handle in chunked prefill.");
        other_dynamic_outputs = find_other_dynamic_outputs(model);
        // Chunk size 1 makes the batch and sequence axes indistinguishable (both are 1),
        // which breaks sequence-axis detection for non-logits outputs below.
        OPENVINO_ASSERT(m_prefill_chunk_size != 1 || other_dynamic_outputs.empty(),
                        "NPUW_LLM_PREFILL_CHUNK_SIZE=1 is not supported together with non-logits outputs. "
                        "Please use a larger chunk size.");
        if (m_enable_prefix_caching && !other_dynamic_outputs.empty()) {
            // A restored prefix is not recomputed, so its rows of these outputs would be stale.
            LOG_WARN("NPUW_LLM_ENABLE_PREFIX_CACHING is ignored: the model has per-token outputs besides logits, "
                     "which cannot be restored from the cache.");
            m_enable_prefix_caching = false;
        }
    }

    LOG_DEBUG("Creating kvcache model as clone of passed one.");
    auto kvcache_model = model->clone();

    // Sharing is detected on the whole model, before the LM head is cut off. The Sub128 shifts are
    // inserted later, when the stage configs are known.
    bool embedding_shares_lm_head_vocab = false;
    if (m_cfg.get<::intel_npu::NPUW_LLM_VOCAB_ASYM_SHARED>()) {
        ov::npuw::DetectVocabSharing(embedding_shares_lm_head_vocab).run_on_model(kvcache_model);
    }

    auto use_text_embed_key = pop_option(other_props, std::string("NPUW_TEXT_EMBED"));
    m_is_embedding = use_text_embed_key.value_or(false).as<bool>() == true;

    // The rerank tag only gates the batched wrapper at the entry point. Pop it here
    // so it stays out of the submodel configs, like the embed tag above.
    pop_option(other_props, std::string("NPUW_TEXT_RERANK"));

    if (m_is_embedding) {
        if (m_attention_mask_is_4d_float) {
            OPENVINO_THROW_NOT_IMPLEMENTED("4D float attention_mask mode does not support text-embedding models yet.");
        }
        // Both embedding flavours only ever prefill; what differs is how they attend. An
        // autoregressive embedder (Qwen3-Embedding-style) has a causal mask and a KV cache to
        // reconstruct, which is what lets it prefill in chunks. A bidirectional encoder (BERT:
        // xiaobu, bge, Conan) attends over the whole sequence at once and has no KV cache to
        // rebuild, so it runs as a single static forward instead. The check keys on the KV-cache
        // concat on the SDPA key input; log the verdict at INFO so a model that lands on the wrong
        // side of it (an unusual decoder topology, say) is diagnosable from the logs.
        m_is_encoder_embedding = ov::npuw::util::is_encoder_embedding_model(kvcache_model);
        LOG_INFO("Text-embedding model classified as "
                 << (m_is_encoder_embedding ? "bidirectional encoder: whole-sequence forward, no KV cache"
                                            : "autoregressive decoder: causal mask and reconstructed KV cache"));
        if (m_is_encoder_embedding) {
            LOG_DEBUG("Encoder (bidirectional) text-embedding model: no graph rebuild needed");
            // A bidirectional encoder attends over the whole sequence at once; chunked prefill is
            // semantically invalid for it. Force a single whole-sequence forward.
            m_use_chunk_prefill = false;
            // The encoder uses a learned absolute position table of size max_position_embeddings.
            // The static sequence length must not exceed it, otherwise the position embedding
            // (clamped to the table) won't broadcast against the token embedding and compilation
            // fails. Clamp here so the default NPUW_LLM_MAX_PROMPT_LEN (which is sized for LLMs and
            // is typically larger, e.g. 1024) does not break a 512-position BERT out of the box.
            if (auto max_pos = ov::npuw::util::get_max_position_embeddings(kvcache_model)) {
                if (max_prompt_len > *max_pos) {
                    LOG_WARN("NPUW_LLM_MAX_PROMPT_LEN ("
                             << max_prompt_len << ") exceeds the model's max_position_embeddings (" << *max_pos
                             << "); clamping the static sequence length to " << *max_pos << ".");
                    max_prompt_len = *max_pos;
                    // Write the clamp back so the reported property matches what actually got
                    // compiled. GenAI reads NPUW_LLM_MAX_PROMPT_LEN off the compiled model to
                    // decide how long a prompt it may submit, and a stale larger value would let
                    // it send one this model cannot take, failing at infer time instead of here.
                    m_cfg.update({{"NPUW_LLM_MAX_PROMPT_LEN", std::to_string(max_prompt_len)}});
                }
            }
            ov::npuw::util::validate_encoder_embedding_model(kvcache_model);
        } else {
            LOG_DEBUG("Text-embedding model rebuild");
            ov::npuw::util::PrepareTextEmbeddingModel(seq_len_dim).run_on_model(kvcache_model);
        }
    } else {
        LOG_DEBUG("Adding position_ids input in case it doesn't exist in model: LFM-2 case.");
        ov::npuw::AddPositionIdsParam().run_on_model(kvcache_model);
        if (!m_attention_mask_is_4d_float) {
            LOG_DEBUG("Right-align attention_mask slice for Conv operations: LFM-2 case.");
            ov::npuw::RightAlignMaskSliceForConv().run_on_model(kvcache_model);
        } else {
            LOG_DEBUG("Skipping RightAlignMaskSliceForConv for 4D float attention_mask mode.");
        }
        LOG_DEBUG("Transform kvcache model from stateful to stateless.");
        ov::pass::StatefulToStateless().run_on_model(kvcache_model);
    }

    // Reported after the embedding branch, since an encoder embedding model turns chunking off and
    // may clamp the prompt length. Logging earlier would print values that never took effect.
    LOG_VERB("Enabled prefill chunking: " << m_use_chunk_prefill);
    LOG_VERB("Prefill chunk size: " << m_prefill_chunk_size);
    LOG_VERB("Maximum prompt length: " << max_prompt_len);

    ov::npuw::LoraStatefulToStatelessPass().run_on_model(kvcache_model);

    // The DYNAMIC attention hint cannot run the boolean mask of the dense SDPA, so the SDPA is not isolated for it.
    // The pass runs once, before the prefill and generate models are cloned: a DYNAMIC hint of either stage turns the
    // isolation off for both.
    const bool dyn_attn =
        m_cfg.get<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>() == ::intel_npu::npuw::llm::AttentionHint::DYNAMIC ||
        m_cfg.get<::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT>() == ::intel_npu::npuw::llm::AttentionHint::DYNAMIC;

    // QSA layers reuse the lincache path; however, the prefix cache only stores and restores
    // per-token KV blocks and never restores lincache states, so a prefix hit would leave the
    // QSA states out of sync with the restored KV. Hence QSA models are rejected with prefix caching.
    const bool converted_qsa = ov::npuw::ConvertSparseAttentionToDense(max_prompt_len + min_response_len, !dyn_attn)
                                   .run_on_model(kvcache_model);
    if (converted_qsa && m_enable_prefix_caching) {
        OPENVINO_THROW_NOT_IMPLEMENTED("QSA models do not support NPUW_LLM_ENABLE_PREFIX_CACHING yet.");
    }
    if (converted_qsa && dyn_attn) {
        const auto prefill_hint = m_cfg.get<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>();
        if (prefill_hint == ::intel_npu::npuw::llm::AttentionHint::HFA ||
            prefill_hint == ::intel_npu::npuw::llm::AttentionHint::PYRAMID) {
            LOG_WARN("A DYNAMIC attention hint of one stage keeps the dense QSA SDPA of the prefill model "
                     "non-isolated, so its HFA/PYRAMID attention may not match it.");
        }
    }

    // Whole prefill never restores a prefix, so only chunked prefill can hit the stale state.
    if (m_enable_prefix_caching && m_use_chunk_prefill) {
        for (const auto& input : kvcache_model->inputs()) {
            for (const auto& name : input.get_names()) {
                if (ov::npuw::util::starts_with_past_lincache(name)) {
                    OPENVINO_THROW_NOT_IMPLEMENTED(
                        "NPUW_LLM_ENABLE_PREFIX_CACHING does not support models with recurrent (conv/ssm) state "
                        "yet: a restored prefix would leave that state zeroed.");
                }
            }
        }
    }

    LOG_DEBUG("   ...also convert BF16 to FP16");
    // Note: we need to identify original bf16 constants for potential weightless deserialization later
    // And only then do bf16 to f16 transformation
    m_bf16_consts = ov::npuw::s11n::get_bf16_consts(model);
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16).run_on_model(kvcache_model);

    ov::npuw::ReplaceDeepstackScatterWithAdd().run_on_model(kvcache_model);

    auto lm_head_model = check_and_cut_lm_head(kvcache_model, m_cfg);

    // Detect attention mask kind before the SDPA subgraph is isolated by partitioning,
    // annotating each SDPA node's rt_info. HostFlashAttention reads this per-node to
    // decide whether the regular-tile mask-skipping optimization is safe for that layer.
    ov::npuw::DetectAttentionMask().run_on_model(kvcache_model);
    ov::npuw::log_detected_masks(kvcache_model);

    const bool is_per_layer_inputs_model = has_per_layer_inputs(kvcache_model);
    // Gemma-4 E2B/E4B cross-group KV sharing models benefit the most from shrinking the SWA KV
    // cache and from hoisting the LM-head output slice through the SWA/Global boundary, so
    // auto-enable both options for them unless the user explicitly configured it.
    bool propagate_slice_up = m_cfg.get<::intel_npu::NPUW_LLM_PROPAGATE_SLICE_UP>();
    if (is_per_layer_inputs_model) {
        // SWA shrink is incompatible with prefix caching and multi-token generation (e.g.
        // speculative decoding) and with the 4D float attention_mask. When it applies, continuous
        // prefill is resolved off.
        const bool swa_shrink_compatible =
            !m_enable_prefix_caching && max_generation_token_len == 1 && !m_attention_mask_is_4d_float;
        if (swa_shrink_compatible && !m_cfg.has<::intel_npu::NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK>()) {
            m_cfg.update({{"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK", "YES"}});
            LOG_INFO("Gemma-4 cross-group KV model: auto-enabling NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK");
        }
        if (!m_cfg.has<::intel_npu::NPUW_LLM_PROPAGATE_SLICE_UP>()) {
            m_cfg.update({{"NPUW_LLM_PROPAGATE_SLICE_UP", "YES"}});
            propagate_slice_up = true;
            LOG_INFO("Gemma-4 cross-group KV model: auto-enabling NPUW_LLM_PROPAGATE_SLICE_UP");
        }
    }

    // Two mutually-exclusive ways to handle sliding-window attention (SWA) layers:
    //  - PatchSlidingWindowMask (default): only fixes up the attention mask for correctness;
    //    the KV cache still keeps the full context (no memory/perf savings).
    //  - ShrinkSlidingWindowKVCache: shrinks the KV cache to the window size and
    //    manages it as a sliding buffer at runtime for better memory/perf.
    if (!m_is_whisper && !m_attention_mask_is_4d_float &&
        !m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK>()) {
        LOG_DEBUG("Try patch sliding window attention mask (Phi-3, Gemma-2, Gemma-3, Gemma-4), if it exists.");
        ov::npuw::PatchSlidingWindowMask().run_on_model(kvcache_model);
    } else if (m_attention_mask_is_4d_float) {
        LOG_DEBUG("Skipping PatchSlidingWindowMask for 4D float attention_mask mode.");
    }

    if (m_cfg.get<::intel_npu::NPUW_LLM_OPTIMIZE_LINCACHE_LAYOUT>()) {
        // Applied once before the prefill model and the generate variants are cloned, so all of
        // them share the conv state layout that the byte-wise present -> past copy relies on.
        if (ov::npuw::util::OptimizeLinCacheLayout().run_on_model(kvcache_model)) {
            LOG_DEBUG("Conv state tensors re-laid out as [batch, kernel, channels]");
        }
    }

    // The restored vocab is moved to the host by NPUW_HOST_GATHER; otherwise the device would get the whole
    // dequantized table instead of the row Gather of the packed codes.
    const auto host_gather = other_props.find(std::string(::intel_npu::NPUW_HOST_GATHER::key()));
    if (host_gather == other_props.end() ? ::intel_npu::NPUW_HOST_GATHER::defaultValue()
                                         : host_gather->second.as<bool>()) {
        ov::npuw::RestoreU2GatherDequant().run_on_model(kvcache_model);
    }
    ov::npuw::BroadcastU2ZeroPoint().run_on_model(kvcache_model);
    if (lm_head_model) {
        ov::npuw::BroadcastU2ZeroPoint().run_on_model(lm_head_model);
    }

    LOG_DEBUG("Creating prefill model as clone of transformed kvcache one.");
    auto prefill_model = kvcache_model->clone();
    prefill_model->set_friendly_name(kvcache_model->get_friendly_name() + "_prefill");

    // Must run on the still-dynamic models, before ReshapeToStatic below: the GatherMatmul-based
    // fusion pattern relies on dynamic per-token routing shapes and leaves stale shape-compute
    // chains if applied after the model is forced static.
    const bool is_moe = ov::npuw::moe::is_moe_model(model, m_cfg);
    if (is_moe) {
        ov::npuw::moe::fuse_requested_stages(m_cfg, prefill_model, kvcache_model);
    }

    m_kvcache_desc =
        KVCacheDesc{max_prompt_len, max_prompt_len + min_response_len, 0u, seq_len_dim, max_generation_token_len};

    uint32_t whisper_lhs_seq_size = 0;  // Not applicable for LLMs/VLMs
    if (m_is_whisper) {
        axes = KVAxesPosition{whisper_batch_dim, whisper_seq_len_dim};
        m_kvcache_desc = KVCacheDesc{whisper_max_prompt_size, whisper_kvcache_size, 0u, whisper_seq_len_dim, 1u};
        whisper_lhs_seq_size =
            static_cast<uint32_t>(prefill_model->input("encoder_hidden_states").get_partial_shape()[1].get_length());
        auto whisper_decompose_sdpa = m_cfg.get<::intel_npu::NPUW_WHISPER_DECOMPOSE_SDPA>();

        // With word-level timestamps, the decoder may receive tokens decoded from the
        // entire audio chunk in one prefill call, so the static prompt length needs to
        // reach almost the full KV-cache size rather than the usual (smaller) max prompt.
        // This is needed whether GenAI already decomposed cross-attention SDPA itself
        // (CPU/GPU) or NPUW is about to decompose it below (NPU).
        if (whisper_decompose_sdpa || ov::npuw::util::has_decomposed_cross_attention_sdpa(prefill_model)) {
            m_kvcache_desc.max_prompt_size = whisper_kvcache_size - 1;
        }

        auto prepare_prefill_model = ov::npuw::util::PrepareWhisperPrefillModel(m_kvcache_desc.max_prompt_size,
                                                                                whisper_lhs_seq_size,
                                                                                whisper_decompose_sdpa);
        prepare_prefill_model.run_on_model(prefill_model);                         // Whisper decoder model
        ov::npuw::util::PrepareWhisperKVCacheModel().run_on_model(kvcache_model);  // Whisper decoder_with_past model

        // FIXME: Whisper Decompose SDPA
        // WA: to mock new "cross_attention_qk_scaled_scores" outputs in original model
        if (whisper_decompose_sdpa) {
            m_decomposed_sdpa_size = prepare_prefill_model.get_decomposed_sdpa_size();
            auto& mutable_outputs = const_cast<std::vector<ov::Output<const ov::Node>>&>(this->outputs());
            for (size_t idx = 0; idx < m_decomposed_sdpa_size; idx++) {
                auto fake_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{});
                auto fake_result = std::make_shared<ov::op::v0::Result>(fake_param);
                fake_result->output(0).get_tensor().add_names(
                    {WhisperInferRequest::whisper_layer_names::qk_scores,
                     WhisperInferRequest::whisper_layer_names::qk_scores_ + std::to_string(idx)});

                mutable_outputs.emplace_back(fake_result->output(0));
            }
        }
    }

    LOG_DEBUG("Make prefill model with static shapes");
    m_max_lora_rank = m_cfg.get<::intel_npu::NPUW_LLM_MAX_LORA_RANK>();
    if (m_use_chunk_prefill) {
        ov::npuw::ReshapeToStatic(static_cast<uint32_t>(m_prefill_chunk_size),
                                  m_kvcache_desc.max_prompt_size,
                                  axes,
                                  m_max_lora_rank,
                                  0,
                                  true)
            .run_on_model(prefill_model);

        // A partial chunk is left-padded. Keep the conv/ssm state of linear-attention layers
        // (hybrid models) unaffected by the padding that sits between two real chunks.
        ov::npuw::MaskLinearAttentionPadding().run_on_model(prefill_model);
    } else {
        ov::npuw::ReshapeToStatic(m_kvcache_desc.max_prompt_size,
                                  m_kvcache_desc.max_prompt_size,
                                  axes,
                                  m_max_lora_rank,
                                  whisper_lhs_seq_size,
                                  true)
            .run_on_model(prefill_model);
    }
    if (!m_attention_mask_is_4d_float) {
        ov::npuw::RewriteGQAAttentionMask().run_on_model(prefill_model);
    }
    LOG_DEBUG("Make kvcache model with static shapes");

    if (m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK>()) {
        // Must run after ReshapeToStatic, before OptimizeValueTensors (V-tensor optimization).
        // No-op (returns false) for models without sliding-window attention layers.
        const uint32_t prefill_input_size =
            m_use_chunk_prefill ? static_cast<uint32_t>(m_prefill_chunk_size) : m_kvcache_desc.max_prompt_size;
        ov::npuw::ShrinkSlidingWindowKVCache swa_pass(m_kvcache_desc.max_prompt_size, prefill_input_size, axes);
        if (swa_pass.run_on_model(prefill_model)) {
            m_swa_window_size = swa_pass.window_size();
            LOG_INFO("ShrinkSlidingWindowKVCache applied to prefill model (max_prompt_size="
                     << m_kvcache_desc.max_prompt_size << ", prefill_input_size=" << prefill_input_size
                     << ", window_size=" << m_swa_window_size << ")");
            OPENVINO_ASSERT(!m_enable_prefix_caching,
                            "NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK and NPUW_LLM_ENABLE_PREFIX_CACHING cannot be enabled "
                            "simultaneously: the prefix cache restores KV blocks at offsets sized against "
                            "the full prompt capacity, which does not fit the window-shrunk SWA KV tensors.");
        }
    }

    // In case of Gemma3, we should remove `token_type_ids` from generate version of the model,
    // as it leads to inaccurate output otherwise.
    // NOTE: It is important to preserve `token_type_ids` in prefill model, however, as `token_type_ids`
    //       controls creation of correct blockwise attention mask for image tokens.
    ov::npuw::RemoveTokenTypeIds().run_on_model(kvcache_model);
    // Create generate model variants with different sizes.
    // A bidirectional encoder embedding model has no autoregressive generate step (no KV cache,
    // no single-token decode), so the seq_len=1 generate graph is invalid for it and must not be
    // built/compiled. Only the (whole-sequence) prefill model is used at inference time.
    std::vector<std::shared_ptr<ov::Model>> generate_model_variants;
    if (!m_is_encoder_embedding) {
        generate_model_variants = create_generate_model_variants(kvcache_model, axes, whisper_lhs_seq_size);
    } else {
        LOG_DEBUG("Encoder embedding model: skipping generate model variants (prefill-only).");
    }

    if (lm_head_model) {
        LOG_DEBUG("Shared LM head: slice the prefill output");
        // KVCache model is already reshaped to [1, max_generation_token_len, embed size],
        // so only apply slice to the Prefill model:
        ov::npuw::SliceOutEmbeds(axes.batch, m_kvcache_desc.max_generation_token_len).run_on_model(prefill_model);
        if (propagate_slice_up) {
            ov::npuw::PropagateSliceUp().run_on_model(prefill_model);
        }
        LOG_DEBUG("Make LM head model with static shapes");
        ov::npuw::ReshapeSlicedHeadToStatic(axes.batch, m_kvcache_desc.max_generation_token_len)
            .run_on_model(lm_head_model);
    }

    const auto prefill_attn_hint = m_cfg.get<::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT>();
    const auto generate_attn_hint = m_cfg.get<::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT>();
    const bool prefill_attn_dyn = prefill_attn_hint == ::intel_npu::npuw::llm::AttentionHint::DYNAMIC;
    const bool generate_attn_dyn = generate_attn_hint == ::intel_npu::npuw::llm::AttentionHint::DYNAMIC;

    const bool prefill_attn_pyramid = prefill_attn_hint == ::intel_npu::npuw::llm::AttentionHint::PYRAMID;
    const bool generate_attn_pyramid = generate_attn_hint == ::intel_npu::npuw::llm::AttentionHint::PYRAMID;

    const bool prefill_attn_hfa = prefill_attn_hint == ::intel_npu::npuw::llm::AttentionHint::HFA;
    const bool generate_attn_hfa = generate_attn_hint == ::intel_npu::npuw::llm::AttentionHint::HFA;

    // Integer KV-cache compression finds the K/V concats through the decomposed SDPA
    // (Softmax <- Add <- MatMul). With a DYNAMIC attention hint OptimizeValueTensors, the pass that
    // decomposes SDPA, is skipped, so the compression would find no pattern and leave the past KV
    // inputs as raw integers without dequantization. Reject the combination explicitly.
    // Without chunking the prefill model has no past KV inputs (RemoveEmptyKVInputs) and only quantizes the
    // present KV, which needs no SDPA pattern; its attention hint is not applied then either.
    // TODO: lift this once the compression pass handles a non-decomposed SDPA.
    const bool kv_cache_integer_storage =
        kv_kache_storage_type == ov::element::i8 || kv_kache_storage_type == ov::element::u8;
    const bool prefill_reads_past_kv_dyn = prefill_attn_dyn && m_use_chunk_prefill;
    OPENVINO_ASSERT(!kv_cache_integer_storage || !(prefill_reads_past_kv_dyn || generate_attn_dyn),
                    "KV-cache precision ",
                    kv_kache_storage_type,
                    " is not supported with a DYNAMIC attention hint (",
                    prefill_reads_past_kv_dyn ? "NPUW_LLM_PREFILL_ATTENTION_HINT" : "NPUW_LLM_GENERATE_ATTENTION_HINT",
                    "=DYNAMIC): integer KV-cache compression needs the unrolled (decomposed) SDPA. "
                    "Use a STATIC, PYRAMID or HFA attention hint, or an f16 KV-cache.");

    const bool optimize_v_tensors = m_cfg.get<::intel_npu::NPUW_LLM_OPTIMIZE_V_TENSORS>();
    if (optimize_v_tensors) {
        LOG_DEBUG("Check and apply opt layout");
        LOG_BLOCK();
        // Only optimize V tensors for static attention types
        if (!generate_attn_dyn) {
            // Apply optimization to all variants and track results
            size_t optimized_count = 0;
            for (auto& model_variant : generate_model_variants) {
                if (ov::npuw::util::OptimizeValueTensors(false, m_is_whisper).run_on_model(model_variant)) {
                    ++optimized_count;
                }
            }

            // Check consistency: either all or none should be optimized
            if (optimized_count == generate_model_variants.size()) {
                LOG_DEBUG("V-tensors transposed in generate model variants");
                m_kvcache_desc.v_tensors_transposed_gen = true;
            } else if (optimized_count == 0) {
                LOG_DEBUG("No V-tensors were optimized");
                m_kvcache_desc.v_tensors_transposed_gen = false;
            } else {
                // Partial optimization is not allowed
                OPENVINO_ASSERT(false,
                                "Partial optimization detected: ",
                                optimized_count,
                                " out of ",
                                generate_model_variants.size(),
                                " variants were optimized, which is not allowed.");
            }
        }
        if (!prefill_attn_dyn && ov::npuw::util::OptimizeValueTensors(true, m_is_whisper).run_on_model(prefill_model)) {
            LOG_DEBUG("V-tensors tranposed in prefill model");
            m_kvcache_desc.v_tensors_transposed_pre = true;
        }
    } else {
        LOG_DEBUG("Check and apply opt layout --- SKIPPED");
    }
    if (!m_is_embedding) {
        if (!m_use_chunk_prefill) {
            LOG_DEBUG("Removing EmptyKVInputs");
            NPUW_ASSERT(ov::npuw::RemoveEmptyKVInputs().run_on_model(prefill_model));
        } else {
            LOG_DEBUG("Don't remove input key/values from prefill model.");
            LOG_DEBUG("Ask prefill model to output key/values for prefill chunk size tokens.");
            ov::npuw::RedirectNewKvToOutput().run_on_model(prefill_model);
        }

        LOG_DEBUG("Optimize generate model to output key/values for new token.");
        for (size_t i = 0; i < generate_model_variants.size(); ++i) {
            ov::npuw::RedirectNewKvToOutput().run_on_model(generate_model_variants[i]);
        }
    }
    LOG_DEBUG("Converting KV-cache in generate model to" << kv_kache_storage_type);
    const auto kv_cache_compression_config = m_cfg.get<::intel_npu::NPUW_LLM_KV_CACHE_COMPRESSION>();
    for (size_t i = 0; i < generate_model_variants.size(); ++i) {
        ov::npuw::ConvertKVCacheToPrecision(kv_kache_storage_type,
                                            m_kvcache_desc.v_tensors_transposed_gen,
                                            kv_cache_compression_config)
            .run_on_model(generate_model_variants[i]);
    }
    LOG_DEBUG("Converting KV-cache in prefill model to" << kv_kache_storage_type);
    ov::npuw::ConvertKVCacheToPrecision(kv_kache_storage_type,
                                        m_kvcache_desc.v_tensors_transposed_pre,
                                        kv_cache_compression_config)
        .run_on_model(prefill_model);

    std::optional<std::string> user_compilation_mode_params = std::nullopt;
    if (const auto it = other_props.find("NPU_COMPILATION_MODE_PARAMS"); it != other_props.end()) {
        user_compilation_mode_params = it->second.as<std::string>();
    }

    auto prefill_config =
        prefill_config_opt.value_or(get_default_prefill_config(prefill_model, npudesc)).as<ov::AnyMap>();

    if (prefill_attn_hfa) {
        // Enable the mask-skipping optimization by default; the actual per-layer
        // decision (safe only for Causal, or SlidingWindow whose window already
        // covers the full context) is made independently for each SDPA subgraph in
        // HostFlashAttention::from(), based on the rt_info DetectAttentionMask wrote
        // above. Setting this to "NO" here (or via user-supplied config, which
        // overrides this below) acts as a master kill switch disabling the
        // optimization outright.
        prefill_config[ov::intel_npu::npuw::partitioning::attn_hfa_mask_skipping.name()] = "YES";
    }

    // NB: GENERATE_HINT is only applicable for default generate config!
    if (generate_config_opt.has_value() && npuw_llm_props.count(ov::intel_npu::npuw::llm::generate_hint.name())) {
        OPENVINO_THROW("GENERATE_HINT only works with default generate config!");
    }
    const ::intel_npu::npuw::llm::GenerateHint generate_hint = m_cfg.get<::intel_npu::NPUW_LLM_GENERATE_HINT>();
    auto generate_config =
        generate_config_opt.value_or(get_default_generate_config(npudesc, generate_hint)).as<ov::AnyMap>();

    const std::optional<std::string> default_compilation_mode_params =
        [&prefill_config]() -> std::optional<std::string> {
        if (const auto it = prefill_config.find("NPU_COMPILATION_MODE_PARAMS"); it != prefill_config.end()) {
            return it->second.as<std::string>();
        }
        return std::nullopt;
    }();

    auto prefill_config_addition_value =
        prefill_config_addition.has_value() ? prefill_config_addition.value().as<ov::AnyMap>() : ov::AnyMap{};
    auto generate_config_addition_value =
        generate_config_addition.has_value() ? generate_config_addition.value().as<ov::AnyMap>() : ov::AnyMap{};

    merge_config_with(prefill_config, other_props);
    merge_config_with(generate_config, other_props);
    merge_config_with(prefill_config, prefill_config_addition_value);
    // If model has multiple outputs, only logits will be extracted to a separate model.
    // Prefill will have all other outputs. It might be a wrong assumption that all of
    // them need to be sliced for, for instance, 1 token.
    if (lm_head_model) {
        LOG_DEBUG("LM head model is present, erasing NPUW_SLICE_OUT from prefill config.");
        prefill_config.erase("NPUW_SLICE_OUT");
    }
    merge_config_with(generate_config, generate_config_addition_value);
    if (user_compilation_mode_params.has_value() && default_compilation_mode_params.has_value() &&
        user_compilation_mode_params.value() != default_compilation_mode_params.value()) {
        LOG_WARN("User-provided NPU_COMPILATION_MODE_PARAMS overrides arch-aware setting \""
                 << default_compilation_mode_params.value() << "\". User value: \""
                 << user_compilation_mode_params.value() << "\".");
    }
    // Generate a random weights bank name unique to this LLMCompiledModel object
    auto weights_bank_name = ov::npuw::util::generate_random_string();
    LOG_VERB("Generated a unique weights bank name: " << weights_bank_name);

    // Associate each weights bank name with an ov::weight_sharing::Context and pass it
    // to the corresponding submodels through their configs. Submodels using the same
    // bank name receive the same context, while different bank names get separate contexts.
    // Use the generated bank name by default and preserve explicitly configured bank names.
    std::unordered_map<std::string, std::shared_ptr<ov::weight_sharing::Context>> shared_weight_ctx_per_bank;
    LOG_VERB("Create an OV Weight Sharing Context for weights bank: " << weights_bank_name);
    shared_weight_ctx_per_bank[weights_bank_name] = std::make_shared<ov::weight_sharing::Context>();
    // Each submodel config may have a bank name preconfigured by the user. To preserve
    // the association above, assign contexts by the resolved bank name, sharing a context
    // only between submodels with matching bank names, whether generated or user-provided.
    auto [prefill_applied, prefill_bank_name] = apply_weights_bank_name_if_not_exist(prefill_config, weights_bank_name);
    LOG_INFO("Prefill config accepts the unique weights bank: " << (prefill_applied ? "yes" : "no")
                                                                << ", bank name: " << prefill_bank_name);
    assign_model_sharing_context_for_bank(prefill_config, prefill_bank_name, shared_weight_ctx_per_bank);

    // Do the same for the generate config to ensure consistent context assignment across submodels.
    auto [generate_applied, generate_bank_name] =
        apply_weights_bank_name_if_not_exist(generate_config, weights_bank_name);
    LOG_INFO("Generate config accepts the unique weights bank: " << (generate_applied ? "yes" : "no")
                                                                 << ", bank name: " << generate_bank_name);
    assign_model_sharing_context_for_bank(generate_config, generate_bank_name, shared_weight_ctx_per_bank);
    LOG_VERB("Create an OV Weight Sharing Context for weights bank: " << weights_bank_name);

    // Handle attention hints. FIXME: Maybe it makes sense to make those
    // mutually exclusive with the precise configuration sections as well
    const ov::AnyMap dyn_attn_opts = {
        {"NPUW_ONLINE_PIPELINE", "REP"},
        {"NPUW_ONLINE_ISOLATE", "ATTN"},
        {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"},
        {"NPUW_UNFOLD_IREQS", "NO"},
    };

    if (m_use_chunk_prefill && (prefill_attn_pyramid || prefill_attn_hfa || prefill_attn_dyn)) {
        prefill_config["NPUW_ATTN"] = ::intel_npu::NPUW_LLM_PREFILL_ATTENTION_HINT::toString(prefill_attn_hint);
        merge_config_with(prefill_config, dyn_attn_opts);
        // Gemma-4 E2B/E4B: the SWA<->Global boundary subgraphs (FFN tail + Global Q-proj
        // prefix) appear in two structurally distinct variants depending on the K/V source
        // of the preceding SWA layer:
        //   Variant A (L3->L4, L8->L9, L13->L14): SWA layer uses its own group K/V  -> 3 instances
        //   Variant B (L18->L19, L23->L24, L28->L29, L33->L34): SWA layer uses L13
        //             borrowed K/V (cloned by DuplicateSharedKVConcat)              -> 4 instances
        // Both variants fall below the default keep_blocks=5 threshold and remain as
        // separate FCE compile units.  Lower to 3 so both are folded into REP and
        // reused across their respective instances.
        if (is_per_layer_inputs_model) {
            prefill_config["NPUW_ONLINE_KEEP_BLOCKS"] = "3";
            if (propagate_slice_up) {
                prefill_config["NPUW_ONLINE_KEEP_BLOCKS_TAGGED"] = "attn";
            }
            LOG_INFO("Gemma-4 cross-group KV model: setting NPUW_ONLINE_KEEP_BLOCKS=3 for prefill");
        }
    }

    if (generate_attn_pyramid || generate_attn_hfa || generate_attn_dyn) {
        generate_config["NPUW_ATTN"] = ::intel_npu::NPUW_LLM_GENERATE_ATTENTION_HINT::toString(generate_attn_hint);
        merge_config_with(generate_config, dyn_attn_opts);
    }

    // Note: with dynamic attention in EITHER STAGE, we have to
    // explicitly disable the run-time fallback to so extra ov::Model
    // references won't be held by the npuw::CompiledModel, resulting
    // in a higher memory consumption. This behavior should be reworked!
    // The reason here is that NPUW_DEVICES may come as a global setting,
    // impacting all the stages.
    if (prefill_attn_dyn || generate_attn_dyn) {
        prefill_config["NPUW_FALLBACK_EXEC"] = "NO";
        generate_config["NPUW_FALLBACK_EXEC"] = "NO";
    }

    if (m_is_whisper) {
        update_config_for_whisper(prefill_config);
        if (is_int8_compressed(model)) {
            disable_ws_for_int8_whisper(prefill_config);
            disable_ws_for_int8_whisper(generate_config);
            LOG_INFO("WS is disabled for INT8 Whisper model.");
        }
    }

    if (m_is_embedding) {
        update_config_for_text_embed(prefill_config);
    }

    m_longrope_context_limit =
        ov::npuw::patterns::pre_compute::extract_longrope_context_limit(prefill_model).value_or(0u);
    if (m_longrope_context_limit > 0u) {
        LOG_INFO("Detected long-rope context limit: " << m_longrope_context_limit);
    }

    if (m_cfg.get<::intel_npu::NPUW_LLM_CACHE_ROPE>()) {
        LOG_DEBUG("Caching preROPE ");
        const uint32_t CACHE_ROPE_START = 2048;
        const bool is_best = (generate_hint == ::intel_npu::npuw::llm::GenerateHint::BEST_PERF);
        const bool force_rope_cache = m_longrope_context_limit > 0u;

        // Every variant derives its coefficients from the same model constants and
        // indexes them by absolute position, so the tables only differ in length -
        // keep one set covering the longest LUT.
        auto absorb_longrope_tables = [this](const auto& tables) {
            if (tables.rotary_ndims == 0) {
                return;
            }
            if (m_longrope_tables.rotary_ndims == 0) {
                m_longrope_tables = tables;
            } else {
                NPUW_ASSERT(m_longrope_tables.rotary_ndims == tables.rotary_ndims);
                m_longrope_tables.max_len = std::max(m_longrope_tables.max_len, tables.max_len);
            }
        };

        if (!is_best || (max_prompt_len >= CACHE_ROPE_START || force_rope_cache)) {
            LOG_DEBUG("Enable RoPE Cache for prefill");
            ov::npuw::patterns::pre_compute::RopeCache rope_prefill_cacher(max_prompt_len);
            rope_prefill_cacher.run_on_model(prefill_model);
            absorb_longrope_tables(rope_prefill_cacher.host_tables());
        }

        // Apply RoPE Cache to all generate variant models
        for (size_t i = 0; i < generate_model_variants.size(); ++i) {
            const uint32_t kv_size = m_kvcache_sizes[i];
            if (!is_best || (kv_size >= CACHE_ROPE_START || force_rope_cache)) {
                LOG_DEBUG("Enable RoPE Cache for generate variant with size: " << kv_size);
                ov::npuw::patterns::pre_compute::RopeCache rope_cacher(kv_size);
                rope_cacher.run_on_model(generate_model_variants[i]);
                absorb_longrope_tables(rope_cacher.host_tables());
            }
        }

        // The long factors are only worth materializing if a position can actually reach
        // the context limit and they differ from the short ones - models that declare
        // LongRoPE but set the limit at (or beyond) their whole context, or repeat the
        // same factors twice, always run in the short mode.
        m_longrope_tables.has_long = m_longrope_context_limit < m_longrope_tables.max_len &&
                                     m_longrope_tables.inv_freq_long != m_longrope_tables.inv_freq_short;
        if (m_longrope_tables.rotary_ndims > 0 && !m_longrope_tables.has_long) {
            LOG_INFO("LongRoPE long factors are unreachable for this configuration - keeping the short ones only");
        }
        m_longrope_tables.rebuild_tables();
    }

    if (is_moe) {
        ov::npuw::moe::configure_static_stages(m_cfg,
                                               npudesc,
                                               npuw_llm_props,
                                               prefill_model,
                                               generate_model_variants,
                                               prefill_config,
                                               generate_config);
    }

    // Regularize models for the better partitioning assuming it is a transformer
    // Apply these transformations to all variant models
    {
        ov::npuw::patterns::regularize::RegularizeSDPA(prefill_attn_dyn || prefill_attn_pyramid || prefill_attn_hfa)
            .run_on_model(prefill_model);
        for (auto& model_variant : generate_model_variants) {
            ov::npuw::patterns::regularize::RegularizeSDPA(generate_attn_dyn || generate_attn_pyramid ||
                                                           generate_attn_hfa)
                .run_on_model(model_variant);
        }
    }

    // Apply block-based KV cache transformation for chunk prefill after ShapeOfParameter
    // This ensures ShapeOf nodes are already regularized before transformation
    if (m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE>()) {
        const bool integer_kv_cache =
            kv_kache_storage_type == ov::element::i8 || kv_kache_storage_type == ov::element::u8;
        OPENVINO_ASSERT(!integer_kv_cache,
                        "NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE cannot be combined with integer KV-cache precision.");
        if (m_attention_mask_is_4d_float) {
            OPENVINO_THROW_NOT_IMPLEMENTED("4D float attention_mask mode does not support "
                                           "NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE yet.");
        }
        if (m_use_chunk_prefill && !m_is_embedding && (prefill_attn_hfa || prefill_attn_pyramid)) {
            const uint32_t block_size = static_cast<uint32_t>(m_prefill_chunk_size);

            LOG_DEBUG("Applying SplitKVCacheIntoBlocks (block_size=" << block_size << ")");
            LOG_BLOCK();

            bool all_transformed = true;
            auto apply_block_kv_transform =
                [&](std::shared_ptr<ov::Model>& model, bool v_transposed, const std::string& tag) {
                    ov::pass::Manager mgr(tag);
                    mgr.register_pass<ov::npuw::pass::SplitKVCacheIntoBlocks>(block_size, v_transposed);
                    if (mgr.run_passes(model)) {
                        LOG_INFO("SplitKVCacheIntoBlocks applied: " << tag);
                    } else {
                        LOG_WARN("SplitKVCacheIntoBlocks had no effect: " << tag);
                        all_transformed = false;
                    }
                };

            apply_block_kv_transform(prefill_model, m_kvcache_desc.v_tensors_transposed_pre, "prefill");

            for (size_t i = 0; i < generate_model_variants.size(); ++i) {
                apply_block_kv_transform(generate_model_variants[i],
                                         m_kvcache_desc.v_tensors_transposed_gen,
                                         "generate_" + std::to_string(i));
            }

            if (!all_transformed) {
                OPENVINO_THROW("NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE=YES: "
                               "SplitKVCacheIntoBlocks had no effect on one or more models. "
                               "Ensure the model uses HFA or Pyramid attention pattern.");
            }
            m_is_block_kv_cache = true;
            if (m_enable_prefix_caching && m_prefix_caching_block_size != m_prefill_chunk_size) {
                // One cached block must map to exactly one KV pool block.
                LOG_INFO("Prefix caching block size is adjusted to " << m_prefill_chunk_size
                                                                     << " to match the KV cache block size");
                m_prefix_caching_block_size = m_prefill_chunk_size;
            }
        } else {
            LOG_WARN("NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE=YES was requested but could not be applied. "
                     "Block-based KV cache requires: chunk prefill enabled, "
                     "HFA or Pyramid attention, and a non-embedding model. "
                     "Falling back to monolithic (continuous) KV cache.");
        }
    }

    // A LongRoPE model can flip between its short- and its long-factor coefficients in
    // the middle of a conversation, and NPUW repairs that by re-rotating the cached keys
    // in place (llm_longrope_kv.hpp). That rewrite needs a non-quantized key cache.
    // Where it cannot run there is no correct fallback - the cache would stay in the old
    // rotation frame and every answer past the crossing would be garbage - so refuse the
    // combination here rather than at the crossing token.
    if (m_longrope_tables.has_long) {
        OPENVINO_ASSERT(kv_kache_storage_type == ov::element::f16 || kv_kache_storage_type == ov::element::f32,
                        "NPUW: a ",
                        kv_kache_storage_type,
                        " KV cache cannot be re-rotated when the LongRoPE mode changes. "
                        "Use an f16 or f32 KV cache for this model.");
    }

    // Duplicate shared K/V broadcast chains in the prefill model so that each downstream
    // SDPA gets its own independent Concat chain.  This enables TagSDPA/SDPADecomposed to
    // isolate and convert each SDPA to HFA independently (e.g. Gemma-4 L15–L34 reuse
    // L13/L14 KV).
    if ((prefill_attn_hfa || prefill_attn_pyramid) && !m_is_embedding) {
        ov::pass::GraphRewrite rewr;
        rewr.add_matcher<ov::npuw::pass::DuplicateSharedKVConcat>();
        if (rewr.run_on_model(prefill_model)) {
            LOG_INFO("DuplicateSharedKVConcat applied to prefill model");
        }
    }

    ov::AnyMap lm_head_config;
    if (lm_head_model) {
        lm_head_config = get_default_lm_head_config(npudesc);
        merge_config_with(lm_head_config, other_props);
        auto lm_head_config_addition_value = lm_head_config_addition.value_or(ov::AnyMap{}).as<ov::AnyMap>();
        merge_config_with(lm_head_config, lm_head_config_addition_value);
    }

    // Check if we can apply u8->i8 conversion on LMHead and configure it if that's the case
    const bool lm_head_wai = lm_head_model && vocab_is_closure(lm_head_config) &&
                             lm_head_supports_asym_wai(plugin, npudesc, lm_head_config) &&
                             !lm_head_has_f16_subnormal_scale(lm_head_model);
    // The embedding Gather in the prefill and generate models is shifted only if it reads the LM head vocabulary.
    const bool shift_embeddings = lm_head_wai && embedding_shares_lm_head_vocab && vocab_is_closure(prefill_config) &&
                                  vocab_is_closure(generate_config);
    if (embedding_shares_lm_head_vocab && !shift_embeddings) {
        LOG_INFO("NPUW_LLM_VOCAB_ASYM_SHARED is turned off: it needs the LM head weights-as-inputs, and NPUW_FOLD, "
                 "NPUW_FUNCALL_FOR_ALL and NPUW_HOST_GATHER in every stage.");
        m_cfg.update({{"NPUW_LLM_VOCAB_ASYM_SHARED", "NO"}});
    }
    if (lm_head_wai) {
        std::vector<ov::npuw::Vocab> lm_head_vocabs;
        if (ov::npuw::InsertVocabSub128(lm_head_vocabs).run_on_model(lm_head_model)) {
            LOG_INFO("LM head u8 asymmetric vocabulary is shifted by 128 and becomes weights-as-inputs.");
        } else {
            LOG_INFO("LM head has no u8 asymmetric vocabulary - Sub128 insertion is skipped.");
        }
        if (shift_embeddings && !lm_head_vocabs.empty()) {
            // InsertEmbeddingSub128 shifts only a Gather that reads one of the shifted LM head vocabularies.
            for (const auto& embedding_model : generate_model_variants) {
                ov::npuw::InsertEmbeddingSub128(lm_head_vocabs).run_on_model(embedding_model);
            }
            ov::npuw::InsertEmbeddingSub128(lm_head_vocabs).run_on_model(prefill_model);
        }
    }

    if (!m_is_whisper && !m_is_embedding && !m_is_encoder_embedding) {
        convert_prefill_inputs_to_f16(prefill_model, prefill_config);
    }

    // Compile multiple generate model variants with different sizes
    compile_generate_model_variants(generate_model_variants, plugin, generate_config);
    m_prefill_compiled = m_compiled_model_factory(prefill_model, plugin, prefill_config);
    NPUW_ASSERT(m_prefill_compiled && "Can't create ov::npuw::CompiledModel for passed prefill "
                                      "model and its config, please check passed config.");
    if (m_use_chunk_prefill) {
        LOG_VERB("Find all models outputs besides logits that have sequence dimension to handle in chunked prefill.");
        m_prefill_other_outs_seqdims =
            find_other_outputs_with_seqdim(m_prefill_compiled, other_dynamic_outputs, m_prefill_chunk_size);
    }
    if (lm_head_model) {
        auto [lm_head_applied, lm_head_bank_name] =
            apply_weights_bank_name_if_not_exist(lm_head_config, weights_bank_name);
        LOG_INFO("LM Head config accepts the unique weights bank: " << (lm_head_applied ? "yes" : "no")
                                                                    << ", bank name: " << lm_head_bank_name);
        assign_model_sharing_context_for_bank(lm_head_config, lm_head_bank_name, shared_weight_ctx_per_bank);
        m_lm_head_compiled = m_compiled_model_factory(lm_head_model, plugin, lm_head_config);
        NPUW_ASSERT(m_lm_head_compiled);
    }

    implement_properties();
    resolve_continuous_prefill();

    LOG_DEBUG("Done");
}

ov::npuw::LLMCompiledModel::LLMCompiledModel(const std::shared_ptr<ov::Model>& model,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             const bool serialized)
    : ov::npuw::ICompiledModel(model, plugin),
      m_name(model->get_friendly_name()),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc) {
    NPUW_ASSERT(serialized && "This constructor should only be utilized during deserialization!");
    ::intel_npu::registerNPUWLLMOptions(*m_options_desc);
    LOG_DEBUG("LLMCompiledModel is being deserialized, skipping the full constructor flow...");
}

void ov::npuw::LLMCompiledModel::export_model(std::ostream& stream) const {
    using namespace ov::npuw::s11n;

    // Identify encryption flow
    bool encryption_required = false;
    EncryptionCallbacks enc_callbacks;
    if (auto it = m_non_llm_props.find(ov::cache_encryption_callbacks.name());
        it != m_non_llm_props.end() && it->second.as<EncryptionCallbacks>().encrypt) {
        LOG_INFO("Encryption will be done via the function provided.");
        encryption_required = true;
        enc_callbacks.encrypt = it->second.as<EncryptionCallbacks>().encrypt;
    }

    // Identify either full flow or weightless
    bool is_weightless = true;
    if (auto it = m_non_llm_props.find(ov::cache_mode.name());
        it != m_non_llm_props.end() && it->second.as<CacheMode>() == CacheMode::OPTIMIZE_SPEED) {
        LOG_INFO("Serialization will be done via flow with weights.");
        is_weightless = false;
    }

    // Write header regardless of encryption requirement - to identify NPUW serializated blobs
    write_header(stream, NPUW_LLM_COMPILED_MODEL_INDICATOR);
    // Serialize encrypted flag
    write(stream, encryption_required);
    // Write flow identifier
    write(stream, is_weightless);

    if (!encryption_required) {
        CompiledContext ctx(false, nullptr, nullptr);
        return serialize(stream, ctx);
    }

    // In case of weightless flow the whole blob will be encrypted on NPUW side.
    std::stringstream non_encrypted_stream;
    if (is_weightless) {
        non_encrypted_stream.copyfmt(stream);
        CompiledContext ctx(false, nullptr, nullptr);
        serialize(non_encrypted_stream, ctx);
        std::string encrypted = enc_callbacks.encrypt(non_encrypted_stream.str());
        write(stream, encrypted);
    } else {
        // In case of blob with weights only encrypt XML part of the model
        CompiledContext ctx(true, enc_callbacks.encrypt, nullptr);
        serialize(stream, ctx);
    }
}

std::map<std::string, std::size_t> ov::npuw::LLMCompiledModel::serialize_prefill_other_outs_seqdims() const {
    std::map<std::string, std::size_t> by_name;
    for (const auto& [port, seqdim] : m_prefill_other_outs_seqdims) {
        by_name.emplace(port.get_any_name(), seqdim);
    }
    return by_name;
}

void ov::npuw::LLMCompiledModel::deserialize_prefill_other_outs_seqdims(
    const std::map<std::string, std::size_t>& by_name) {
    m_prefill_other_outs_seqdims.clear();
    const auto& prefill_outs = m_prefill_compiled->outputs();
    for (const auto& [port_name, seqdim] : by_name) {
        const auto& name = port_name;
        auto it =
            std::find_if(prefill_outs.begin(), prefill_outs.end(), [&name](const ov::Output<const ov::Node>& out) {
                return out.get_names().count(name) > 0;
            });
        OPENVINO_ASSERT(it != prefill_outs.end(),
                        "NPUW blob: prefill output '",
                        port_name,
                        "' from the seq-dim table is missing after import.");
        m_prefill_other_outs_seqdims.emplace(*it, seqdim);
    }
}

void ov::npuw::LLMCompiledModel::serialize(std::ostream& raw_stream, const ov::npuw::s11n::CompiledContext& ctx) const {
    LOG_INFO("Serializing LLMCompiledModel...");
    LOG_BLOCK();

    using namespace ov::npuw::s11n;

    // Identify either full flow or weightless
    bool is_weightless = true;
    if (auto it = m_non_llm_props.find(ov::cache_mode.name());
        it != m_non_llm_props.end() && it->second.as<CacheMode>() == CacheMode::OPTIMIZE_SPEED) {
        LOG_INFO("Serialization will be done via flow with weights.");
        is_weightless = false;
    }

    // The shared weights bank is written below by this wrapper, not by the stages. Let the stages report first: weights
    // that were banked for an NPU without a device cannot be imported once a stage has failed over to another device.
    if (!is_weightless) {
        for (const auto& compiled_variant : m_generate_compiled_variants) {
            compiled_variant->warn_offline_weights_unimportable();
        }
        m_prefill_compiled->warn_offline_weights_unimportable();
        if (m_lm_head_compiled) {
            m_lm_head_compiled->warn_offline_weights_unimportable();
        }
    }

    auto write_model_meta = [&](std::ostream& model_stream) {
        auto stream = Stream::writer(model_stream);
        // Serialize name
        stream & m_name;

        // Serialize inputs and outputs
        stream& inputs() & outputs();

        // Serialize LLMCompiledModel-specific data
        stream & m_kvcache_desc.max_prompt_size & m_kvcache_desc.total_size & m_kvcache_desc.num_stored_tokens &
            m_kvcache_desc.dim & m_kvcache_desc.max_generation_token_len & m_kvcache_desc.v_tensors_transposed_pre &
            m_kvcache_desc.v_tensors_transposed_gen & m_prefill_chunk_size & m_use_chunk_prefill & m_max_lora_rank &
            m_enable_prefix_caching & m_prefix_caching_block_size & m_prefix_caching_max_num_blocks &
            m_longrope_context_limit & m_is_whisper & m_eos_token_id & m_decomposed_sdpa_size & m_is_eagle &
            m_is_embedding & m_is_block_kv_cache & m_is_encoder_embedding & m_swa_window_size;

        // LongRoPE cos/sin tables: the transformed graphs have npuw_lr_cos/npuw_lr_sin
        // inputs the host must fill every call, but deserialization imports already-
        // compiled children and never re-runs RopeCache - so they have to travel with
        // the blob. Only the dimensions and the two inverse-frequency arrays are
        // written; LongRopeCosSin::serialize() rebuilds the tables on read.
        stream & m_longrope_tables;

        // Write config
        stream & m_cfg;

        // Serialize KV cache model variants
        auto variant_count = static_cast<uint32_t>(m_generate_compiled_variants.size());
        stream & m_kvcache_sizes & variant_count;

        // Serialize CompiledModels
        // Note: no need to pass any encryption here as it's done in export_model()
        // This cache is collected on the original LLM graph before BF16->FP16
        // conversion and submodel splitting. Child CompiledModels must serialize
        // this propagated view, not just their local post-transform snapshot.
        CompiledContext enc_ctx(false, nullptr, nullptr, m_bf16_consts);

        // Serialize all generate variants
        for (const auto& compiled_variant : m_generate_compiled_variants) {
            compiled_variant->serialize(model_stream, enc_ctx);
        }

        m_prefill_compiled->serialize(model_stream, enc_ctx);
        const bool is_shared_lm_head = m_lm_head_compiled != nullptr;
        stream & is_shared_lm_head;
        if (is_shared_lm_head) {
            m_lm_head_compiled->serialize(model_stream, enc_ctx);
        }

        // The chunked-prefill outputs' sequence-dimension table is keyed by model output ports,
        // which cannot be serialized directly. Export it by tensor name instead, so it can be
        // rebuilt against the restored prefill model on import.
        auto other_outs_seqdims = serialize_prefill_other_outs_seqdims();
        stream & other_outs_seqdims;
    };

    std::stringstream non_encrypted_stream;
    if (ctx.encrypted) {
        NPUW_ASSERT(ctx.encrypt && "Encryption function isn't provided!");
        non_encrypted_stream.copyfmt(raw_stream);
        write_model_meta(non_encrypted_stream);
        std::string encrypted_str = ctx.encrypt(non_encrypted_stream.str());
        write(raw_stream, encrypted_str);
    } else {
        write_model_meta(raw_stream);
    }

    // Serialize bank name. Prefill and kvcache have to share a bank, so either one names it. An
    // encoder embedding model is prefill-only, and then there is no kvcache model to compare
    // against and the prefill bank is simply the only one.
    const auto& bank = m_prefill_compiled->get_weights_bank();
    NPUW_ASSERT(bank && "Prefill model should have a weights bank!");
    NPUW_ASSERT((!m_kvcache_compiled || m_kvcache_compiled->get_weights_bank() == bank) &&
                "Prefill and KVCache models' weight bank should be shared!");
    auto stream = Stream::writer(raw_stream);
    auto bank_name = bank->get_name();
    stream & bank_name;

    if (!is_weightless) {
        stream&* bank;
    }

    LOG_INFO("Done.");
}

std::shared_ptr<ov::npuw::LLMCompiledModel> ov::npuw::LLMCompiledModel::import_model(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    LOG_INFO("Deserializing LLMCompiledModel...");
    LOG_BLOCK();

    using namespace ov::npuw::s11n;

    // Sanity check the header (magic numbers + versions)
    read_and_check_header(stream, NPUW_LLM_COMPILED_MODEL_INDICATOR, "LLMCompiledModel");

    bool encrypted = false;
    read(stream, encrypted);
    bool is_weightless = true;
    read(stream, is_weightless);

    std::unordered_map<std::string, std::shared_ptr<ov::weight_sharing::Context>> shared_weight_ctx_per_bank;
    auto read_and_finalize_banks = [&](std::istream& model_stream,
                                       const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled) {
        auto stream = Stream::reader(model_stream);
        std::string bank_name;
        stream & bank_name;

        shared_weight_ctx_per_bank[bank_name] = std::make_shared<ov::weight_sharing::Context>();
        if (is_weightless) {
            auto bank = ov::npuw::weights::bank(bank_name,
                                                compiled->get_plugin()->get_core(),
                                                "",
                                                shared_weight_ctx_per_bank[bank_name]);

            for (const auto& compiled_variant : compiled->m_generate_compiled_variants) {
                compiled_variant->set_weights_bank(bank);
                compiled_variant->finalize_weights_bank();
            }

            compiled->m_prefill_compiled->set_weights_bank(bank);
            compiled->m_prefill_compiled->finalize_weights_bank();

            if (compiled->m_lm_head_compiled) {
                compiled->m_lm_head_compiled->set_weights_bank(bank);
                compiled->m_lm_head_compiled->finalize_weights_bank();
            }
        } else {
            auto bank = ov::npuw::weights::bank(bank_name,
                                                compiled->get_plugin()->get_core(),
                                                "",
                                                shared_weight_ctx_per_bank[bank_name]);
            stream&* bank;

            // Encoder embedding models are prefill-only: no kvcache/generate compiled models.
            if (compiled->m_kvcache_compiled) {
                compiled->m_kvcache_compiled->set_weights_bank(bank);
            }
            for (const auto& compiled_variant : compiled->m_generate_compiled_variants) {
                compiled_variant->set_weights_bank(bank);
                compiled_variant->reconstruct_closure();
            }

            compiled->m_prefill_compiled->set_weights_bank(bank);
            compiled->m_prefill_compiled->reconstruct_closure();

            if (compiled->m_lm_head_compiled) {
                compiled->m_lm_head_compiled->set_weights_bank(bank);
                compiled->m_lm_head_compiled->reconstruct_closure();
            }
        }
    };

    if (!encrypted) {
        CompiledContext ctx(false, nullptr, nullptr);
        auto compiled_model = ov::npuw::LLMCompiledModel::deserialize(stream, plugin, properties, ctx);
        NPUW_ASSERT(compiled_model && "Couldn't import NPUW compiled model!");
        read_and_finalize_banks(stream, compiled_model);
        LOG_INFO("Done.");
        return compiled_model;
    }

    EncryptionCallbacks enc_callbacks;
    NPUW_ASSERT(properties.count(ov::cache_encryption_callbacks.name()) &&
                properties.at(ov::cache_encryption_callbacks.name()).as<EncryptionCallbacks>().decrypt &&
                "Model is encrypted but no decrypt function was provided!");
    enc_callbacks.decrypt = properties.at(ov::cache_encryption_callbacks.name()).as<EncryptionCallbacks>().decrypt;

    LOG_INFO("Decryption will be done via the function provided.");

    std::shared_ptr<ov::npuw::LLMCompiledModel> compiled_model = nullptr;

    // Model is encrypted
    if (is_weightless) {
        std::string encrypted_str;
        read(stream, encrypted_str);
        std::istringstream decrypted_stream(enc_callbacks.decrypt(encrypted_str));
        CompiledContext ctx(false, nullptr, nullptr);
        compiled_model = ov::npuw::LLMCompiledModel::deserialize(decrypted_stream, plugin, properties, ctx);
    } else {
        CompiledContext ctx(true, nullptr, enc_callbacks.decrypt);
        compiled_model = ov::npuw::LLMCompiledModel::deserialize(stream, plugin, properties, ctx);
    }

    NPUW_ASSERT(compiled_model && "Couldn't import NPUW compiled model!");
    read_and_finalize_banks(stream, compiled_model);

    if (!shared_weight_ctx_per_bank.empty()) {
        LOG_INFO("Done with shared weight contexts: " << shared_weight_ctx_per_bank.size());
    } else {
        LOG_INFO("Done.");
    }

    return compiled_model;
}

std::shared_ptr<ov::npuw::LLMCompiledModel> ov::npuw::LLMCompiledModel::deserialize(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties,
    const ov::npuw::s11n::CompiledContext& ctx) {
    using namespace ov::npuw::s11n;

    auto read_model_meta = [&](std::istream& model_stream) {
        auto stream = Stream::reader(model_stream);
        // Deserialize model name first
        std::string model_name;
        stream & model_name;

        // Create a dummy CompiledModel with an empty ov::Model - this will skip the constructor flow
        // to continue deserialization
        ov::ParameterVector parameters;
        ov::NodeVector results;

        stream & parameters & results;

        auto ov_model = std::make_shared<ov::Model>(ov::as_output_vector(results), parameters, model_name);

        auto compiled = std::make_shared<ov::npuw::LLMCompiledModel>(ov_model, plugin, true);

        // Deserialize LLMCompiledModel-specific data
        stream & compiled->m_kvcache_desc.max_prompt_size & compiled->m_kvcache_desc.total_size &
            compiled->m_kvcache_desc.num_stored_tokens & compiled->m_kvcache_desc.dim &
            compiled->m_kvcache_desc.max_generation_token_len & compiled->m_kvcache_desc.v_tensors_transposed_pre &
            compiled->m_kvcache_desc.v_tensors_transposed_gen & compiled->m_prefill_chunk_size &
            compiled->m_use_chunk_prefill & compiled->m_max_lora_rank & compiled->m_enable_prefix_caching &
            compiled->m_prefix_caching_block_size & compiled->m_prefix_caching_max_num_blocks &
            compiled->m_longrope_context_limit & compiled->m_is_whisper & compiled->m_eos_token_id &
            compiled->m_decomposed_sdpa_size & compiled->m_is_eagle & compiled->m_is_embedding &
            compiled->m_is_block_kv_cache & compiled->m_is_encoder_embedding & compiled->m_swa_window_size;

        // Not serialized: derived from the restored inputs, the same way as at compile time.
        compiled->m_attention_mask_is_4d_float = is_4d_float_attention_mask(ov_model);

        // LongRoPE cos/sin tables - see the matching comment in serialize()
        stream & compiled->m_longrope_tables;

        // Deserialize config
        stream & compiled->m_cfg;
        compiled->implement_properties();

        // Deserialize KV cache model variants
        stream & compiled->m_kvcache_sizes;
        uint32_t num_variants = 0;
        stream & num_variants;

        // m_kvcache_sizes and the generate variants are conceptually one object: the size table
        // has exactly one entry per variant. They are serialized as two independent fields, so a
        // corrupted blob can declare a size table that disagrees with the variant count. The two
        // containers are later indexed by each other's size, so a mismatch is an out-of-bounds
        // access. Enforce the invariant here, at restore time, before anything can consume it.
        OPENVINO_ASSERT(compiled->m_kvcache_sizes.size() == num_variants,
                        "NPUW blob: kvcache size table (",
                        compiled->m_kvcache_sizes.size(),
                        ") does not match generate variant count (",
                        num_variants,
                        ").");
        // Mirrors create_sync_infer_request(): only the encoder embedding request runs without generate variants.
        const bool is_prefill_only =
            !compiled->m_is_whisper && compiled->m_is_embedding && compiled->m_is_encoder_embedding;
        OPENVINO_ASSERT(num_variants > 0 || is_prefill_only,
                        "NPUW blob: no generate variants for a model that requires them.");

        compiled->m_generate_compiled_variants.reserve(num_variants);

        // Deserialize CompiledModels
        // Note: no need to pass any encryption here as it's done in import_model()
        CompiledContext enc_ctx(false, nullptr, nullptr);

        // Deserialize all generate variants
        for (uint32_t i = 0; i < num_variants; ++i) {
            auto compiled_variant = ov::npuw::CompiledModel::deserialize(model_stream, plugin, properties, enc_ctx);
            compiled->m_generate_compiled_variants.push_back(compiled_variant);
        }

        // Set the main kvcache_compiled to the largest variant for backward compatibility
        if (!compiled->m_generate_compiled_variants.empty()) {
            compiled->m_kvcache_compiled = compiled->m_generate_compiled_variants.back();
        }

        compiled->m_prefill_compiled = ov::npuw::CompiledModel::deserialize(model_stream, plugin, properties, enc_ctx);
        bool is_shared_lm_head = false;
        stream & is_shared_lm_head;
        if (is_shared_lm_head) {
            compiled->m_lm_head_compiled =
                ov::npuw::CompiledModel::deserialize(model_stream, plugin, properties, enc_ctx);
        }

        // Rebuild the chunked-prefill outputs' sequence dimension table by matching tensor names
        // against the restored prefill model (see the matching comment in serialize()).
        std::map<std::string, std::size_t> other_outs_seqdims;
        stream & other_outs_seqdims;
        compiled->deserialize_prefill_other_outs_seqdims(other_outs_seqdims);

        // Reject blobs whose KVCacheDesc::dim is not a valid axis for the restored KV tensors.
        compiled->validate_imported_kvcache_dim();
        // Reject blobs whose restored stages lack inputs the request classes always look up.
        compiled->validate_imported_required_ports();
        // Reject blobs whose chunk/generation-length scalars disagree with the restored port shapes.
        compiled->validate_imported_sequence_extents();

        // The flag itself is not serialized. Resolving it here also keeps blobs written
        // before the write-back correct.
        compiled->resolve_continuous_prefill();

        return compiled;
    };

    std::shared_ptr<ov::npuw::LLMCompiledModel> compiled = nullptr;
    if (ctx.encrypted) {
        std::string encrypted_string;
        read(stream, encrypted_string);
        std::istringstream decrypted_stream(ctx.decrypt(encrypted_string));
        compiled = read_model_meta(decrypted_stream);
    } else {
        compiled = read_model_meta(stream);
    }

    NPUW_ASSERT(compiled && "Couldn't create NPUW compiled model!");

    return compiled;
}

void ov::npuw::LLMCompiledModel::validate_imported_kvcache_dim() const {
    // On the compile path every KV axis is in [0, rank), so an out-of-range one means a tampered blob.
    auto validate_ports = [this](const std::vector<ov::Output<const ov::Node>>& ports, bool v_transposed) {
        for (const auto& port : ports) {
            // Check every alias, so get_any_name()'s choice can't hide a KV port.
            for (const auto& name : port.get_names()) {
                const auto past_name = ov::npuw::util::present_to_past_key_values_name(name);
                const bool is_key = ov::npuw::util::isPastKeyParam(name) ||
                                    ov::npuw::util::isPresentKeyValuesKey(name).has_value() ||
                                    ov::npuw::util::isDQScaleOrZPKey(past_name);
                const bool is_value = ov::npuw::util::isPastValueParam(name) ||
                                      ov::npuw::util::isPresentKeyValuesValue(name).has_value() ||
                                      ov::npuw::util::isDQScaleOrZPValue(past_name);
                if (!is_key && !is_value) {
                    continue;
                }
                // Same axis selection as the runtime KV copy/slice helpers.
                const uint32_t axis = (is_value && v_transposed) ? 3u : m_kvcache_desc.dim;
                const auto& rank = port.get_partial_shape().rank();
                OPENVINO_ASSERT(rank.is_static() && axis < static_cast<uint32_t>(rank.get_length()),
                                "NPUW blob: KV axis ",
                                axis,
                                " is out of range for tensor '",
                                name,
                                "' of rank ",
                                rank,
                                ".");
            }
        }
    };

    for (const auto& variant : m_generate_compiled_variants) {
        validate_ports(variant->inputs(), m_kvcache_desc.v_tensors_transposed_gen);
        validate_ports(variant->outputs(), m_kvcache_desc.v_tensors_transposed_gen);
    }
    if (m_prefill_compiled) {
        validate_ports(m_prefill_compiled->inputs(), m_kvcache_desc.v_tensors_transposed_pre);
        validate_ports(m_prefill_compiled->outputs(), m_kvcache_desc.v_tensors_transposed_pre);
    }
}

void ov::npuw::LLMCompiledModel::validate_imported_sequence_extents() const {
    // On the compile path, ReshapeToStatic sizes every prefill sequence-length port to exactly
    // m_prefill_chunk_size (chunked) or m_kvcache_desc.max_prompt_size (whole), and every generate
    // variant's to exactly m_kvcache_desc.max_generation_token_len - so the runtime staging copies'
    // `tensor->get_size() - count` is always a non-negative offset. Import restores those scalars
    // and deserializes the submodels - with their own, independent port shapes - as separate blob
    // fields; reject the blob unless the restored scalar still fits the restored port, so that
    // subtraction can never underflow into an out-of-bounds write.
    using layer_names = ov::npuw::LLMInferBaseRequest::layer_names;

    // A zero chunk size with chunking enabled is its own hazard: infer_chunked_prefill()'s
    // `current_prompts_len = min(remaining_prompts, chunk_prompt_len)` would always be 0, so
    // `remaining_prompts` never reaches 0 and the chunk loop never terminates. A chunk size
    // larger than max_prompt_size is unreachable on the compile path (it falls back to whole
    // prefill instead), but import restores both scalars independently with no such relation
    // enforced - and port extents alone can't catch it either, since a blob can simply enlarge
    // the restored child ports to match it. PrefixCachingHelper::find_cached_blocks() computes
    // `max_prompt_size - m_prefill_chunk_size` unconditionally whenever prefix caching is
    // enabled, so validate both scalar hazards directly together.
    OPENVINO_ASSERT(
        !m_use_chunk_prefill || (m_prefill_chunk_size > 0 && m_prefill_chunk_size <= m_kvcache_desc.max_prompt_size),
        "NPUW blob: chunked prefill is enabled with an invalid prefill chunk size (",
        m_prefill_chunk_size,
        "); it must be greater than 0 and no larger than the declared max prompt size (",
        m_kvcache_desc.max_prompt_size,
        ").");

    // The constructor forces chunking off for both of these request types (Whisper: chunk size
    // is reset to 0 before m_use_chunk_prefill is even computed; encoder-embedding: the flag is
    // explicitly cleared since a bidirectional encoder attends over the whole sequence at once)
    // - so it's unreachable together with m_is_whisper/m_is_encoder_embedding on the compile
    // path. Import restores m_use_chunk_prefill and these request-type flags as independent
    // blob fields with no such relation enforced. Both WhisperInferRequest::infer_prefill() and
    // the encoder-embedding prefill path always copy_n() the WHOLE declared prompt regardless of
    // this flag, so a forged blob with chunking enabled passes the port-size checks below
    // against the (smaller) chunk size while the real runtime copy still writes up to
    // max_prompt_size tokens into that chunk-sized buffer.
    OPENVINO_ASSERT(!m_use_chunk_prefill || (!m_is_whisper && !m_is_encoder_embedding),
                    "NPUW blob: chunked prefill is enabled for a request type that always "
                    "copies the whole prompt.");

    // The constructor always derives total_size as max_prompt_size + min_response_len and
    // asserts total_size >= max_prompt_size before ever building a generate variant (see
    // create_generate_model_variants()); import restores both scalars independently with no
    // such relation enforced. Whisper's generate path is exposed by this specifically:
    // WhisperInferRequest::infer_generate() only checks `num_stored_tokens == total_size` (not
    // >=) before indexing/copying with that count - if a forged max_prompt_size lets a single
    // prefill push num_stored_tokens past total_size in one step, that equality check never
    // fires and every subsequent generate call indexes out of bounds. Validate the scalar
    // relationship directly rather than relying on anything an attacker can simply skip over.
    OPENVINO_ASSERT(m_kvcache_desc.total_size >= m_kvcache_desc.max_prompt_size,
                    "NPUW blob: declared KV-cache total size (",
                    m_kvcache_desc.total_size,
                    ") is smaller than the declared max prompt size (",
                    m_kvcache_desc.max_prompt_size,
                    ").");

    // num_stored_tokens is restored from the blob too, and a fresh request never calls
    // prepare_for_new_conversation() before its first inference - so a nonzero forged value
    // is live from the start. WhisperInferRequest::infer() routes a single-token call
    // straight to infer_generate() whenever num_stored_tokens != 0, and infer_generate()'s
    // "cache full" guard is the same equality-only check noted above: a forged value that
    // merely avoids equaling total_size sails through it and is then used as a raw index
    // into the attention_mask and KV-cache tensors. Bound it to what any real conversation
    // can reach so every such index stays inside the tensors validated below.
    OPENVINO_ASSERT(m_kvcache_desc.num_stored_tokens <= m_kvcache_desc.total_size,
                    "NPUW blob: declared number of stored tokens (",
                    m_kvcache_desc.num_stored_tokens,
                    ") exceeds the declared KV-cache total size (",
                    m_kvcache_desc.total_size,
                    ").");

    // The sequence extent is the last axis, except for `inputs_embeds`, which ReshapeToStatic
    // lays out as [BATCH, SEQ_LEN, EMB_SIZE]. For 4-D attention masks, the last axis is the
    // key extent; the query extent is checked separately below.
    auto sequence_axis = [](const ov::Output<const ov::Node>& port, size_t rank) -> size_t {
        return port.get_names().count(layer_names::inputs_embeds) != 0 ? 1 : rank - 1;
    };

    auto sequence_extent = [&](const ov::Output<const ov::Node>& port) -> size_t {
        const auto& rank = port.get_partial_shape().rank();
        OPENVINO_ASSERT(rank.is_static() && rank.get_length() > 0,
                        "NPUW blob: input '",
                        port.get_any_name(),
                        "' does not have a static, non-scalar shape.");
        const auto axis = sequence_axis(port, static_cast<size_t>(rank.get_length()));
        OPENVINO_ASSERT(axis < static_cast<size_t>(rank.get_length()),
                        "NPUW blob: input '",
                        port.get_any_name(),
                        "' does not have a sequence-length dimension.");
        const auto& seq_dim = port.get_partial_shape()[axis];
        OPENVINO_ASSERT(seq_dim.is_static(),
                        "NPUW blob: input '",
                        port.get_any_name(),
                        "' does not have a static sequence-length dimension.");
        return static_cast<size_t>(seq_dim.get_length());
    };

    // The sequence axis alone isn't the whole story: the runtime staging copies also mix in
    // extents read straight from the independently-restored top-level port of the same name
    // (e.g. infer_chunked_prefill() scales the VLM `inputs_embeds` byte count by the
    // *top-level* port's embedding width, and pad_position_ids() indexes the destination using
    // the *source* (top-level) port's rank). A child port whose sequence axis checks out can
    // still underflow those computations if its element type, rank or any other dimension
    // disagrees with the top-level port - reject that mismatch too.
    auto validate_matches_top_level = [&](const ov::Output<const ov::Node>& child,
                                          const char* name,
                                          const std::vector<ov::Output<const ov::Node>>& child_ports) {
        const auto& child_rank_dim = child.get_partial_shape().rank();
        OPENVINO_ASSERT(child_rank_dim.is_static(), "NPUW blob: input '", name, "' does not have a static rank.");
        const auto rank = static_cast<size_t>(child_rank_dim.get_length());

        // ReshapeToStatic (see reshape_to_static.cpp) fixes each of these ports to one of a
        // small, known set of ranks, and every runtime consumer indexes assuming that exact
        // contract (e.g. input_ids->get_shape()[1] in every infer_prefill()/infer_generate()).
        // Pin it directly here instead of only cross-checking agreement with the top-level
        // model below: that model's shape is just as blob-controlled as this one, so a forged
        // blob could make both sides agree on the same wrong rank and still pass.
        if (std::strcmp(name, layer_names::attention_mask) == 0 && m_attention_mask_is_4d_float) {
            OPENVINO_ASSERT(rank == 4 && child.get_element_type().is_real(),
                            "NPUW blob: input 'attention_mask' must be a rank-4 floating-point tensor.");
        } else if (std::strcmp(name, layer_names::input_ids) == 0 ||
                   std::strcmp(name, layer_names::token_type_ids) == 0 ||
                   std::strcmp(name, layer_names::attention_mask) == 0) {
            OPENVINO_ASSERT(rank == 2, "NPUW blob: input '", name, "' rank (", rank, ") must be 2.");
        } else if (std::strcmp(name, layer_names::inputs_embeds) == 0) {
            OPENVINO_ASSERT(rank == 3, "NPUW blob: input '", name, "' rank (", rank, ") must be 3.");
        } else if (std::strcmp(name, layer_names::position_ids) == 0) {
            OPENVINO_ASSERT(rank == 2 || rank == 3, "NPUW blob: input '", name, "' rank (", rank, ") must be 2 or 3.");
        }

        const auto axis = sequence_axis(child, rank);

        // Require every non-sequence CHILD dimension to be static and non-zero, unconditionally
        // - whether or not a top-level port of the same name even exists to compare it against.
        // Matching (or merely not disagreeing with) the top-level shape doesn't by itself prove
        // the destination tensor has storage: e.g. a [0, chunk_size] child still satisfies the
        // sequence-extent check below, yet get_size() == 0 for the whole tensor, so the
        // right-aligned staging copies underflow subtracting from it regardless of what (if
        // anything) the top-level model declares for that axis.
        for (size_t i = 0; i < rank; ++i) {
            if (i == axis) {
                continue;  // the sequence axis is intentionally resized; checked separately
            }
            const auto& child_dim = child.get_partial_shape()[i];
            OPENVINO_ASSERT(child_dim.is_static() && child_dim.get_length() >= 1,
                            "NPUW blob: input '",
                            name,
                            "' dimension ",
                            i,
                            " (",
                            child_dim,
                            ") must be a static, non-zero extent.");
        }

        auto top = ov::npuw::util::find_port_by_name(inputs(), name);
        if (!top.has_value()) {
            if (std::strcmp(name, layer_names::position_ids) == 0) {
                // AddPositionIdsParam synthesizes this child port even when the original model
                // has no `position_ids` input of its own (the LFM-2 case); LLMInferRequest::
                // infer() then synthesizes a matching rank-2 i64 source tensor at runtime (see
                // `position_ids = ov::make_tensor(...)` there), batched off `input_ids`. The
                // The synthesized source is always rank 2 (LFM-2 is never VLM); match its
                // batch to the compiled input_ids sibling because no top-level position_ids
                // port exists to establish that relationship.
                OPENVINO_ASSERT(rank == 2, "NPUW blob: synthesized input 'position_ids' rank (", rank, ") must be 2.");
                OPENVINO_ASSERT(child.get_element_type() == ov::element::i64,
                                "NPUW blob: synthesized input 'position_ids' element type (",
                                child.get_element_type(),
                                ") must be i64.");
                auto position_source = ov::npuw::util::find_port_by_name(child_ports, layer_names::input_ids);
                if (!position_source.has_value()) {
                    position_source = ov::npuw::util::find_port_by_name(child_ports, layer_names::inputs_embeds);
                }
                OPENVINO_ASSERT(position_source.has_value(),
                                "NPUW blob: synthesized input 'position_ids' has no compiled input_ids or "
                                "inputs_embeds sibling.");
                const auto& position_source_batch = position_source->get_partial_shape()[0];
                const auto& position_ids_batch = child.get_partial_shape()[0];
                OPENVINO_ASSERT(position_source_batch.is_static() && position_ids_batch.is_static() &&
                                    position_source_batch == position_ids_batch,
                                "NPUW blob: synthesized input 'position_ids' batch dimension (",
                                position_ids_batch,
                                ") disagrees with its compiled input source (",
                                position_source_batch,
                                ").");
            }
            return;  // no corresponding top-level input to cross-check against
        }
        OPENVINO_ASSERT(child.get_element_type() == top->get_element_type(),
                        "NPUW blob: input '",
                        name,
                        "' element type (",
                        child.get_element_type(),
                        ") disagrees with the top-level model's (",
                        top->get_element_type(),
                        ").");
        const auto& top_rank_dim = top->get_partial_shape().rank();
        OPENVINO_ASSERT(top_rank_dim.is_static() && static_cast<size_t>(top_rank_dim.get_length()) == rank,
                        "NPUW blob: input '",
                        name,
                        "' rank (",
                        rank,
                        ") disagrees with the top-level model's (",
                        top_rank_dim,
                        ").");
        for (size_t i = 0; i < rank; ++i) {
            if (i == axis ||
                (m_attention_mask_is_4d_float && std::strcmp(name, layer_names::attention_mask) == 0 && i == 2)) {
                continue;  // the sequence axis is intentionally resized; checked separately
            }
            const auto& top_dim = top->get_partial_shape()[i];
            if (!top_dim.is_static()) {
                // A dynamic top-level dimension (e.g. a dynamic batch) carries no fixed value
                // the runtime copies could have mistakenly relied on - nothing to cross-check,
                // EXCEPT inputs_embeds' trailing embedding-width axis: infer_chunked_prefill()/
                // infer_whole_prefill() scale their copy byte counts by that axis's CONCRETE
                // runtime tensor value (input_ids->get_shape().back()), so a dynamic top-level
                // declaration would let a future inference call supply a wider tensor than the
                // statically-compiled child port actually has storage for, underflowing the
                // right-aligned copy regardless of what this import already validated.
                OPENVINO_ASSERT(std::strcmp(name, layer_names::inputs_embeds) != 0 || i != rank - 1,
                                "NPUW blob: input '",
                                name,
                                "' embedding-width dimension is dynamic in the top-level model; "
                                "cannot safely bound the runtime staging copy.");
                continue;
            }
            OPENVINO_ASSERT(child.get_partial_shape()[i] == top_dim,
                            "NPUW blob: input '",
                            name,
                            "' dimension ",
                            i,
                            " (",
                            child.get_partial_shape()[i],
                            ") disagrees with the top-level model's (",
                            top_dim,
                            ").");
        }
    };

    auto validate_extent = [&](const std::vector<ov::Output<const ov::Node>>& ports,
                               const char* name,
                               uint64_t required,
                               bool exact,
                               uint64_t query_required = 0) {
        auto port = ov::npuw::util::find_port_by_name(ports, name);
        if (!port.has_value()) {
            return;  // optional input not present on this model
        }
        validate_matches_top_level(*port, name, ports);
        const auto extent = sequence_extent(*port);
        // A declared limit of 0 (itself blob-controlled, e.g. a forged max_prompt_size or
        // max_generation_token_len) would make `required <= extent` pass trivially even for
        // a zero-length port - Whisper's raw one-token copies in particular never re-check
        // the caller's token count against anything else, so a zero-sized restored input_ids
        // port alone is enough to write out of bounds on the very first call.
        OPENVINO_ASSERT(
            extent > 0 && (exact ? required == extent : required <= extent),
            "NPUW blob: input '",
            name,
            "' sequence length (",
            extent,
            exact ? ") does not exactly match the declared limit (" : ") is zero or smaller than the declared limit (",
            required,
            ").");
        if (m_attention_mask_is_4d_float && std::strcmp(name, layer_names::attention_mask) == 0) {
            const auto query_extent = static_cast<uint64_t>(port->get_partial_shape()[2].get_length());
            OPENVINO_ASSERT(
                query_extent > 0 && (exact ? query_extent == query_required : query_extent >= query_required),
                "NPUW blob: attention_mask query length (",
                query_extent,
                ") does not satisfy the declared limit (",
                query_required,
                ").");
        }
    };

    if (m_prefill_compiled) {
        const auto& prefill_inputs = m_prefill_compiled->inputs();
        const uint64_t prefill_required = m_use_chunk_prefill ? m_prefill_chunk_size : m_kvcache_desc.max_prompt_size;
        // ReshapeToStatic always sizes every prefill sequence-length port to EXACTLY its required
        // value (see reshape_to_static.cpp) - never larger. An oversized restored prefill port isn't
        // just superfluous: WhisperInferRequest::infer_prefill() trusts the compiled prefill port's
        // real capacity to reflect max_prompt_size, incrementing num_stored_tokens by however many
        // tokens the caller's own (separately bounded) input actually contains - letting a blob
        // declare a bigger port than max_prompt_size would make that relationship (and the
        // total_size check above) meaningless, since nothing would contradict it at import time.
        constexpr bool require_exact_extent = true;
        for (const char* name : {layer_names::input_ids,
                                 layer_names::inputs_embeds,
                                 layer_names::position_ids,
                                 layer_names::token_type_ids}) {
            validate_extent(prefill_inputs, name, prefill_required, require_exact_extent);
        }
        // ReshapeToStatic always sizes attention_mask to EXACTLY max_prompt_size (the full KV
        // window), regardless of chunking (see reshape_to_static.cpp) - the chunk size is only
        // ever used as a narrower per-chunk copy length, never as the port's own extent.
        validate_extent(prefill_inputs,
                        layer_names::attention_mask,
                        m_kvcache_desc.max_prompt_size,
                        require_exact_extent,
                        prefill_required);

        if (m_is_whisper) {
            // infer_prefill() bounds the top-level 'encoder_hidden_states' tensor's actual
            // byte size against this compiled port's capacity at runtime (see
            // whisper/whisper_infer_request.cpp) - the top-level batch dimension is
            // legitimately dynamic (ModelBuilder::build_whisper_decoder() declares it
            // [-1, encoder_seq_len, hidden_size]), so import time cannot bound it via shape
            // alone. Pin the FIXED (non-batch) dimensions and element type here instead.
            auto encoder_hidden_states_child =
                ov::npuw::util::find_port_by_name(prefill_inputs, "encoder_hidden_states");
            if (encoder_hidden_states_child.has_value()) {
                auto encoder_hidden_states_top = ov::npuw::util::find_port_by_name(inputs(), "encoder_hidden_states");
                OPENVINO_ASSERT(encoder_hidden_states_top.has_value(),
                                "NPUW blob: Whisper model is missing a top-level 'encoder_hidden_states' input.");
                OPENVINO_ASSERT(
                    encoder_hidden_states_child->get_element_type() == encoder_hidden_states_top->get_element_type(),
                    "NPUW blob: input 'encoder_hidden_states' element type (",
                    encoder_hidden_states_child->get_element_type(),
                    ") disagrees with the top-level model's (",
                    encoder_hidden_states_top->get_element_type(),
                    ").");
                const auto& child_shape = encoder_hidden_states_child->get_partial_shape();
                const auto& top_rank = encoder_hidden_states_top->get_partial_shape().rank();
                OPENVINO_ASSERT(child_shape.is_static(),
                                "NPUW blob: input 'encoder_hidden_states' does not have a static shape.");
                OPENVINO_ASSERT(
                    top_rank.is_static() && static_cast<size_t>(top_rank.get_length()) == child_shape.size(),
                    "NPUW blob: top-level input 'encoder_hidden_states' rank disagrees with the compiled port's.");
                // Dim 0 (batch) is intentionally dynamic at the top level - the runtime
                // guard above bounds the actual caller-supplied byte count directly, since
                // no fixed contract can describe it here. Every other dimension is fixed by
                // the model architecture (encoder sequence length, hidden size).
                for (size_t i = 1; i < child_shape.size(); ++i) {
                    const auto& top_dim = encoder_hidden_states_top->get_partial_shape()[i];
                    OPENVINO_ASSERT(top_dim.is_static() && child_shape[i] == top_dim,
                                    "NPUW blob: input 'encoder_hidden_states' dimension ",
                                    i,
                                    " (",
                                    child_shape[i],
                                    ") disagrees with the top-level model's (",
                                    top_dim,
                                    ").");
                }
            }
        }
    }

    for (size_t i = 0; i < m_generate_compiled_variants.size(); ++i) {
        const auto& gen_inputs = m_generate_compiled_variants[i]->inputs();
        // Generate ports only need a floor: pyramid variant sizing and the Whisper total_size+1
        // special-case below make an exact per-call contract harder to state, and generate has
        // no equivalent "unbounded caller tensor length" runtime gap (each step is bounded to
        // exactly max_generation_token_len, already separately checked).
        constexpr bool require_exact_extent = false;
        for (const char* name : {layer_names::input_ids, layer_names::inputs_embeds, layer_names::position_ids}) {
            validate_extent(gen_inputs, name, m_kvcache_desc.max_generation_token_len, require_exact_extent);
        }
        // get_current_variant_capacity() (llm_infer_request.cpp) computes
        // m_kvcache_sizes[i] - max_generation_token_len and rejects a negative result. Both are
        // independently deserialized, and port extents can't expose the relation: a mask sized to
        // the generation limit satisfies a floor on it even when the declared window is smaller.
        // Check the table entry directly so decode can't fail after a successful import.
        OPENVINO_ASSERT(m_kvcache_sizes.at(i) >= m_kvcache_desc.max_generation_token_len,
                        "NPUW blob: KV cache size of generate variant ",
                        i,
                        " (",
                        m_kvcache_sizes.at(i),
                        ") is smaller than the declared max generation token length (",
                        m_kvcache_desc.max_generation_token_len,
                        ").");
        // ReshapeToStatic sizes each generate variant's attention_mask to that variant's own
        // KV window (m_kvcache_sizes[i]), not to max_generation_token_len - infer_generate()
        // copies the full stored-token history into it starting at offset 0, so the window
        // size is what has to hold.
        uint64_t attention_mask_required = m_kvcache_sizes.at(i);
        // Whisper is a special case on two counts: ReshapeToStatic gives its generate
        // attention_mask one extra slot (kvcache_size + 1, see reshape_to_static.cpp's
        // whisper-only branch), and WhisperInferRequest never switches generate variants - the
        // base ctor always sets m_kvcache_request = m_generate_requests.back() and nothing in
        // whisper_infer_request.cpp ever changes it, so only the LAST variant is reachable at
        // runtime. infer_generate() computes attention_mask_size - 2 and fills up to
        // num_stored_tokens, which is only ever bounded by kvcache_desc.total_size (the same
        // scalar the runtime compares num_stored_tokens against) - validate against total_size
        // directly rather than the independently-forgeable m_kvcache_sizes[i] entry, since a
        // blob can set that entry arbitrarily low without changing total_size.
        if (m_is_whisper && i + 1 == m_generate_compiled_variants.size()) {
            attention_mask_required =
                std::max<uint64_t>(attention_mask_required, static_cast<uint64_t>(m_kvcache_desc.total_size) + 1);

            // infer_generate() writes cache_position->data<int64_t>()[0] unconditionally on
            // this (the only reachable) variant - ReshapeToStatic always sizes this port to
            // exactly {1} (see reshape_to_static.cpp), but it is restored independently and
            // never checked above; a zero-length restored port would write past its allocation.
            auto cache_position = ov::npuw::util::find_port_by_name(gen_inputs, "cache_position");
            if (cache_position.has_value()) {
                const auto& cache_position_shape = cache_position->get_partial_shape();
                OPENVINO_ASSERT(cache_position_shape.is_static() && cache_position_shape.rank().get_length() == 1 &&
                                    cache_position_shape[0].get_length() == 1,
                                "NPUW blob: input 'cache_position' shape (",
                                cache_position_shape,
                                ") must be {1}.");
            }
        }
        validate_extent(gen_inputs,
                        layer_names::attention_mask,
                        attention_mask_required,
                        require_exact_extent,
                        m_kvcache_desc.max_generation_token_len);
    }
}

void ov::npuw::LLMCompiledModel::validate_imported_required_ports() const {
    using layer_names = ov::npuw::LLMInferBaseRequest::layer_names;

    // The request classes look these ports up with .at()/.value(), so a restored stage that lacks
    // one imports fine and only fails once inference starts.
    auto require_port =
        [](const std::vector<ov::Output<const ov::Node>>& ports, const char* name, const std::string& stage) {
            OPENVINO_ASSERT(ov::npuw::util::find_port_by_name(ports, name).has_value(),
                            "NPUW blob: ",
                            stage,
                            " model is missing required input '",
                            name,
                            "'.");
        };
    auto require_stage_ports = [&](const std::vector<ov::Output<const ov::Node>>& ports, const std::string& stage) {
        OPENVINO_ASSERT(ov::npuw::util::find_port_by_name(ports, layer_names::input_ids).has_value() ||
                            ov::npuw::util::find_port_by_name(ports, layer_names::inputs_embeds).has_value(),
                        "NPUW blob: ",
                        stage,
                        " model has neither 'input_ids' nor 'inputs_embeds' input.");
        require_port(ports, layer_names::attention_mask, stage);
    };

    if (m_prefill_compiled) {
        const auto& prefill_inputs = m_prefill_compiled->inputs();
        require_stage_ports(prefill_inputs, "prefill");
        if (m_is_whisper) {
            require_port(prefill_inputs, "encoder_hidden_states", "prefill");
        }
    }

    for (size_t i = 0; i < m_generate_compiled_variants.size(); ++i) {
        require_stage_ports(m_generate_compiled_variants[i]->inputs(), "generate variant " + std::to_string(i));
    }
    // WhisperInferRequest never switches variants, so only the last one is ever run.
    if (m_is_whisper && !m_generate_compiled_variants.empty()) {
        require_port(m_generate_compiled_variants.back()->inputs(), "cache_position", "last generate variant");
    }
}

std::shared_ptr<const ov::Model> ov::npuw::LLMCompiledModel::get_runtime_model() const {
    OPENVINO_NOT_IMPLEMENTED;
}

void ov::npuw::LLMCompiledModel::set_property(const ov::AnyMap& properties) {
    // Propagate to every inner compiled model once; they validate which keys are mutable
    std::lock_guard<std::mutex> lock(m_set_property_mutex);
    auto apply = [&](const std::shared_ptr<ov::npuw::ICompiledModel_v0>& cm) {
        if (cm) {
            cm->set_property(properties);
        }
    };
    apply(m_prefill_compiled);
    for (const auto& variant : m_generate_compiled_variants) {
        apply(variant);
    }
    // m_kvcache_compiled is the last generate variant when variants are used
    if (m_generate_compiled_variants.empty()) {
        apply(m_kvcache_compiled);
    }
    apply(m_lm_head_compiled);
}

void ov::npuw::LLMCompiledModel::resolve_continuous_prefill() {
    m_enable_continuous_prefill =
        m_cfg.get<::intel_npu::NPUW_LLM_ENABLE_CONTINUOUS_PREFILL>() && can_continue_prefill();
    m_cfg.update({{"NPUW_LLM_ENABLE_CONTINUOUS_PREFILL", m_enable_continuous_prefill ? "YES" : "NO"}});
    if (m_enable_continuous_prefill) {
        LOG_INFO("Continuous prefill is enabled");
    }
}

bool ov::npuw::LLMCompiledModel::can_continue_prefill() const {
    // Static exclusions for continuous prefill. Every condition here is knowable at
    // compile or import time. Per-turn limits like capacity, alignment and the
    // watermark are applied dynamically by the propose/grant channel instead.
    if (!m_use_chunk_prefill) {
        return false;  // whole (STATIC) prefill has no continuation path
    }
    if (m_enable_prefix_caching) {
        return false;  // the hash prefix cache restores full prompts, not deltas
    }
    if (m_is_whisper || m_is_embedding || m_is_eagle) {
        return false;  // out of scope pipelines
    }
    if (m_attention_mask_is_4d_float) {
        return false;  // a continued prefill stages only the 2D int64 attention_mask
    }
    if (m_longrope_context_limit > 0u) {
        return false;  // LongRoPE threshold can be crossed mid-generation
    }
    if (m_swa_window_size > 0u) {
        return false;
    }
    OPENVINO_ASSERT(m_prefill_compiled, "Continuous prefill probe requires a compiled prefill model.");
    const auto& prefill_inputs = m_prefill_compiled->inputs();
    for (const auto& input : prefill_inputs) {
        // A port can carry several names, so every one of them must clear the
        // exclusions; get_any_name() could return one that hides a match.
        for (const auto& name : input.get_names()) {
            if (ov::npuw::util::starts_with_past_qsa_state(name)) {
                return false;  // QSA state has no generate->prefill path
            }
            if (ov::npuw::util::starts_with_past_lincache(name)) {
                return false;  // linear/hybrid state has no generate->prefill path
            }
            if (ov::npuw::util::matchLoRAMatMulAString(name) || ov::npuw::util::matchLoRAMatMulBString(name) ||
                ov::npuw::util::matchLoRAMatMulAlphaString(name)) {
                return false;  // adapter change is only detected after the caller sliced
            }
            if (name == ov::npuw::LLMInferRequest::layer_names::inputs_embeds) {
                return false;  // VLM is out of scope in v1
            }
            if (name == ov::npuw::LLMInferRequest::layer_names::token_type_ids) {
                return false;  // token type ids are not routed through a continued prefill
            }
        }
    }
    // The request-level API must carry position ids: the prefill submodel gains them
    // from AddPositionIdsParam even when the original model has none, and a
    // synthesized sequence cannot express a continuation start.
    if (!ov::npuw::util::find_port_by_name(inputs(), ov::npuw::LLMInferRequest::layer_names::position_ids)
             .has_value()) {
        return false;
    }
    // Position ids must be the exact [batch, seq] sequence the runtime validation
    // accepts: 3-D M-RoPE cannot be validated as a contiguous continuation. This
    // check runs for every compiled model and must not throw, so a dynamic rank is
    // treated as unsupported rather than queried through PartialShape::size(),
    // which asserts a static rank.
    const auto position_ids_port =
        ov::npuw::util::find_port_by_name(prefill_inputs, ov::npuw::LLMInferRequest::layer_names::position_ids);
    if (!position_ids_port.has_value()) {
        return false;
    }
    const auto& position_ids_rank = position_ids_port.value().get_partial_shape().rank();
    if (position_ids_rank.is_dynamic() || position_ids_rank.get_length() != 2) {
        return false;
    }
    return true;
}

ov::Any ov::npuw::LLMCompiledModel::get_property(const std::string& name) const {
    OPENVINO_SUPPRESS_DEPRECATED_START
    if (name == ov::intel_npu::npuw::llm::prefill_config.name() ||
        name == ov::intel_npu::npuw::llm::generate_config.name()) {
        OPENVINO_THROW(name, " is write-only option!");
    }

    auto&& configIterator = m_prop_to_opt.find(name);
    if (configIterator != m_prop_to_opt.cend()) {
        return std::get<1>(configIterator->second)(m_cfg);
    } else {
        return m_prefill_compiled->get_property(name);
    }
    OPENVINO_SUPPRESS_DEPRECATED_END
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::LLMCompiledModel::create_sync_infer_request() const {
    auto* non_const_this = const_cast<ov::npuw::LLMCompiledModel*>(this);  // because of const in API
    if (m_is_whisper) {
        return non_const_this->create_whisper_infer_request();
    } else if (m_is_embedding) {
        return m_is_encoder_embedding ? non_const_this->create_encoder_embedding_infer_request()
                                      : non_const_this->create_embedding_infer_request();
    } else {
        return non_const_this->create_llm_infer_request();
    }
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::LLMCompiledModel::create_llm_infer_request() {
    auto this_sptr = std::static_pointer_cast<ov::npuw::LLMCompiledModel>(shared_from_this());
    return std::make_shared<ov::npuw::LLMInferRequest>(this_sptr);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::LLMCompiledModel::create_whisper_infer_request() {
    auto this_sptr = std::static_pointer_cast<ov::npuw::LLMCompiledModel>(shared_from_this());
    return std::make_shared<ov::npuw::WhisperInferRequest>(this_sptr);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::LLMCompiledModel::create_embedding_infer_request() {
    auto this_sptr = std::static_pointer_cast<ov::npuw::LLMCompiledModel>(shared_from_this());
    return std::make_shared<ov::npuw::EmbeddingInferRequest>(this_sptr);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::LLMCompiledModel::create_encoder_embedding_infer_request() {
    auto this_sptr = std::static_pointer_cast<ov::npuw::LLMCompiledModel>(shared_from_this());
    return std::make_shared<ov::npuw::EncoderEmbeddingInferRequest>(this_sptr);
}

void ov::npuw::LLMCompiledModel::implement_properties() {
#define BIND(N, T, GETTER)                                                                 \
    {                                                                                      \
        ov::intel_npu::N.name(), {                                                         \
            ov::PropertyMutability::RW, [](const ::intel_npu::Config& config) -> ov::Any { \
                return config.GETTER<::intel_npu::T>();                                    \
            }                                                                              \
        }                                                                                  \
    }

    m_prop_to_opt.insert({BIND(npuw::llm::enabled, NPUW_LLM, get),
                          BIND(npuw::llm::batch_dim, NPUW_LLM_BATCH_DIM, get),
                          BIND(npuw::llm::seq_len_dim, NPUW_LLM_SEQ_LEN_DIM, get),
                          BIND(npuw::llm::max_prompt_len, NPUW_LLM_MAX_PROMPT_LEN, get),
                          BIND(npuw::llm::min_response_len, NPUW_LLM_MIN_RESPONSE_LEN, get),
                          BIND(npuw::llm::optimize_v_tensors, NPUW_LLM_OPTIMIZE_V_TENSORS, get),
                          BIND(npuw::llm::optimize_lincache_layout, NPUW_LLM_OPTIMIZE_LINCACHE_LAYOUT, get),
                          BIND(npuw::llm::optimize_fp8, NPUW_LLM_OPTIMIZE_FP8, get),
                          BIND(npuw::llm::cache_rope, NPUW_LLM_CACHE_ROPE, get),
                          BIND(npuw::llm::enable_block_based_kv_cache, NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE, get),
                          BIND(npuw::llm::enable_swa_kv_cache_shrink, NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK, get),
                          BIND(npuw::llm::enable_continuous_prefill, NPUW_LLM_ENABLE_CONTINUOUS_PREFILL, get),
                          BIND(npuw::llm::prefill_moe_hint, NPUW_LLM_PREFILL_MOE_HINT, get),
                          BIND(npuw::llm::generate_moe_hint, NPUW_LLM_GENERATE_MOE_HINT, get),
                          BIND(npuw::llm::generate_pyramid, NPUW_LLM_GENERATE_PYRAMID, get),
                          BIND(npuw::llm::prefill_chunk_size, NPUW_LLM_PREFILL_CHUNK_SIZE, get),
                          BIND(npuw::llm::prefill_hint, NPUW_LLM_PREFILL_HINT, getString),
                          BIND(npuw::llm::generate_hint, NPUW_LLM_GENERATE_HINT, getString),
                          BIND(npuw::llm::prefill_attn_hint, NPUW_LLM_PREFILL_ATTENTION_HINT, getString),
                          BIND(npuw::llm::generate_attn_hint, NPUW_LLM_GENERATE_ATTENTION_HINT, getString),
                          BIND(npuw::llm::shared_lm_head, NPUW_LLM_SHARED_HEAD, get),
                          BIND(npuw::llm::propagate_slice_up, NPUW_LLM_PROPAGATE_SLICE_UP, get),
                          BIND(npuw::llm::kv_cache_compression, NPUW_LLM_KV_CACHE_COMPRESSION, get),
                          BIND(npuw::whisper::enabled, NPUW_WHISPER, get),
                          BIND(npuw::whisper::whisper_eos_token, NPUW_WHISPER_EOS_TOKEN, get),
                          BIND(npuw::whisper::whisper_decompose_sdpa, NPUW_WHISPER_DECOMPOSE_SDPA, get),
                          BIND(npuw::eagle::enabled, NPUW_EAGLE, get),
                          BIND(npuw::text_embed::enabled, NPUW_TEXT_EMBED, get),
                          BIND(npuw::text_rerank::enabled, NPUW_TEXT_RERANK, get)});
#undef BIND
}

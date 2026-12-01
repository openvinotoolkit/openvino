// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gqa_compiled_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#include <typeinfo>
#include <unordered_set>
#include <utility>
#include <variant>

#include "infer_request_utils.hpp"
#include "intel_npu/config/npuw.hpp"
#include "logging.hpp"
#include "npuw_transformations/collapse_unqdq.hpp"
#include "npuw_transformations/conv_to_matmul.hpp"
#include "npuw_transformations/drop_zp_subtract.hpp"
#include "npuw_transformations/fold_scalar_dq.hpp"
#include "npuw_transformations/reshape_to_static_gqa.hpp"
#include "npuw_transformations/untangle_dq_scale.hpp"
#include "openvino/core/descriptor/tensor.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "orc.hpp"
#include "orc/schema_npuw.hpp"
#include "serialization.hpp"
#include "util.hpp"

namespace {

// Reads an NPUW option from a raw properties AnyMap, falling back to its default.
template <typename T>
auto cfg_get(const ov::AnyMap& properties) -> typename T::ValueType {
    const auto& opt_name = std::string(T::key());
    if (properties.count(opt_name)) {
        return properties.at(opt_name).as<typename T::ValueType>();
    }
    return T::defaultValue();
}

// Enables "[GQA-TRACE]" diagnostic logging via OPENVINO_NPUW_GQA_LOG=1 (developer builds only).
bool gqa_trace_enabled() {
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    static const bool enabled = [] {
        const char* value = std::getenv("OPENVINO_NPUW_GQA_LOG");
        return value != nullptr && std::string(value) == "1";
    }();
    return enabled;
#else
    return false;
#endif
}

// Strictly parses env var `env_name` as a positive integer; throws on malformed values.
std::optional<size_t> parse_positive_size_env_var(const char* env_name) {
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    const char* raw = std::getenv(env_name);
    if (raw == nullptr) {
        return std::nullopt;
    }
    const std::string str(raw);
    auto parsed = ov::npuw::util::parse_positive_int_env_var(str);
    if (!parsed) {
        OPENVINO_THROW(env_name, " must be a positive integer, got: '", str, "'");
    }
    return static_cast<size_t>(*parsed);
#else
    (void)env_name;
    return std::nullopt;
#endif
}

// OPENVINO_NPUW_GQA_CTX_LEN env override for the static KV-cache reshape target; takes
// priority over NPUW_LLM_MAX_CONTEXT_LEN.
std::optional<size_t> gqa_ctx_len_env_override() {
    static const std::optional<size_t> value = parse_positive_size_env_var("OPENVINO_NPUW_GQA_CTX_LEN");
    return value;
}

// OPENVINO_NPUW_GQA_SLIDING_LEN env override: best-effort default sliding-window capacity
// when a layer has no rt_info/op-attribute signal. Lower priority than NPUW_LLM_SWA_LEN.
std::optional<size_t> gqa_default_sliding_window_len_env_override() {
    static const std::optional<size_t> value = parse_positive_size_env_var("OPENVINO_NPUW_GQA_SLIDING_LEN");
    return value;
}

// Resolves the sliding-window fallback capacity: NPUW_LLM_SWA_LEN property (if set), else
// the env override, else nullopt. Never overrides rt_info or the op's own attribute.
std::optional<size_t> resolve_default_sliding_window_size(const ov::AnyMap& properties) {
    const uint32_t configured = cfg_get<::intel_npu::NPUW_LLM_SWA_LEN>(properties);
    if (configured != 0) {
        return static_cast<size_t>(configured);
    }
    return gqa_default_sliding_window_len_env_override();
}

// OPENVINO_NPUW_GQA_SLIDING_HEADROOM env override: extra sliding-window capacity in tokens.
// Lower priority than NPUW_LLM_SWA_HEADROOM.
std::optional<size_t> gqa_sliding_window_headroom_env_override() {
    static const std::optional<size_t> value = parse_positive_size_env_var("OPENVINO_NPUW_GQA_SLIDING_HEADROOM");
    return value;
}

// Resolves the sliding-window headroom: NPUW_LLM_SWA_HEADROOM property (if set), else
// the env override, else nullopt.
std::optional<size_t> resolve_sliding_window_headroom(const ov::AnyMap& properties) {
    const auto key = std::string(::intel_npu::NPUW_LLM_SWA_HEADROOM::key());
    if (properties.count(key)) {
        return properties.at(key).as<uint32_t>();
    }
    return gqa_sliding_window_headroom_env_override();
}

void merge_config_with(ov::AnyMap& lhs, const ov::AnyMap& rhs) {
    for (const auto& [key, value] : rhs) {
        if (auto it = lhs.find(key); it != lhs.end()) {
            it->second = value;
        } else {
            lhs.emplace(key, value);
        }
    }
}

enum class GQAModelStage {
    UNKNOWN,
    PREFILL,
    GENERATE,
};

// V2 models ship weights as 2-bit group-quantized (u2) Parameters, unlike V0/V1's u4/u8.
bool has_2bit_group_quantized_weights(const std::shared_ptr<const ov::Model>& model) {
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_element_type() == ov::element::u2) {
            return true;
        }
    }
    return false;
}

std::pair<ov::AnyMap, GQAModelStage> with_gqa_defaults(const std::shared_ptr<ov::Model>& model,
                                                       const ov::AnyMap& properties,
                                                       ov::npuw::GQACompiledModel::Case gqa_case) {
    const auto detect_gqa_model_stage = [&]() {
        // The activation tensor ("input_hidden_states") is what the embedding
        // model stage feeds into the transformer.  For the generate (iter) model
        // the seq dim is specialized to 1 via a free-dim override; for the
        // prefill (ctx) model the seq dim is either >1 or left dynamic (the
        // context length varies at runtime).  KV-cache slicing has no effect on
        // this input at all.
        for (const auto& parameter : model->get_parameters()) {
            const auto& name = parameter->get_friendly_name();
            if (name != "input_hidden_states" && name != "input_ids") {
                continue;
            }

            const auto& partial_shape = parameter->get_partial_shape();
            if (partial_shape.rank().is_dynamic() || partial_shape.rank().get_length() < 2) {
                continue;
            }

            const auto& token_dim = partial_shape[1];

            // Dynamic seq dim → prefill model with variable context length.
            if (token_dim.is_dynamic()) {
                return GQAModelStage::PREFILL;
            }

            const auto token_count = token_dim.get_length();
            if (token_count == 1) {
                return GQAModelStage::GENERATE;
            }
            return GQAModelStage::PREFILL;
        }
        return GQAModelStage::UNKNOWN;
    };

    const auto get_model_max_seq_length = [&]() {
        std::size_t max_seq_length = 0;
        for (const auto& res : model->get_parameters()) {
            if (res->get_friendly_name().find("past_keys_") == std::string::npos) {
                continue;
            }

            const auto& past_keys_shape = res->get_output_partial_shape(0);
            if (past_keys_shape.rank().is_static() && past_keys_shape.size() > 2) {
                const auto& seq_dim = past_keys_shape[2];
                if (seq_dim.is_static()) {
                    max_seq_length = static_cast<std::size_t>(seq_dim.get_length());
                    break;
                }
            }
            break;
        }

        return max_seq_length;
    };

    const auto has_transposed_value_tensors = [&]() {
        ov::PartialShape past_keys_shape;
        ov::PartialShape past_values_shape;

        for (const auto& parameter : model->get_parameters()) {
            const auto& name = parameter->get_friendly_name();
            if (name.find("past_keys_") != std::string::npos) {
                past_keys_shape = parameter->get_partial_shape();
            } else if (name.find("past_values_") != std::string::npos) {
                past_values_shape = parameter->get_partial_shape();
            }
        }

        if (past_keys_shape.rank().is_static() && past_values_shape.rank().is_static() && past_keys_shape.size() >= 4 &&
            past_values_shape.size() >= 4) {
            const auto& key_seq_dim = past_keys_shape[2];
            const auto& key_dim = past_keys_shape[3];
            const auto& value_seq_dim = past_values_shape[2];
            const auto& value_dim = past_values_shape[3];

            if (key_seq_dim.is_static() && key_dim.is_static() && value_seq_dim.is_static() && value_dim.is_static()) {
                return (value_seq_dim.get_length() == key_dim.get_length() &&
                        value_dim.get_length() == key_seq_dim.get_length());
            }
        }

        return false;
    };

    // V0/V1 are pre-assembled GQA graphs that online partitioning would only get in the way
    // of. V2 (2-bit group-quantized weights) still benefits from online partitioning: its
    // prefill stage switches to the REP (repeated-block) pipeline below, and both stages
    // compile their partitioned blocks in parallel via NPUW_PARALLEL_COMPILE; V0/V1 don't
    // use online partitioning at all, so that option would have no effect for them.
    const bool is_v2 = gqa_case == ov::npuw::GQACompiledModel::Case::V2;
    ov::AnyMap config = {{std::string(::intel_npu::COMPILER_DYNAMIC_QUANTIZATION::key()), "YES"},
                         {std::string(::intel_npu::NPUW_DEVICES::key()), "NPU"},
                         {ov::cache_mode.name(), ov::CacheMode::OPTIMIZE_SPEED},
                         {std::string(::intel_npu::NPUW_UNQDQ::key()), "YES"},
                         {std::string(::intel_npu::COMPILATION_MODE_PARAMS::key()), "optimization-level=3"}};
    if (!is_v2) {
        config.emplace(std::string(::intel_npu::NPUW_ONLINE_PIPELINE::key()), "NONE");
    } else {
        config.emplace(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key()), "YES");
    }

    const auto stage = detect_gqa_model_stage();
    if (stage == GQAModelStage::PREFILL) {
        merge_config_with(config,
                          {{std::string(::intel_npu::NPUW_FOLD::key()), "YES"},
                           {std::string(::intel_npu::NPUW_FOLD_ONLY::key()), "attn"},
                           {std::string(::intel_npu::NPUW_ONLINE_ISOLATE::key()), "ATTN"},
                           {std::string(::intel_npu::NPUW_ONLINE_KEEP_BLOCKS_TAGGED::key()), "attn"},
                           {std::string(::intel_npu::NPUW_ATTN::key()), "STATIC"}});
        if (is_v2) {
            merge_config_with(config, {{std::string(::intel_npu::NPUW_ONLINE_PIPELINE::key()), "REP"}});
        }
        LOG_INFO("Detected prefill-style GQA model; applying FOLD with ATTN isolation");
    } else if (stage == GQAModelStage::GENERATE) {
        merge_config_with(config,
                          {{std::string(::intel_npu::NPUW_FOLD::key()), "YES"},
                           {std::string(::intel_npu::NPUW_FOLD_ONLY::key()), "attn"},
                           {std::string(::intel_npu::NPUW_FUNCALL_ASYNC::key()), "YES"},
                           {std::string(::intel_npu::NPUW_UNFOLD_IREQS::key()), "YES"}});

        // WA: Disable NPUW_UNFOLD_IREQS with long sequence lengths and not transposed value tensors.
        const auto max_seq_length = get_model_max_seq_length();
        const auto transposed_value_tensors = has_transposed_value_tensors();
        if (max_seq_length > 8192 && !transposed_value_tensors) {
            merge_config_with(config, {{std::string(::intel_npu::NPUW_UNFOLD_IREQS::key()), "NO"}});
            LOG_INFO("Detected generate-style GQA model with max sequence length "
                     << max_seq_length << " and transposed value tensors=" << transposed_value_tensors
                     << "; disabling NPUW_UNFOLD_IREQS");
        }
        LOG_INFO("Detected generate-style GQA model; applying FOLD with async funcall");
    } else {
        LOG_INFO("GQA model stage unknown; FOLD disabled");
    }
    merge_config_with(config, properties);
    // LLM-only option; the inner CompiledModel only registers ROOT options.
    config.erase(std::string(::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN::key()));
    config.erase(std::string(::intel_npu::NPUW_LLM_SWA_LEN::key()));
    config.erase(std::string(::intel_npu::NPUW_LLM_SWA_HEADROOM::key()));
    return {config, stage};
}

std::string_view gqa_case_name(ov::npuw::GQACompiledModel::Case gqa_case) {
    switch (gqa_case) {
    case ov::npuw::GQACompiledModel::Case::V0:
        return "V0";
    case ov::npuw::GQACompiledModel::Case::V1:
        return "V1";
    case ov::npuw::GQACompiledModel::Case::V2:
        return "V2";
    case ov::npuw::GQACompiledModel::Case::Unknown:
        break;
    }
    return "Unknown";
}

std::function<std::string(const std::string&)> get_encrypt_callback(const ov::AnyMap& properties) {
    if (auto it = properties.find(ov::cache_encryption_callbacks.name()); it != properties.end()) {
        return it->second.as<ov::EncryptionCallbacks>().encrypt;
    }
    return {};
}

}  // namespace

// Prints a "[GQA-TRACE]" line when OPENVINO_NPUW_GQA_LOG=1 is set; no-op otherwise.
// `msg` is a chain of `<<`-streamed expressions. Developer builds only.
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
#    define GQA_TRACE(msg)                                       \
        do {                                                     \
            if (gqa_trace_enabled()) {                           \
                std::cout << "[GQA-TRACE] " << msg << std::endl; \
            }                                                    \
        } while (0)
#else
#    define GQA_TRACE(msg)
#endif

ov::npuw::GQACompiledModel::PreparedState ov::npuw::GQACompiledModel::prepare(const std::shared_ptr<ov::Model>& model,
                                                                              const ov::AnyMap& properties) {
    const auto gqa_case = identify_case(model);
    LOG_INFO("Detected GQA model version: " << gqa_case_name(gqa_case));
    auto [prepared_properties, stage] = with_gqa_defaults(model, properties, gqa_case);

    static std::atomic<std::size_t> mcount{0u};

    model->set_friendly_name(model->get_friendly_name() + "_gqa_" +
                             (stage == GQAModelStage::PREFILL    ? "prefill"
                              : stage == GQAModelStage::GENERATE ? "generate"
                                                                 : "unknown") +
                             std::to_string(mcount++));

    // Untangle shared scale constants so every DequantizeLinear Multiply
    // gets its own copy.  Some exporters reuse a single scale node across
    // multiple layers; NPUW's FOLD pass requires per-instance scalars.
    ov::npuw::UntangleDQScale untangle_dq_scale;
    untangle_dq_scale.run_on_model(model);
    // Fold single-element all-Constant DQ chains into one Constant.
    ov::npuw::FoldScalarDQ fold_scalar_dq;
    fold_scalar_dq.run_on_model(model);
    // Drop all-zero zero-point Subtract nodes so ConvToMatMul sees a clean
    // Convert(Parameter) → Multiply(scale) weight chain.
    ov::npuw::DropZPSubtract drop_zp_subtract;
    drop_zp_subtract.run_on_model(model);
    // Rewrite 1x1 Convolutions with compressed (Parameter-sourced) weights as
    // MatMul + scale Multiply, keeping the Parameter shapes intact.
    ov::npuw::ConvToMatMul conv_to_matmul;
    conv_to_matmul.run_on_model(model);
    // Collapse FakeQuantize-based QDQ chains when requested.
    if (prepared_properties.at(std::string(::intel_npu::NPUW_UNQDQ::key())).as<bool>()) {
        ov::npuw::RescaleFP16OverflowQDQ rescale_fp16_overflow;
        rescale_fp16_overflow.run_on_model(model);
        ov::npuw::CollapseUNQDQ collapse_unqdq;
        collapse_unqdq.run_on_model(model);
    }

    // Reshape kv-cache to static, if any
    std::shared_ptr<ov::Model> compiled_model = model;
    std::unordered_map<std::string, size_t> dynamic_kv_cache_axes;
    uint32_t effective_max_context_len = cfg_get<::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN>(properties);
    uint32_t effective_sliding_window_size = 0;
    uint32_t effective_sliding_window_headroom = 0;
    if (has_dynamic_max_seq_len(model)) {
        const size_t max_seq_len = gqa_ctx_len_env_override().value_or(effective_max_context_len);
        effective_max_context_len = static_cast<uint32_t>(max_seq_len);
        compiled_model = model->clone();
        const auto sliding_window_size = resolve_default_sliding_window_size(properties);
        effective_sliding_window_size = static_cast<uint32_t>(sliding_window_size.value_or(0));
        const auto sliding_window_headroom = resolve_sliding_window_headroom(properties);
        effective_sliding_window_headroom =
            static_cast<uint32_t>(sliding_window_headroom.value_or(::intel_npu::NPUW_LLM_SWA_HEADROOM::defaultValue()));
        // Prefill and generate may share sliding KV buffers, so generate must also fit a prefill chunk.
        ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(max_seq_len, sliding_window_size, sliding_window_headroom);
        reshape_to_static_gqa.run_on_model(compiled_model);
        dynamic_kv_cache_axes = reshape_to_static_gqa.dynamic_kv_cache_axes();
    }

    return {model,
            compiled_model,
            std::move(prepared_properties),
            std::move(dynamic_kv_cache_axes),
            effective_max_context_len,
            effective_sliding_window_size,
            effective_sliding_window_headroom};
}

std::shared_ptr<ov::npuw::ICompiledModel> ov::npuw::GQACompiledModel::make_compiled_model(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    return std::make_shared<ov::npuw::CompiledModel>(model, plugin, properties);
}

namespace {

// Resolves the Parameter feeding the GQA op's TOTAL_SEQUENCE_LENGTH input, used to
// compute an accurate present_key/present_value length at infer() time.
std::optional<std::string> find_total_sequence_length_param_name(const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    constexpr size_t total_seq_len_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa || gqa->get_input_size() <= total_seq_len_idx) {
            continue;
        }
        if (auto param =
                ov::npuw::util::trace_back_to_parameter(gqa->input_value(total_seq_len_idx).get_node_shared_ptr())) {
            return param->get_friendly_name();
        }
    }
    return std::nullopt;
}

// Detects present_key/present_value names (underscore and HF-ONNX dot style). Shared by
// identify_case() and find_dynamic_kv_cache_output_axes() so both agree on a match.
bool is_present_kv_cache_output_name(const std::string& name) {
    return ov::npuw::util::contains_ignore_case(name, "present_key") ||
           ov::npuw::util::contains_ignore_case(name, "present_value") ||
           ov::npuw::util::contains_ignore_case(name, "present.");
}

// True if `gqa` is well-formed enough to count as real GQA evidence. Shared by
// find_valid_gqa_op() and find_all_valid_gqa_ops().
bool is_valid_gqa_op(const ov::op::internal::GroupQueryAttention& gqa) {
    using ov::op::internal::GroupQueryAttentionInputs;
    constexpr size_t mandatory_inputs = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH) + 1;

    const auto num_heads = gqa.get_num_heads();
    const auto kv_num_heads = gqa.get_kv_num_heads();
    if (num_heads <= 0 || kv_num_heads <= 0 || num_heads % kv_num_heads != 0 ||
        gqa.get_input_size() < mandatory_inputs) {
        return false;  // malformed instance, doesn't count as evidence
    }
    if (gqa.get_do_rotary() && gqa.get_input_size() <= static_cast<size_t>(GroupQueryAttentionInputs::SIN_CACHE)) {
        return false;  // rotary requires the cos/sin cache inputs
    }
    return true;
}

std::vector<std::shared_ptr<ov::op::internal::GroupQueryAttention>> find_all_valid_gqa_ops(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttention;
    std::vector<std::shared_ptr<GroupQueryAttention>> result;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (gqa && is_valid_gqa_op(*gqa)) {
            result.push_back(std::move(gqa));
        }
    }
    return result;
}

std::shared_ptr<ov::op::internal::GroupQueryAttention> find_valid_gqa_op(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttention;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (gqa && is_valid_gqa_op(*gqa)) {
            return gqa;
        }
    }
    return nullptr;
}

}  // namespace

bool ov::npuw::GQACompiledModel::supports(const std::shared_ptr<const ov::Model>& model) {
    // identify_case() classifies GQA family regardless of dynamic shapes; this wrapper is
    // only needed when max_seq_len is actually dynamic.
    return identify_case(model) != Case::Unknown && has_dynamic_max_seq_len(model);
}

ov::npuw::GQACompiledModel::Case ov::npuw::GQACompiledModel::identify_case(
    const std::shared_ptr<const ov::Model>& model) {
    auto gqa = find_valid_gqa_op(model);
    if (!gqa) {
        return Case::Unknown;
    }

    // Each matched name must also be forward-reachable to the GQA op (not just same-named).
    const auto* gqa_node = gqa.get();

    // V2 is identified by 2-bit group-quantized (u2) weights, whatever its position signal.
    // Otherwise V1 uses `position_ids` for RoPE and V0 uses `past_seq_len`/`total_seq_len`.
    bool has_activation_input = false;
    bool has_position_ids = false;
    bool has_seq_len_signal = false;
    bool has_past_kv_cache = false;
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (!ov::npuw::util::reaches(parameter.get(), gqa_node)) {
            continue;
        }
        has_activation_input = has_activation_input || (name == "input_hidden_states" || name == "input_ids");
        has_position_ids = has_position_ids || (name == "position_ids");
        has_seq_len_signal = has_seq_len_signal || (name == "past_seq_len") || (name == "total_seq_len");
        has_past_kv_cache = has_past_kv_cache || util::contains_ignore_case(name, "past_key") ||
                            util::contains_ignore_case(name, "past_value");
    }
    if (!has_activation_input || !has_past_kv_cache || (!has_position_ids && !has_seq_len_signal)) {
        return Case::Unknown;
    }

    bool has_present_kv_cache = false;
    for (const auto& result : model->get_results()) {
        const auto& name = result->get_friendly_name();
        if (is_present_kv_cache_output_name(name) && ov::npuw::util::reaches(gqa_node, result.get())) {
            has_present_kv_cache = true;
            break;
        }
    }
    if (!has_present_kv_cache) {
        return Case::Unknown;
    }

    if (has_2bit_group_quantized_weights(model)) {
        return Case::V2;
    }
    return has_position_ids ? Case::V1 : Case::V0;
}

bool ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa) {
            continue;
        }
        for (auto kv_input : {GroupQueryAttentionInputs::PAST_KEY, GroupQueryAttentionInputs::PAST_VALUE}) {
            const auto& shape = gqa->input_value(static_cast<size_t>(kv_input)).get_partial_shape();
            if (auto axis = util::find_single_dynamic_axis(shape);
                axis && util::is_supported_kv_cache_capacity_axis(*axis, shape.size())) {
                return true;
            }
        }
        // Attention bias shares the KV-cache's max_seq_len dim; capacity is the LAST axis.
        if (gqa->get_input_size() > static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)) {
            const auto& bias_shape =
                gqa->input_value(static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)).get_partial_shape();
            if (bias_shape.rank().is_static()) {
                if (auto axis = util::find_single_dynamic_axis(bias_shape); axis && *axis == bias_shape.size() - 1) {
                    return true;
                }
            }
        }
    }
    return false;
}

std::unordered_map<std::string, size_t> ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(
    const std::vector<ov::Output<const ov::Node>>& outer_outputs) {
    std::unordered_map<std::string, size_t> result;
    for (const auto& output : outer_outputs) {
        const auto& full_name = output.get_node()->get_friendly_name();
        // ONNX frontend appends "/sink_port_0" to Result names; match before the first '/'.
        const auto slash_pos = full_name.find('/');
        const auto bare_name = slash_pos == std::string::npos ? full_name : full_name.substr(0, slash_pos);
        if (!is_present_kv_cache_output_name(bare_name)) {
            continue;
        }
        auto axis = util::find_single_dynamic_axis(output.get_partial_shape());
        if (!axis || !util::is_supported_kv_cache_capacity_axis(*axis, output.get_partial_shape().size())) {
            // No resolvable capacity axis; get_tensor() will fall back.
            continue;
        }
        result.emplace(full_name, *axis);
    }
    return result;
}

std::unordered_map<std::string, std::string> ov::npuw::GQACompiledModel::find_present_to_past_param_names(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttentionInputs;
    std::unordered_map<std::string, std::string> result;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        // Output 1/2 are present_key/present_value, matching PAST_KEY/PAST_VALUE inputs.
        static constexpr std::pair<size_t, GroupQueryAttentionInputs> kPresentPastPairs[] = {
            {1, GroupQueryAttentionInputs::PAST_KEY},
            {2, GroupQueryAttentionInputs::PAST_VALUE},
        };
        for (const auto& [output_idx, past_input] : kPresentPastPairs) {
            const auto past_idx = static_cast<size_t>(past_input);
            if (gqa->get_output_size() <= output_idx || gqa->get_input_size() <= past_idx) {
                continue;
            }
            auto past_param = ov::npuw::util::trace_back_to_parameter(gqa->input_value(past_idx).get_node_shared_ptr());
            auto present_result = ov::npuw::util::trace_forward_to_result(gqa->output(output_idx));
            if (!past_param || !present_result) {
                continue;
            }
            result.emplace(present_result->get_friendly_name(), past_param->get_friendly_name());
        }
    }
    return result;
}

ov::npuw::GQACompiledModel::GQACompiledModel(const std::shared_ptr<ov::Model>& model,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             const ov::AnyMap& properties,
                                             CompiledModelFactory factory)
    : GQACompiledModel(prepare(model, properties), plugin, std::move(factory)) {}

ov::npuw::GQACompiledModel::GQACompiledModel(PreparedState prepared,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             CompiledModelFactory factory)
    : ov::npuw::ICompiledModel(prepared.model, plugin),
      m_inner_compiled_model(factory(prepared.compiled_model, plugin, prepared.properties)),
      m_outer_model(prepared.model),
      m_dynamic_kv_cache_axes(std::move(prepared.dynamic_kv_cache_axes)),
      m_effective_max_context_len(prepared.effective_max_context_len),
      m_effective_sliding_window_length(prepared.effective_sliding_window_length),
      m_effective_sliding_window_headroom(prepared.effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
    m_dynamic_kv_cache_output_axes = find_dynamic_kv_cache_output_axes(outputs());
    m_total_seq_len_param_name = find_total_sequence_length_param_name(m_outer_model);
    m_present_to_past_param_names = find_present_to_past_param_names(m_outer_model);
}

// Used by import_model() to wrap a deserialized inner compiled model with the rebuilt
// outer model, so a cache hit produces a fully functional GQACompiledModel.
ov::npuw::GQACompiledModel::GQACompiledModel(const std::shared_ptr<ov::Model>& outer_model,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             std::shared_ptr<ov::npuw::ICompiledModel> inner_compiled_model,
                                             std::unordered_map<std::string, size_t> dynamic_kv_cache_axes,
                                             uint32_t effective_max_context_len,
                                             uint32_t effective_sliding_window_length,
                                             uint32_t effective_sliding_window_headroom,
                                             std::optional<std::string> total_seq_len_param_name,
                                             std::unordered_map<std::string, std::string> present_to_past_param_names)
    : ov::npuw::ICompiledModel(outer_model, plugin),
      m_inner_compiled_model(std::move(inner_compiled_model)),
      m_outer_model(outer_model),
      m_dynamic_kv_cache_axes(std::move(dynamic_kv_cache_axes)),
      m_effective_max_context_len(effective_max_context_len),
      m_effective_sliding_window_length(effective_sliding_window_length),
      m_effective_sliding_window_headroom(effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
    m_dynamic_kv_cache_output_axes = find_dynamic_kv_cache_output_axes(outputs());
    // NOT re-derived via find_total_sequence_length_param_name()/find_present_to_past_param_names()
    // here: outer_model on this (import) path is a dummy carcass with no real GQA ops, so
    // those graph-walking helpers would silently find nothing. Use what was serialized
    // from the original compile, where the real model was available.
    m_total_seq_len_param_name = std::move(total_seq_len_param_name);
    m_present_to_past_param_names = std::move(present_to_past_param_names);
}

// Hand-rolled port serialization instead of ov::pass::Serialize: the IR writer recomputes
// a Result's shape/type from its input node, which would collapse our dummy-placeholder
// carcass Results down to the placeholder's shape.
void ov::npuw::GQACompiledModel::write_port_list(ov::npuw::orc::Stream& stream,
                                                 const std::vector<ov::Output<const ov::Node>>& ports) {
    NPUW_ASSERT(stream.output());
    uint64_t ports_size = static_cast<uint64_t>(ports.size());
    stream & ports_size;
    for (const auto& port : ports) {
        stream & port.get_node()->get_friendly_name();
        stream & port.get_element_type().to_string();
        stream & port.get_partial_shape().to_string();
        // Preserve tensor names too: ORT/OVEP match ports by these, not friendly names.
        stream & port.get_names();
    }
}

ov::ParameterVector ov::npuw::GQACompiledModel::read_input_port_list(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.input());
    uint64_t count = 0;
    stream & count;
    // Guard against a corrupted blob surfacing as an opaque bad_alloc instead of a clear error.
    OPENVINO_ASSERT(count <= 1024, "GQACompiledModel: implausible outer input port count (", count, ") on import");
    ov::ParameterVector params;
    params.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        std::string name, elem_type_str, shape_str;
        std::unordered_set<std::string> tensor_names;
        stream & name;
        stream & elem_type_str;
        stream & shape_str;
        stream & tensor_names;
        auto param =
            std::make_shared<ov::op::v0::Parameter>(ov::element::Type(elem_type_str), ov::PartialShape(shape_str));
        param->set_friendly_name(name);
        param->output(0).get_tensor().set_names(tensor_names);
        params.push_back(param);
    }
    return params;
}

ov::NodeVector ov::npuw::GQACompiledModel::read_output_port_list(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.input());
    uint64_t count = 0;
    stream & count;
    OPENVINO_ASSERT(count <= 1024, "GQACompiledModel: implausible outer output port count (", count, ") on import");
    ov::NodeVector results;
    results.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        std::string name, elem_type_str, shape_str;
        std::unordered_set<std::string> tensor_names;
        stream & name;
        stream & elem_type_str;
        stream & shape_str;
        stream & tensor_names;
        const auto elem_type = ov::element::Type(elem_type_str);
        // A dummy Constant source, purely so Result has something to wrap -- its own
        // reported type/shape is overridden right below via a fresh descriptor::Tensor,
        // matching the pattern used by ov::npuw::orc::serialize(shared_ptr<Node>&).
        auto dummy_source = std::make_shared<ov::op::v0::Constant>(elem_type, ov::Shape{1});
        auto result = std::make_shared<ov::op::v0::Result>(dummy_source);
        result->output(0).set_tensor_ptr(
            std::make_shared<ov::descriptor::Tensor>(elem_type, ov::PartialShape(shape_str), tensor_names));
        result->set_friendly_name(name);
        results.push_back(result);
    }
    return results;
}

void ov::npuw::GQACompiledModel::export_model(std::ostream& stream) const {
    LOG_INFO("Exporting GQACompiledModel...");
    LOG_BLOCK();

    auto npu_compiled_model = std::dynamic_pointer_cast<ov::npuw::CompiledModel>(m_inner_compiled_model);
    NPUW_ASSERT(npu_compiled_model &&
                "GQACompiledModel: Currently, ov::npuw::CompiledModel is the only allowed inner compiled model type");

    GQA_TRACE("GQACompiledModel::export_model() begin, m_dynamic_kv_cache_axes has " << m_dynamic_kv_cache_axes.size()
                                                                                     << " entries:");
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    for (const auto& [name, axis] : m_dynamic_kv_cache_axes) {
        GQA_TRACE("    '" << name << "' -> axis " << axis);
    }
#endif

    // Preserve the outer-facing ports and axis map so import_model() can rebuild an
    // equivalent GQACompiledModel, not just the bare inner CompiledModel.
    auto outer_inputs = inputs();
    auto outer_outputs = outputs();
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    ov::npuw::orc::with_section(stream, kOrcType, kOrcVersion, 0u, [&] {
        ov::npuw::orc::with_leaf_section(stream, ov::npuw::orc::META_SECTION_TYPE, 0u, [&] {
            auto meta_stream = ov::npuw::orc::Stream::writer(stream);
            GQACompiledModel::write_port_list(meta_stream, outer_inputs);
            GQACompiledModel::write_port_list(meta_stream, outer_outputs);
            meta_stream & m_dynamic_kv_cache_axes;
            meta_stream & m_effective_max_context_len;
            meta_stream & m_effective_sliding_window_length;
            meta_stream & m_effective_sliding_window_headroom;
            // Written here (from the real model, available at this point) rather than
            // re-derived by import_model() from its dummy carcass outer_model, which has no
            // actual GroupQueryAttention ops for the graph-walking find_*() helpers to find.
            meta_stream & m_total_seq_len_param_name;
            meta_stream & m_present_to_past_param_names;
            GQA_TRACE("GQACompiledModel::export_model() -> wrote "
                      << outer_inputs.size() << " outer inputs, " << outer_outputs.size() << " outer outputs, "
                      << m_dynamic_kv_cache_axes.size()
                      << " dynamic-axis entries, effective_max_context_len=" << m_effective_max_context_len
                      << ", effective_sliding_window_length=" << m_effective_sliding_window_length
                      << ", effective_sliding_window_headroom=" << m_effective_sliding_window_headroom
                      << ", total_seq_len_param_name=" << m_total_seq_len_param_name.value_or("<none>")
                      << ", present_to_past_param_names has " << m_present_to_past_param_names.size() << " entries"
                      << "; delegating to inner m_inner_compiled_model->serialize_orc_container()");
        });
        npu_compiled_model->serialize_orc_container(stream,
                                                    /* include_weights_bank = */ true,
                                                    get_encrypt_callback(npu_compiled_model->non_npuw_props()));
    });
    LOG_INFO("Done");
    GQA_TRACE("GQACompiledModel::export_model() done");
}

std::shared_ptr<ov::npuw::ICompiledModel> ov::npuw::GQACompiledModel::import_model(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    LOG_INFO("Deserializing GQACompiledModel...");
    LOG_BLOCK();
    GQA_TRACE("GQACompiledModel::import_model() begin");

    const auto header = orc::read_file_header(stream);
    OPENVINO_ASSERT(header.schema_uuid == orc::schema_npuw::NPUW_ORC_GQA_SCHEMA,
                    "Unsupported ORC schema for NPUW GQACompiledModel");

    orc::ScopedReadSection root(stream);
    OPENVINO_ASSERT(root.remaining() <= ov::npuw::orc::Stream::reader(stream).remaining(),
                    "GQA root section claims ",
                    root.remaining(),
                    " which exceeds the stream size");
    OPENVINO_ASSERT(root.header().type == kOrcType, "Not a GQA ORC blob");
    OPENVINO_ASSERT(root.header().version <= kOrcVersion,
                    "GQA blob was produced by a newer NPUW (section version ",
                    root.header().version,
                    "; this build supports up to ",
                    kOrcVersion,
                    ")");
    OPENVINO_ASSERT(!orc::has_flag(root.header().flags, orc::SectionFlag::LEAF),
                    "Unsupported ORC NPUW GQA root section");
    OPENVINO_ASSERT(!root.done(), "Unexpected end of GQA section: empty GQA root section (missing META)");

    // Rebuild the outer-facing model (dynamic axes restored) exactly as before export.
    ov::ParameterVector outer_parameters;
    ov::NodeVector outer_results;
    std::unordered_map<std::string, size_t> dynamic_kv_cache_axes;
    uint32_t effective_max_context_len = 0;
    uint32_t effective_sliding_window_length = 0;
    uint32_t effective_sliding_window_headroom = 0;
    std::optional<std::string> total_seq_len_param_name;
    std::unordered_map<std::string, std::string> present_to_past_param_names;

    auto read_meta_fields = [&](const std::string& meta_blob) {
        auto meta_stream = ov::npuw::orc::Stream::memory_reader(meta_blob.data(), meta_blob.size());
        outer_parameters = GQACompiledModel::read_input_port_list(meta_stream);
        outer_results = GQACompiledModel::read_output_port_list(meta_stream);
        meta_stream & dynamic_kv_cache_axes;
        meta_stream & effective_max_context_len;
        meta_stream & effective_sliding_window_length;
        meta_stream & effective_sliding_window_headroom;
        meta_stream & total_seq_len_param_name;
        meta_stream & present_to_past_param_names;
        OPENVINO_ASSERT(meta_stream.remaining() == 0, "Unexpected remaining bytes of GQACompiledModel's META section");
    };
    ov::npuw::orc::ScopedReadSection meta(stream);
    OPENVINO_ASSERT(meta.remaining() <= root.remaining(), "GQA META section exceeds GQA root section");
    if (meta.header().type != ov::npuw::orc::META_SECTION_TYPE ||
        !ov::npuw::orc::has_flag(meta.header().flags, ov::npuw::orc::SectionFlag::LEAF)) {
        OPENVINO_THROW("Expected ORC NPUW metadata section, got type ", meta.header().type);
    }
    auto meta_blob = meta.read_remaining_blob();
    read_meta_fields(meta_blob);
    meta.expect_end();
    OPENVINO_ASSERT(!root.done(), "Unexpected end of GQA section: missing inner CompiledModel section after META");

    GQA_TRACE("    read " << outer_parameters.size() << " outer parameters, " << outer_results.size()
                          << " outer results, " << dynamic_kv_cache_axes.size() << " dynamic-axis entries:");
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    for (const auto& [name, axis] : dynamic_kv_cache_axes) {
        GQA_TRACE("        '" << name << "' -> axis " << axis);
    }
#endif

    auto outer_model =
        std::make_shared<ov::Model>(ov::as_output_vector(outer_results), outer_parameters, "gqa_outer_model");

    // Next child of the GQA root: the inner CompiledModel ORC container section (no file header).
    auto inner_compiled_model = ov::npuw::CompiledModel::deserialize_orc_container(stream,
                                                                                   plugin,
                                                                                   properties,
                                                                                   /* require_weights_bank = */ true,
                                                                                   /* decrypt = */ {});
    root.expect_end();

    GQA_TRACE("    inner CompiledModel imported @ "
              << inner_compiled_model.get()
              << "; wrapping it back into a GQACompiledModel so dynamic KV-cache/attention-bias reshape "
                 "survives the cache hit");

    return std::shared_ptr<GQACompiledModel>(new GQACompiledModel(outer_model,
                                                                  plugin,
                                                                  std::move(inner_compiled_model),
                                                                  std::move(dynamic_kv_cache_axes),
                                                                  effective_max_context_len,
                                                                  effective_sliding_window_length,
                                                                  effective_sliding_window_headroom,
                                                                  std::move(total_seq_len_param_name),
                                                                  std::move(present_to_past_param_names)));
}

std::shared_ptr<const ov::Model> ov::npuw::GQACompiledModel::get_runtime_model() const {
    return m_outer_model;
}

void ov::npuw::GQACompiledModel::set_property(const ov::AnyMap& properties) {
    m_inner_compiled_model->set_property(properties);
}

ov::Any ov::npuw::GQACompiledModel::get_property(const std::string& name) const {
    // NPUW_LLM_MAX_CONTEXT_LEN/NPUW_LLM_SWA_LEN/NPUW_LLM_SWA_HEADROOM are stripped from the inner model's
    // properties (ROOT-only options); answer them directly from the effective values
    // actually used.
    if (name == std::string(::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN::key())) {
        return m_effective_max_context_len;
    }
    if (name == std::string(::intel_npu::NPUW_LLM_SWA_LEN::key())) {
        return m_effective_sliding_window_length;
    }
    if (name == std::string(::intel_npu::NPUW_LLM_SWA_HEADROOM::key())) {
        return m_effective_sliding_window_headroom;
    }
    return m_inner_compiled_model->get_property(name);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::GQACompiledModel::create_sync_infer_request() const {
    GQA_TRACE("GQACompiledModel::create_sync_infer_request() called");
    auto self = std::static_pointer_cast<const GQACompiledModel>(shared_from_this());
    auto request = std::make_shared<ov::npuw::GQAInferRequest>(std::move(self));
    GQA_TRACE("GQACompiledModel::create_sync_infer_request() -> GQAInferRequest created @ " << request.get());
    return request;
}

ov::npuw::GQAInferRequest::GQAInferRequest(std::shared_ptr<const GQACompiledModel> compiled_model)
    : ov::ISyncInferRequest(compiled_model),
      m_compiled_model(std::move(compiled_model)) {
    GQA_TRACE("GQAInferRequest::GQAInferRequest() ctor, dynamic-axis map has "
              << m_compiled_model->m_dynamic_kv_cache_axes.size() << " entries");
}

void ov::npuw::GQAInferRequest::ensure_inner_request_locked() const {
    if (m_inner_request == nullptr) {
        m_inner_request = m_compiled_model->m_inner_compiled_model->create_infer_request();
        OPENVINO_ASSERT(m_inner_request != nullptr, "GQA infer request requires a valid inner request");
        [[maybe_unused]] const auto& inner_model = m_compiled_model->m_inner_compiled_model;
        GQA_TRACE("ensure_inner_request_locked(): created inner infer request @ "
                  << m_inner_request.get() << ", inner model has " << inner_model->inputs().size() << " inputs, "
                  << inner_model->outputs().size() << " outputs");
        init_dynamic_ports_locked();
    }
}

// Resolves every dynamic-axis port once: outer and inner ports correspond by index.
void ov::npuw::GQAInferRequest::init_dynamic_ports_locked() const {
    const auto& outer_inputs = m_compiled_model->inputs();
    const auto& inner_inputs = m_inner_request->get_compiled_model()->inputs();
    const auto& input_axes = m_compiled_model->m_dynamic_kv_cache_axes;
    const auto& total_seq_len_param_name = m_compiled_model->m_total_seq_len_param_name;
    for (size_t i = 0; i < outer_inputs.size(); ++i) {
        const auto& name = outer_inputs[i].get_node()->get_friendly_name();
        const bool is_total_seq_len = total_seq_len_param_name && name == *total_seq_len_param_name;
        const auto axis_it = input_axes.find(name);
        if (!is_total_seq_len && axis_it == input_axes.end()) {
            continue;
        }
        OPENVINO_ASSERT(i < inner_inputs.size(), "Input port index is out of range in inner infer request");
        if (is_total_seq_len && !m_total_seq_len_inner_port) {
            m_total_seq_len_inner_port = inner_inputs[i];
        }
        if (axis_it != input_axes.end()) {
            DynamicInput input;
            input.inner_port = inner_inputs[i];
            input.axis = axis_it->second;
            input.static_shape = inner_inputs[i].get_shape();
            m_dynamic_inputs.emplace(name, std::move(input));
        }
    }

    const auto& outer_outputs = m_compiled_model->outputs();
    const auto& inner_outputs = m_inner_request->get_compiled_model()->outputs();
    const auto& output_axes = m_compiled_model->m_dynamic_kv_cache_output_axes;
    const auto& present_to_past = m_compiled_model->m_present_to_past_param_names;
    for (size_t i = 0; i < outer_outputs.size(); ++i) {
        const auto& name = outer_outputs[i].get_node()->get_friendly_name();
        const auto axis_it = output_axes.find(name);
        if (axis_it == output_axes.end()) {
            continue;
        }
        OPENVINO_ASSERT(i < inner_outputs.size(), "Output port index is out of range in inner infer request");
        PresentOutput output;
        output.inner_port = inner_outputs[i];
        output.axis = axis_it->second;
        output.static_shape = inner_outputs[i].get_shape();
        // Present->past mapping comes from the GQA op's own graph connections, not string
        // rewriting (breaks for dot-style naming).
        if (const auto past_name_it = present_to_past.find(name); past_name_it != present_to_past.end()) {
            if (const auto past_it = m_dynamic_inputs.find(past_name_it->second); past_it != m_dynamic_inputs.end()) {
                output.past = &past_it->second;
            }
        }
        m_present_outputs.emplace(name, std::move(output));
    }
}

// FIXME: Online search every time; a static mapping could be built once.
const ov::Output<const ov::Node>& ov::npuw::GQAInferRequest::map_port_locked(
    const ov::Output<const ov::Node>& port) const {
    ensure_inner_request_locked();

    const auto& outer_inputs = m_compiled_model->inputs();
    const auto& inner_inputs = m_inner_request->get_compiled_model()->inputs();
    for (size_t i = 0; i < outer_inputs.size(); ++i) {
        if (outer_inputs[i] == port) {
            OPENVINO_ASSERT(i < inner_inputs.size(), "Input port index is out of range in inner infer request");
            return inner_inputs[i];
        }
    }

    const auto& outer_outputs = m_compiled_model->outputs();
    const auto& inner_outputs = m_inner_request->get_compiled_model()->outputs();
    for (size_t i = 0; i < outer_outputs.size(); ++i) {
        if (outer_outputs[i] == port) {
            OPENVINO_ASSERT(i < inner_outputs.size(), "Output port index is out of range in inner infer request");
            return inner_outputs[i];
        }
    }

    OPENVINO_THROW("Unknown GQA infer request port: ", port.get_any_name());
}

// Diagnostic-only: dumps every known sequence-length-style input right before infer().
// Names are probed since exporters name/omit them differently.
void ov::npuw::GQAInferRequest::trace_sequence_length_inputs_locked() const {
    if (!gqa_trace_enabled()) {
        return;
    }
    static constexpr std::array<const char*, 3> kCandidateNames{"seqlens_k", "past_seq_len", "total_seq_len"};
    const auto& outer_inputs = m_compiled_model->inputs();
    for (const auto* candidate : kCandidateNames) {
        auto it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
            return input.get_node()->get_friendly_name() == candidate;
        });
        if (it == outer_inputs.end()) {
            continue;
        }
        const auto& tensor = m_inner_request->get_tensor(map_port_locked(*it));
        [[maybe_unused]] const auto value = ov::npuw::read_scalar_int_tensor(tensor);
        GQA_TRACE("pre-infer sequence-length input '" << candidate << "' shape=" << tensor->get_shape() << " value="
                                                      << (value ? std::to_string(*value) : std::string("<n/a>")));
    }
}

// Diagnostic-only: dumps a min/max/non-zero-count summary for every dynamic-axis input
// that isn't a KV-cache tensor (i.e. the attention bias/mask).
void ov::npuw::GQAInferRequest::trace_attention_mask_stats_locked() const {
    if (!gqa_trace_enabled()) {
        return;
    }
    const auto& outer_inputs = m_compiled_model->inputs();
    for (const auto& kv : m_compiled_model->m_dynamic_kv_cache_axes) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        [[maybe_unused]] const auto axis = kv.second;  // only referenced by GQA_TRACE below
        if (ov::npuw::util::contains_ignore_case(name, "past_key") ||
            ov::npuw::util::contains_ignore_case(name, "past_value")) {
            continue;  // KV-cache tensor, not the mask/bias -- already traced/handled elsewhere
        }
        auto it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
            return input.get_node()->get_friendly_name() == name;
        });
        if (it == outer_inputs.end()) {
            continue;
        }
        const auto& tensor = m_inner_request->get_tensor(map_port_locked(*it));
        GQA_TRACE("pre-infer attention-bias/mask input '" << name << "' axis=" << axis
                                                          << " shape=" << tensor->get_shape() << " "
                                                          << ov::npuw::tensor_stats_string(tensor));
    }
}

void ov::npuw::GQAInferRequest::infer() {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    sync_dynamic_kv_cache_tensors_locked();
    trace_sequence_length_inputs_locked();
    trace_attention_mask_stats_locked();
    GQA_TRACE("GQAInferRequest::infer() -> delegating to inner request @ " << m_inner_request.get());
    // TODO: enclose with try/catch only when tracing is enabled.
    try {
        m_inner_request->infer();
    } catch (const std::exception& ex) {
        // Surface the real exception message before it propagates and gets wrapped away.
        (void)ex;  // only referenced by GQA_TRACE, a no-op outside NPU_PLUGIN_DEVELOPER_BUILD
        GQA_TRACE("GQAInferRequest::infer() -> inner request infer() THREW: " << ex.what());
        throw;
    } catch (...) {
        GQA_TRACE("GQAInferRequest::infer() -> inner request infer() THREW an unknown exception");
        throw;
    }
    GQA_TRACE("GQAInferRequest::infer() -> inner request infer() returned");
    refresh_present_tensors_locked();
}

// Reads the live value of the GQA op's TOTAL_SEQUENCE_LENGTH Parameter from the inner
// request's tensor. Returns nullopt if unresolved or not a readable scalar.
std::optional<size_t> ov::npuw::GQAInferRequest::read_total_sequence_length_locked() const {
    if (!m_total_seq_len_inner_port) {
        return std::nullopt;
    }
    const auto& tensor = m_inner_request->get_tensor(*m_total_seq_len_inner_port);
    auto value = ov::npuw::read_scalar_int_tensor(tensor);
    if (!value || *value < 0) {
        return std::nullopt;
    }
    return static_cast<size_t>(*value);
}

void ov::npuw::GQAInferRequest::copy_kv_cache_prefix(const ov::SoPtr<ov::ITensor>& src,
                                                     const ov::SoPtr<ov::ITensor>& dst,
                                                     size_t axis) {
    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type());
    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    OPENVINO_ASSERT(src_shape.size() == 4u && dst_shape.size() == 4u, "Expected rank-4 KV-cache tensors");
    OPENVINO_ASSERT(axis == 2 || axis == 3, "Unsupported dynamic KV-cache axis ", axis);
    if (axis == 2) {
        // Axis 2 (not transposed): reuse the per-plane KV-cache copy helper.
        ov::npuw::util::copy_by_planes(src, dst);
        return;
    }
    // Axis 3 (transposed V-cache): copy each row's valid-length prefix, left-aligned.
    OPENVINO_ASSERT(src_shape[0] == 1u, "Expected batch size 1");
    OPENVINO_ASSERT(src_shape[0] == dst_shape[0] && src_shape[1] == dst_shape[1] && src_shape[2] == dst_shape[2]);
    const auto* src_p = reinterpret_cast<const uint8_t*>(src->data());
    auto* dst_p = reinterpret_cast<uint8_t*>(dst->data());
    const auto rows = src_shape[1] * src_shape[2];
    const auto src_row_stride = src->get_strides()[2];
    const auto dst_row_stride = dst->get_strides()[2];
    // Use the tensors' reported shape, not get_strides(): a ROI view's stride reflects
    // the parent's full row length, not the (possibly shorter) valid length.
    const auto row_bytes = std::min(src_shape[3], dst_shape[3]) * src->get_element_type().size();
    for (size_t i = 0; i < rows; ++i) {
        std::copy_n(src_p, row_bytes, dst_p);
        src_p += src_row_stride;
        dst_p += dst_row_stride;
    }
}

namespace {

// For std::visit: every alternative must have its own handler, or it does not compile.
template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

// Copies the first `length` positions along `axis` of the static `inner_tensor` into
// `dst`, which already has that length.
void copy_valid_kv_cache_prefix(const ov::SoPtr<ov::ITensor>& inner_tensor,
                                const ov::SoPtr<ov::ITensor>& dst,
                                size_t axis,
                                size_t length) {
    if (length == 0) {
        return;
    }
    // A strided ROI view over the inner buffer's valid prefix, only used internally
    // for copy_kv_cache_prefix -- never handed to the caller.
    ov::Coordinate begin(inner_tensor->get_shape().size(), 0);
    ov::Coordinate end(inner_tensor->get_shape());
    end.at(axis) = length;
    auto inner_view = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor._ptr, begin, end));
    ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_view, dst, axis);
}

}  // namespace

ov::npuw::gqa::TensorPtr ov::npuw::gqa::tensor_of(const InputTensor& input) {
    return std::visit(overloaded{[](const InputUnset&) {
                                     return TensorPtr{};
                                 },
                                 [](const InputFromCaller& from_caller) {
                                     return from_caller.tensor;
                                 },
                                 [](const InputPlaceholder& placeholder) {
                                     return placeholder.tensor;
                                 }},
                      input);
}

ov::npuw::gqa::InputSyncPlan ov::npuw::gqa::plan_input_sync(const InputTensor& input,
                                                            const std::string& name,
                                                            const ov::element::Type& static_type,
                                                            const ov::Shape& static_shape,
                                                            size_t axis) {
    const auto tensor = tensor_of(input);
    if (!tensor) {
        return CopyIntoPadding{};
    }
    const auto length = tensor->get_shape().at(axis);
    const auto capacity = static_shape.at(axis);
    auto expected_shape = static_shape;
    expected_shape.at(axis) = length;
    OPENVINO_ASSERT(tensor->get_element_type() == static_type && tensor->get_shape() == expected_shape,
                    "GQA input '",
                    name,
                    "' must match the compiled element type and non-capacity dimensions");
    // copy_by_planes() (axis 2) sizes each plane from the source, so an over-capacity
    // tensor would be written past the end of the static buffer.
    OPENVINO_ASSERT(length <= capacity,
                    "GQA KV-cache '",
                    name,
                    "' length ",
                    length,
                    " exceeds the static capacity (",
                    capacity,
                    ") it was compiled with");
    if (length == capacity) {
        return BindDirectly{tensor};
    }
    return CopyIntoPadding{tensor};
}

size_t ov::npuw::gqa::valid_present_length(size_t capacity,
                                           std::optional<size_t> past_length,
                                           std::optional<size_t> total_length) {
    if (!past_length && !total_length) {
        return capacity;
    }
    // Not just the past length, which misses the rows just appended.
    return std::min<size_t>(capacity, std::max<size_t>(past_length.value_or(0u), total_length.value_or(0u)));
}

ov::npuw::gqa::PresentRefreshPlan ov::npuw::gqa::plan_present_refresh(const PresentTensor& present,
                                                                      size_t capacity,
                                                                      size_t axis,
                                                                      std::optional<size_t> past_length,
                                                                      std::optional<size_t> total_length) {
    const auto valid_length = valid_present_length(capacity, past_length, total_length);
    const auto publish = [&]() -> PresentRefreshPlan {
        if (valid_length == capacity) {
            return ExposeInnerBuffer{};
        }
        return CopyToPrivate{valid_length};
    };
    return std::visit(overloaded{[&](const PresentUnpublished&) {
                                     return publish();
                                 },
                                 [&](const PresentInnerBuffer&) {
                                     return publish();
                                 },
                                 [&](const PresentPrivateCopy&) {
                                     return publish();
                                 },
                                 [](const PresentCallerFull&) -> PresentRefreshPlan {
                                     return LeaveAsIs{};
                                 },
                                 [&](const PresentCallerSized& sized) -> PresentRefreshPlan {
                                     const auto bound_length = sized.tensor->get_shape().at(axis);
                                     return CopyToCaller{
                                         sized.tensor,
                                         past_length ? valid_length : std::min<size_t>(capacity, bound_length)};
                                 }},
                      present);
}

// Brings the outer present_key/present_value tensors in line with the inner static
// buffers after infer(), as plan_present_refresh() says.
void ov::npuw::GQAInferRequest::refresh_present_tensors_locked() const {
    for (auto& kv : m_present_outputs) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        auto& output = kv.second;
        const auto axis = output.axis;

        // The lengths are only read when they can matter: a caller-bound full-capacity
        // output needs neither, and reading must not touch the inner request for it.
        std::optional<size_t> past_length;
        std::optional<size_t> total_length;
        if (!std::holds_alternative<gqa::PresentCallerFull>(output.tensor)) {
            // total_sequence_length is read independently of the past length -- the
            // caller may legitimately never have touched the past_key/value input at all
            // (e.g. it queries every output tensor up front, before any set_tensor()).
            if (output.past != nullptr) {
                if (const auto past_tensor = gqa::tensor_of(output.past->tensor)) {
                    past_length = past_tensor->get_shape().at(axis);
                }
            }
            total_length = read_total_sequence_length_locked();
        }

        const auto plan =
            gqa::plan_present_refresh(output.tensor, output.static_shape.at(axis), axis, past_length, total_length);
        std::visit(overloaded{[](const gqa::LeaveAsIs&) {},
                              [&](const gqa::ExposeInnerBuffer&) {
                                  output.tensor =
                                      gqa::PresentInnerBuffer{m_inner_request->get_tensor(output.inner_port)};
                              },
                              [&](const gqa::CopyToPrivate& copy) {
                                  const auto inner_tensor = m_inner_request->get_tensor(output.inner_port);
                                  auto shape = inner_tensor->get_shape();
                                  shape.at(axis) = copy.length;
                                  gqa::TensorPtr dense;
                                  if (const auto* existing = std::get_if<gqa::PresentPrivateCopy>(&output.tensor)) {
                                      // Resize in place to keep this tensor's identity stable across
                                      // calls (cached IO-binding callers may hold onto the returned
                                      // object/data pointer).
                                      dense = existing->tensor;
                                      if (dense->get_shape() != shape) {
                                          dense->set_shape(shape);
                                      }
                                  } else {
                                      // Investigated using the inner model's own device context here
                                      // (the same remote/host-tensor mechanism as the weights bank, via
                                      // ov::npuw::util::allocMem()) instead of a plain host allocation.
                                      // Measured as a ~2x decode-throughput regression end-to-end: unlike
                                      // weights (written once, read many times), this buffer is rewritten
                                      // on every refresh, and repeated host-side writes into
                                      // NPU-host-accessible memory were far slower than into plain
                                      // process memory. Kept as a plain CPU allocation.
                                      dense = gqa::TensorPtr(ov::make_tensor(inner_tensor->get_element_type(), shape));
                                  }
                                  copy_valid_kv_cache_prefix(inner_tensor, dense, axis, copy.length);
                                  output.tensor = gqa::PresentPrivateCopy{dense};
                              },
                              [&](const gqa::CopyToCaller& copy) {
                                  const auto inner_tensor = m_inner_request->get_tensor(output.inner_port);
                                  auto shape = inner_tensor->get_shape();
                                  shape.at(axis) = copy.length;
                                  const auto bound_shape = copy.tensor->get_shape();
                                  if (bound_shape != shape) {
                                      // A tensor over the caller's own memory can shrink but not grow.
                                      try {
                                          copy.tensor->set_shape(shape);
                                      } catch (const std::exception& ex) {
                                          OPENVINO_THROW("GQA present output '",
                                                         name,
                                                         "' was bound with shape ",
                                                         bound_shape,
                                                         " and can't take the result shape ",
                                                         shape,
                                                         ": ",
                                                         ex.what());
                                      }
                                  }
                                  copy_valid_kv_cache_prefix(inner_tensor, copy.tensor, axis, copy.length);
                              }},
                   plan);
    }
}

ov::SoPtr<ov::ITensor> ov::npuw::GQAInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();

    const auto& name = port.get_node()->get_friendly_name();
    GQA_TRACE("GQAInferRequest::get_tensor(port='" << name << "')");
    if (const auto input_it = m_dynamic_inputs.find(name); input_it != m_dynamic_inputs.end()) {
        // The inner tensor is the static-capacity buffer, not what the caller set; hand
        // back the caller-facing tensor instead.
        auto& input = input_it->second;
        if (std::holds_alternative<gqa::InputUnset>(input.tensor)) {
            // get_tensor() before set_tensor() (IO-binding pattern): allocate a private
            // tensor. Dynamic dims are zeroed (static dims keep real extent), matching
            // intel_cpu's convention for a never-set dynamic tensor -- a full-capacity
            // shape would wrongly look "already populated". Caller must set_shape()
            // before writing. A plain CPU allocation, for the reason given at the dense
            // present copy in refresh_present_tensors_locked().
            const auto& port_shape = port.get_partial_shape();
            ov::Shape placeholder_shape;
            placeholder_shape.reserve(port_shape.size());
            for (const auto& dim : port_shape) {
                placeholder_shape.push_back(dim.is_static() ? dim.get_length() : 0u);
            }
            input.tensor =
                gqa::InputPlaceholder{gqa::TensorPtr(ov::make_tensor(port.get_element_type(), placeholder_shape))};
            GQA_TRACE("    -> no set_tensor() yet, allocated a placeholder tensor");
        }
        const auto tensor = gqa::tensor_of(input.tensor);
        GQA_TRACE("    -> returning the caller-facing input tensor, shape=" << tensor->get_shape());
        return tensor;
    }

    if (const auto output_it = m_present_outputs.find(name); output_it != m_present_outputs.end()) {
        auto& output = output_it->second;
        const auto tensor = std::visit(overloaded{[&](const gqa::PresentUnpublished&) {
                                                      // infer() hasn't run yet; ORT/OVEP may query output tensors
                                                      // before the first infer(). The caller gets the inner request's
                                                      // own tensor.
                                                      const auto inner_tensor =
                                                          m_inner_request->get_tensor(output.inner_port);
                                                      output.tensor = gqa::PresentInnerBuffer{inner_tensor};
                                                      return inner_tensor;
                                                  },
                                                  [](const gqa::PresentInnerBuffer& present) {
                                                      return present.tensor;
                                                  },
                                                  [](const gqa::PresentPrivateCopy& present) {
                                                      return present.tensor;
                                                  },
                                                  [](const gqa::PresentCallerFull& present) {
                                                      return present.tensor;
                                                  },
                                                  [](const gqa::PresentCallerSized& present) {
                                                      return present.tensor;
                                                  }},
                                       output.tensor);
        GQA_TRACE("    -> returning present output tensor, shape=" << tensor->get_shape());
        return tensor;
    }

    auto tensor = m_inner_request->get_tensor(map_port_locked(port));
    GQA_TRACE("    -> returning inner request tensor, shape=" << tensor->get_shape());
    return tensor;
}

void ov::npuw::GQAInferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                                           const ov::SoPtr<ov::ITensor>& tensor) {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();

    const auto& name = port.get_node()->get_friendly_name();
    GQA_TRACE("GQAInferRequest::set_tensor(port='" << name << "', shape=" << tensor->get_shape() << ")");

    if (const auto output_it = m_present_outputs.find(name); output_it != m_present_outputs.end()) {
        // The caller binds its own present buffer. One of exactly the static shape is
        // handed straight to the inner request. A shorter one cannot be: the inner
        // request is bound to a STATIC compiled model whose set_tensor() stores whatever
        // it's given with zero shape validation, yet it can only ever produce its one
        // compiled shape. It is filled after every infer() instead.
        auto& output = output_it->second;
        const auto& static_shape = output.static_shape;
        const auto capacity = static_shape.at(output.axis);
        OPENVINO_ASSERT(tensor->get_shape().size() == static_shape.size(),
                        "GQA present output '",
                        name,
                        "' shape ",
                        tensor->get_shape(),
                        " does not match the rank of the compiled static shape ",
                        static_shape);
        const auto length = tensor->get_shape().at(output.axis);
        auto expected_shape = static_shape;
        expected_shape.at(output.axis) = length;
        OPENVINO_ASSERT(
            tensor->get_element_type() == output.inner_port.get_element_type() && tensor->get_shape() == expected_shape,
            "GQA present output '",
            name,
            "' shape ",
            tensor->get_shape(),
            " must match the compiled element type and non-capacity dimensions of ",
            static_shape);
        OPENVINO_ASSERT(length <= capacity,
                        "GQA present output '",
                        name,
                        "' length ",
                        length,
                        " exceeds the static capacity (",
                        capacity,
                        ") it was compiled with");
        if (length == capacity) {
            GQA_TRACE("    -> full-capacity present output, bound to the inner request directly");
            m_inner_request->set_tensor(output.inner_port, tensor);
            output.tensor = gqa::PresentCallerFull{tensor};
            return;
        }
        GQA_TRACE("    -> present output shorter than capacity (" << length << " < " << capacity
                                                                  << "), will be filled after infer()");
        if (std::holds_alternative<gqa::PresentCallerFull>(output.tensor)) {
            // The inner port still holds the caller's previous full-capacity tensor, and
            // the inner request has no way to go back to a buffer of its own: give it one.
            m_inner_request->set_tensor(
                output.inner_port,
                gqa::TensorPtr(ov::make_tensor(output.inner_port.get_element_type(), static_shape)));
        }
        output.tensor = gqa::PresentCallerSized{tensor};
        return;
    }

    const auto input_it = m_dynamic_inputs.find(name);
    if (input_it == m_dynamic_inputs.end()) {
        GQA_TRACE("    -> not a dynamic-axis port, forwarding to inner request as-is");
        m_inner_request->set_tensor(map_port_locked(port), tensor);
        return;
    }

    auto& input = input_it->second;
    gqa::InputTensor from_caller = gqa::InputFromCaller{tensor};
    const auto plan =
        gqa::plan_input_sync(from_caller, name, input.inner_port.get_element_type(), input.static_shape, input.axis);
    input.tensor = std::move(from_caller);
    // A tensor of exactly the static shape is bound right away. A shorter one is only
    // remembered: the caller may keep writing into it until infer(), so its content is
    // taken by sync_dynamic_kv_cache_tensors_locked() and not here.
    if (const auto* direct = std::get_if<gqa::BindDirectly>(&plan)) {
        m_inner_request->set_tensor(input.inner_port, direct->tensor);
        input.padding = {};
        GQA_TRACE("    -> exactly the static shape, bound to the inner request directly (no copy)");
    } else {
        GQA_TRACE("    -> shorter than the static capacity, will be padded and copied at infer() time");
    }
}

// Gives every dynamic-axis input its static backing on the inner request right before
// infer(), as plan_input_sync() says. The plan is made again here because the tensor can
// change after set_tensor(): a placeholder from get_tensor() is resized by the caller,
// and a caller's own tensor may be reshaped too.
void ov::npuw::GQAInferRequest::sync_dynamic_kv_cache_tensors_locked() const {
    for (auto& kv : m_dynamic_inputs) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        auto& input = kv.second;
        const auto static_type = input.inner_port.get_element_type();
        const auto plan = gqa::plan_input_sync(input.tensor, name, static_type, input.static_shape, input.axis);
        std::visit(
            overloaded{[&](const gqa::BindDirectly& bind) {
                           m_inner_request->set_tensor(input.inner_port, bind.tensor);
                           input.padding = {};
                       },
                       [&](const gqa::CopyIntoPadding& copy) {
                           if (!input.padding) {
                               // Zeroed once, so an unwritten tail can't leak garbage
                               // through masked attention. A plain CPU allocation.
                               input.padding = gqa::TensorPtr(ov::make_tensor(static_type, input.static_shape));
                               if (input.padding->get_byte_size() != 0) {
                                   std::memset(input.padding->data(), 0, input.padding->get_byte_size());
                               }
                           }
                           m_inner_request->set_tensor(input.inner_port, input.padding);
                           if (copy.source) {
                               ov::npuw::GQAInferRequest::copy_kv_cache_prefix(copy.source, input.padding, input.axis);
                           }
                       }},
            plan);
    }
}

void ov::npuw::GQAInferRequest::check_tensors() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    // Keep top-level I/O lazy until the caller binds tensors or inference needs them.
    ensure_inner_request_locked();
}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::GQAInferRequest::query_state() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    return m_inner_request->query_state();
}

std::vector<ov::ProfilingInfo> ov::npuw::GQAInferRequest::get_profiling_info() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    return m_inner_request->get_profiling_info();
}

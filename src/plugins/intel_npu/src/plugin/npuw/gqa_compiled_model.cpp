// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gqa_compiled_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#include <typeinfo>
#include <unordered_set>
#include <utility>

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
#include "openvino/core/memory_util.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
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

// Traces a KV-cache input back to its Parameter, stepping only through shape/layout-
// preserving passthrough ops: v0::Convert and v1::Transpose (--transpose_v).
std::shared_ptr<ov::op::v0::Parameter> trace_kv_input_to_parameter(std::shared_ptr<ov::Node> node) {
    while (node && !ov::is_type<ov::op::v0::Parameter>(node)) {
        if (ov::is_type<ov::op::v1::Transpose>(node) || ov::is_type<ov::op::v0::Convert>(node)) {
            node = node->input_value(0).get_node_shared_ptr();
            continue;
        }
        return nullptr;
    }
    return ov::as_type_ptr<ov::op::v0::Parameter>(node);
}

// Finds all Results reachable from a GQA KV output through Convert/Transpose passthrough
// ops only, ignoring side consumers such as ShapeOf harnesses.
std::vector<std::shared_ptr<ov::op::v0::Result>> trace_kv_output_to_results(const ov::Output<ov::Node>& output) {
    std::vector<std::shared_ptr<ov::op::v0::Result>> results;
    std::unordered_set<const ov::Node*> visited;
    std::vector<ov::Output<ov::Node>> stack{output};
    while (!stack.empty()) {
        auto current = stack.back();
        stack.pop_back();
        for (const auto& target : current.get_target_inputs()) {
            auto node = target.get_node()->shared_from_this();
            if (!node || !visited.insert(node.get()).second) {
                continue;
            }
            if (auto result = ov::as_type_ptr<ov::op::v0::Result>(node)) {
                results.push_back(std::move(result));
            } else if (ov::is_type<ov::op::v1::Transpose>(node) || ov::is_type<ov::op::v0::Convert>(node)) {
                stack.push_back(node->output(0));
            }
        }
    }
    return results;
}

bool is_scalar_integral_output(const ov::Output<ov::Node>& output) {
    if (!output.get_element_type().is_integral_number()) {
        return false;
    }
    const auto& ps = output.get_partial_shape();
    return ps.is_static() && ov::shape_size(ps.to_shape()) == 1;
}

bool is_value_preserving_integral_convert(const ov::element::Type& src_type, const ov::element::Type& dst_type) {
    return src_type.is_integral_number() && dst_type.is_integral_number() &&
           src_type.is_signed() == dst_type.is_signed() && dst_type.bitwidth() >= src_type.bitwidth();
}

// Traces a GQA TOTAL_SEQUENCE_LENGTH input back to its scalar integral Parameter through
// strictly value-preserving scalar/view ops (same-sign non-narrowing Convert, Reshape,
// Squeeze, Unsqueeze) only. Rejects value-changing ops like ShapeOf and wrapping Converts.
std::shared_ptr<ov::op::v0::Parameter> trace_scalar_total_to_parameter(std::shared_ptr<ov::Node> node) {
    while (node && !ov::is_type<ov::op::v0::Parameter>(node)) {
        if (node->get_output_size() != 1 || !is_scalar_integral_output(node->output(0))) {
            return nullptr;
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            if (node->get_input_size() < 1 || !is_scalar_integral_output(node->input_value(0)) ||
                !is_value_preserving_integral_convert(node->get_input_element_type(0),
                                                      node->get_output_element_type(0))) {
                return nullptr;
            }
            node = node->input_value(0).get_node_shared_ptr();
            continue;
        }
        if (ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::util::SqueezeBase>(node) ||
            ov::is_type<ov::op::v0::Unsqueeze>(node)) {
            if (node->get_input_size() < 1 || !is_scalar_integral_output(node->input_value(0))) {
                return nullptr;
            }
            node = node->input_value(0).get_node_shared_ptr();
            continue;
        }
        return nullptr;
    }
    auto param = ov::as_type_ptr<ov::op::v0::Parameter>(node);
    if (!param || !is_scalar_integral_output(param->output(0))) {
        return nullptr;
    }
    const auto param_type = param->get_element_type();
    if (param_type != ov::element::i32 && param_type != ov::element::i64) {
        return nullptr;
    }
    return param;
}

// Detects present_key/present_value names (underscore and HF-ONNX dot style). Shared by
// identify_case() and find_dynamic_kv_cache_output_axes() so both agree on a match.
bool is_present_kv_cache_output_name(const std::string& name) {
    return ov::npuw::util::contains_ignore_case(name, "present_key") ||
           ov::npuw::util::contains_ignore_case(name, "present_value") ||
           ov::npuw::util::contains_ignore_case(name, "present.");
}

// True if `gqa` is well-formed enough to count as real GQA evidence.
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

// Legacy fallback: resolves the scalar integral Parameter feeding the first valid GQA
// op's TOTAL_SEQUENCE_LENGTH input, used only when loading legacy ORC v0 blobs.
std::optional<std::string> find_total_sequence_length_param_name(const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttentionInputs;
    constexpr size_t total_seq_len_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        if (gqa->get_input_size() <= total_seq_len_idx) {
            continue;
        }
        if (auto param = trace_scalar_total_to_parameter(gqa->input_value(total_seq_len_idx).get_node_shared_ptr())) {
            return param->get_friendly_name();
        }
    }
    return std::nullopt;
}

std::optional<ov::Dimension> get_rank4_kv_capacity_dim(const ov::op::internal::GroupQueryAttention& gqa,
                                                       ov::op::internal::GroupQueryAttentionInputs input) {
    const auto idx = static_cast<size_t>(input);
    if (gqa.get_input_size() <= idx) {
        return std::nullopt;
    }
    const auto& ps = gqa.input_value(idx).get_partial_shape();
    if (ps.rank().is_dynamic() || ps.size() != 4) {
        return std::nullopt;
    }
    return ps[2];
}

struct AnalyzedGQALayers {
    std::unordered_set<std::string> rolling_kv_cache_inputs;
    std::unordered_set<std::string> rolling_kv_cache_outputs;
    std::unordered_map<std::string, uint64_t> total_seq_len_max_capacities;
};

// Inspects every valid GQA op's compiled static geometry directly (independently of
// present output publication), declining unsupported KV geometry before compilation.
AnalyzedGQALayers analyze_gqa_layers(const std::shared_ptr<const ov::Model>& outer_model,
                                     const std::shared_ptr<const ov::Model>& compiled_model,
                                     const std::unordered_map<std::string, size_t>& dynamic_kv_cache_axes,
                                     bool reshaped_dynamic) {
    using ov::op::internal::GroupQueryAttentionInputs;
    AnalyzedGQALayers analyzed;
    const auto outer_gqas = find_all_valid_gqa_ops(outer_model);
    const auto compiled_gqas = find_all_valid_gqa_ops(compiled_model);
    OPENVINO_ASSERT(outer_gqas.size() == compiled_gqas.size(),
                    "GQACompiledModel internal error: GQA op count changed during static reshape");

    constexpr size_t total_seq_len_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
    for (size_t i = 0; i < compiled_gqas.size(); ++i) {
        const auto& outer_gqa = outer_gqas[i];
        const auto& compiled_gqa = compiled_gqas[i];
        const auto outer_k_dim = get_rank4_kv_capacity_dim(*outer_gqa, GroupQueryAttentionInputs::PAST_KEY);
        const auto outer_v_dim = get_rank4_kv_capacity_dim(*outer_gqa, GroupQueryAttentionInputs::PAST_VALUE);
        const auto compiled_k_dim = get_rank4_kv_capacity_dim(*compiled_gqa, GroupQueryAttentionInputs::PAST_KEY);
        const auto compiled_v_dim = get_rank4_kv_capacity_dim(*compiled_gqa, GroupQueryAttentionInputs::PAST_VALUE);

        if (reshaped_dynamic) {
            if (outer_k_dim && outer_k_dim->is_dynamic()) {
                OPENVINO_ASSERT(compiled_k_dim && compiled_k_dim->is_static(),
                                "GQA op '",
                                compiled_gqa->get_friendly_name(),
                                "' past_key still has dynamic capacity after static reshape; unsupported KV geometry");
            }
            if (outer_v_dim && outer_v_dim->is_dynamic()) {
                OPENVINO_ASSERT(
                    compiled_v_dim && compiled_v_dim->is_static(),
                    "GQA op '",
                    compiled_gqa->get_friendly_name(),
                    "' past_value still has dynamic capacity after static reshape; unsupported KV geometry");
            }
        }

        std::optional<uint64_t> layer_capacity;
        if (compiled_k_dim && compiled_k_dim->is_static()) {
            layer_capacity = static_cast<uint64_t>(compiled_k_dim->get_length());
        }
        if (compiled_v_dim && compiled_v_dim->is_static()) {
            const auto v_cap = static_cast<uint64_t>(compiled_v_dim->get_length());
            if (layer_capacity) {
                OPENVINO_ASSERT(*layer_capacity == v_cap,
                                "GQA op '",
                                compiled_gqa->get_friendly_name(),
                                "' has mismatched compiled past_key (",
                                *layer_capacity,
                                ") and past_value (",
                                v_cap,
                                ") capacities");
            } else {
                layer_capacity = v_cap;
            }
        }

        if (compiled_gqa->get_sliding_window_cache()) {
            for (const auto& [kv_input, outer_dim] : {std::pair{GroupQueryAttentionInputs::PAST_KEY, outer_k_dim},
                                                      std::pair{GroupQueryAttentionInputs::PAST_VALUE, outer_v_dim}}) {
                const auto idx = static_cast<size_t>(kv_input);
                if (outer_gqa->get_input_size() <= idx) {
                    continue;
                }
                auto past_param = trace_kv_input_to_parameter(outer_gqa->input_value(idx).get_node_shared_ptr());
                if (reshaped_dynamic && outer_dim && outer_dim->is_dynamic()) {
                    OPENVINO_ASSERT(past_param && dynamic_kv_cache_axes.count(past_param->get_friendly_name()) != 0,
                                    "Rolling GQA op '",
                                    outer_gqa->get_friendly_name(),
                                    "' has a dynamic KV input that cannot be tracked to a dynamic Parameter; refusing "
                                    "to compile unsupported rolling KV geometry");
                }
                if (past_param) {
                    analyzed.rolling_kv_cache_inputs.insert(past_param->get_friendly_name());
                }
            }
            for (size_t output_idx : {size_t{1}, size_t{2}}) {
                if (outer_gqa->get_output_size() <= output_idx) {
                    continue;
                }
                for (const auto& present_result : trace_kv_output_to_results(outer_gqa->output(output_idx))) {
                    analyzed.rolling_kv_cache_outputs.insert(present_result->get_friendly_name());
                }
            }
        } else if (layer_capacity && *layer_capacity > 0 && outer_gqa->get_input_size() > total_seq_len_idx) {
            if (auto total_param =
                    trace_scalar_total_to_parameter(outer_gqa->input_value(total_seq_len_idx).get_node_shared_ptr())) {
                const auto& param_name = total_param->get_friendly_name();
                auto [it, inserted] = analyzed.total_seq_len_max_capacities.emplace(param_name, *layer_capacity);
                if (!inserted) {
                    it->second = std::min(it->second, *layer_capacity);
                }
            }
        }
    }

    return analyzed;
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
    const bool reshaped_dynamic = has_dynamic_max_seq_len(model);
    if (reshaped_dynamic) {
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

    auto analyzed_layers = analyze_gqa_layers(model, compiled_model, dynamic_kv_cache_axes, reshaped_dynamic);

    return {model,
            compiled_model,
            std::move(prepared_properties),
            std::move(dynamic_kv_cache_axes),
            effective_max_context_len,
            effective_sliding_window_size,
            effective_sliding_window_headroom,
            std::move(analyzed_layers.rolling_kv_cache_inputs),
            std::move(analyzed_layers.rolling_kv_cache_outputs),
            std::move(analyzed_layers.total_seq_len_max_capacities)};
}

std::shared_ptr<ov::npuw::ICompiledModel> ov::npuw::GQACompiledModel::make_compiled_model(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    return std::make_shared<ov::npuw::CompiledModel>(model, plugin, properties);
}

bool ov::npuw::GQACompiledModel::supports(const std::shared_ptr<const ov::Model>& model) {
    // identify_case() classifies GQA family regardless of dynamic shapes; this wrapper is
    // only needed when max_seq_len is actually dynamic and its dynamic KV geometry is
    // traceable to supported Parameters.
    if (identify_case(model) == Case::Unknown || !has_dynamic_max_seq_len(model)) {
        return false;
    }
    using ov::op::internal::GroupQueryAttentionInputs;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        for (auto kv_input : {GroupQueryAttentionInputs::PAST_KEY, GroupQueryAttentionInputs::PAST_VALUE}) {
            const auto dim = get_rank4_kv_capacity_dim(*gqa, kv_input);
            if (!dim || dim->is_static()) {
                continue;
            }
            const auto param =
                trace_kv_input_to_parameter(gqa->input_value(static_cast<size_t>(kv_input)).get_node_shared_ptr());
            if (!param) {
                return false;
            }
            const auto& name = param->get_friendly_name();
            if (!util::contains_ignore_case(name, "past_key") && !util::contains_ignore_case(name, "past_value")) {
                return false;
            }
            const auto axis = util::find_single_dynamic_axis(param->get_partial_shape());
            if (!axis || !util::is_supported_kv_cache_capacity_axis(*axis, param->get_partial_shape().size())) {
                return false;
            }
        }
    }
    return true;
}

ov::npuw::GQACompiledModel::Case ov::npuw::GQACompiledModel::identify_case(
    const std::shared_ptr<const ov::Model>& model) {
    std::vector<const ov::Node*> gqa_nodes;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        gqa_nodes.push_back(gqa.get());
    }
    if (gqa_nodes.empty()) {
        return Case::Unknown;
    }

    // O(V+E) reachability: one reverse traversal to find all ancestors of GQA ops,
    // and one forward traversal to find all descendants of GQA ops.
    std::unordered_set<const ov::Node*> ancestors(gqa_nodes.begin(), gqa_nodes.end());
    std::vector<const ov::Node*> stack(gqa_nodes.begin(), gqa_nodes.end());
    while (!stack.empty()) {
        const auto* cur = stack.back();
        stack.pop_back();
        for (const auto& in : cur->input_values()) {
            const auto* src = in.get_node();
            if (src && ancestors.insert(src).second) {
                stack.push_back(src);
            }
        }
    }

    std::unordered_set<const ov::Node*> descendants(gqa_nodes.begin(), gqa_nodes.end());
    stack.assign(gqa_nodes.begin(), gqa_nodes.end());
    while (!stack.empty()) {
        const auto* cur = stack.back();
        stack.pop_back();
        for (const auto& out : cur->outputs()) {
            for (const auto& target : out.get_target_inputs()) {
                const auto* dst = target.get_node();
                if (dst && descendants.insert(dst).second) {
                    stack.push_back(dst);
                }
            }
        }
    }

    // V2 is identified by 2-bit group-quantized (u2) weights, whatever its position signal.
    // Otherwise V1 uses `position_ids` for RoPE and V0 uses `past_seq_len`/`total_seq_len`.
    bool has_activation_input = false;
    bool has_position_ids = false;
    bool has_seq_len_signal = false;
    bool has_past_kv_cache = false;
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (ancestors.count(parameter.get()) == 0) {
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
        if (is_present_kv_cache_output_name(name) && descendants.count(result.get()) != 0) {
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
            auto past_param = trace_kv_input_to_parameter(gqa->input_value(past_idx).get_node_shared_ptr());
            if (!past_param) {
                continue;
            }
            for (const auto& present_result : trace_kv_output_to_results(gqa->output(output_idx))) {
                result.emplace(present_result->get_friendly_name(), past_param->get_friendly_name());
            }
        }
    }
    return result;
}

std::unordered_map<std::string, std::string> ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttentionInputs;
    std::unordered_map<std::string, std::string> result;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        constexpr size_t total_seq_len_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
        if (gqa->get_input_size() <= total_seq_len_idx) {
            continue;
        }
        auto total_param = trace_scalar_total_to_parameter(gqa->input_value(total_seq_len_idx).get_node_shared_ptr());
        if (!total_param) {
            continue;
        }
        for (size_t output_idx : {size_t{1}, size_t{2}}) {
            if (gqa->get_output_size() <= output_idx) {
                continue;
            }
            for (const auto& present_result : trace_kv_output_to_results(gqa->output(output_idx))) {
                result.emplace(present_result->get_friendly_name(), total_param->get_friendly_name());
            }
        }
    }
    return result;
}

std::unordered_set<std::string> ov::npuw::GQACompiledModel::find_rolling_kv_cache_output_names(
    const std::shared_ptr<const ov::Model>& model) {
    std::unordered_set<std::string> result;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        if (!gqa->get_sliding_window_cache()) {
            continue;
        }
        for (size_t output_idx : {size_t{1}, size_t{2}}) {
            if (gqa->get_output_size() <= output_idx) {
                continue;
            }
            for (const auto& present_result : trace_kv_output_to_results(gqa->output(output_idx))) {
                result.insert(present_result->get_friendly_name());
            }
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
      m_rolling_kv_cache_outputs(std::move(prepared.rolling_kv_cache_outputs)),
      m_rolling_kv_cache_inputs(std::move(prepared.rolling_kv_cache_inputs)),
      m_total_seq_len_max_capacities(std::move(prepared.total_seq_len_max_capacities)),
      m_effective_max_context_len(prepared.effective_max_context_len),
      m_effective_sliding_window_length(prepared.effective_sliding_window_length),
      m_effective_sliding_window_headroom(prepared.effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
    m_dynamic_kv_cache_output_axes = find_dynamic_kv_cache_output_axes(outputs());
    m_total_seq_len_param_name = find_total_sequence_length_param_name(m_outer_model);
    m_present_to_past_param_names = find_present_to_past_param_names(m_outer_model);
    m_present_to_total_seq_len_param_names = find_present_to_total_seq_len_param_names(m_outer_model);
}

// Used by import_model() to wrap a deserialized inner compiled model with the rebuilt
// outer model, so a cache hit produces a fully functional GQACompiledModel.
ov::npuw::GQACompiledModel::GQACompiledModel(
    const std::shared_ptr<ov::Model>& outer_model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    std::shared_ptr<ov::npuw::ICompiledModel> inner_compiled_model,
    std::unordered_map<std::string, size_t> dynamic_kv_cache_axes,
    uint32_t effective_max_context_len,
    uint32_t effective_sliding_window_length,
    uint32_t effective_sliding_window_headroom,
    std::optional<std::string> total_seq_len_param_name,
    std::unordered_map<std::string, std::string> present_to_past_param_names,
    std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names,
    std::unordered_set<std::string> rolling_kv_cache_outputs,
    std::unordered_set<std::string> rolling_kv_cache_inputs,
    std::unordered_map<std::string, uint64_t> total_seq_len_max_capacities,
    bool imported_v0_meta)
    : ov::npuw::ICompiledModel(outer_model, plugin),
      m_inner_compiled_model(std::move(inner_compiled_model)),
      m_outer_model(outer_model),
      m_dynamic_kv_cache_axes(std::move(dynamic_kv_cache_axes)),
      m_rolling_kv_cache_outputs(std::move(rolling_kv_cache_outputs)),
      m_rolling_kv_cache_inputs(std::move(rolling_kv_cache_inputs)),
      m_total_seq_len_max_capacities(std::move(total_seq_len_max_capacities)),
      m_imported_v0_meta(imported_v0_meta),
      m_effective_max_context_len(effective_max_context_len),
      m_effective_sliding_window_length(effective_sliding_window_length),
      m_effective_sliding_window_headroom(effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
    m_dynamic_kv_cache_output_axes = find_dynamic_kv_cache_output_axes(outputs());
    // NOT re-derived via find_*() here: outer_model on this (import) path is a dummy
    // carcass with no real GQA ops, so those graph-walking helpers would silently find
    // nothing. Use what was serialized from the original compile, where the real model
    // was available.
    m_total_seq_len_param_name = std::move(total_seq_len_param_name);
    m_present_to_past_param_names = std::move(present_to_past_param_names);
    m_present_to_total_seq_len_param_names = std::move(present_to_total_seq_len_param_names);
}

bool ov::npuw::GQACompiledModel::needs_v1_meta() const {
    if (!m_rolling_kv_cache_outputs.empty() || !m_rolling_kv_cache_inputs.empty()) {
        return true;
    }
    if (m_dynamic_kv_cache_output_axes.empty() && !m_total_seq_len_max_capacities.empty()) {
        return true;
    }
    if (!m_imported_v0_meta && m_total_seq_len_param_name && m_effective_max_context_len > 0 &&
        m_total_seq_len_max_capacities.empty()) {
        return true;
    }
    // If any dynamic present output has no resolved total_sequence_length while a legacy
    // m_total_seq_len_param_name exists, v0 would falsely apply that fallback on reload.
    if (m_total_seq_len_param_name) {
        for (const auto& [output_name, axis] : m_dynamic_kv_cache_output_axes) {
            (void)axis;
            if (m_present_to_total_seq_len_param_names.count(output_name) == 0) {
                return true;
            }
        }
    }
    for (const auto& [present_name, param_name] : m_present_to_total_seq_len_param_names) {
        (void)present_name;
        if (!m_total_seq_len_param_name || param_name != *m_total_seq_len_param_name) {
            return true;
        }
    }
    // Non-default per-layer capacities (e.g. app-managed sliding capacity < max_context_len
    // or fixed static KV caches) require v1 so reload preserves exact per-layer limits.
    for (const auto& [param_name, capacity] : m_total_seq_len_max_capacities) {
        if (!m_total_seq_len_param_name || param_name != *m_total_seq_len_param_name ||
            m_effective_max_context_len == 0 || capacity != static_cast<uint64_t>(m_effective_max_context_len)) {
            return true;
        }
    }
    return false;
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
    const ov::npuw::orc::Version write_ver = needs_v1_meta() ? 1u : 0u;
    // Newly exported simple root-v0 blobs use META leaf version 1 (with the exact same
    // 8 v0 fields so legacy v0 readers still load them) so new readers distinguish them
    // from genuinely ambiguous legacy root-v0/META-v0 blobs.
    const ov::npuw::orc::Version meta_ver = (write_ver == 0u && !m_imported_v0_meta) ? 1u : 0u;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    ov::npuw::orc::with_section(stream, kOrcType, write_ver, 0u, [&] {
        ov::npuw::orc::with_leaf_section(stream, ov::npuw::orc::META_SECTION_TYPE, meta_ver, [&] {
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
            if (write_ver >= 1u) {
                meta_stream & m_present_to_total_seq_len_param_names;
                meta_stream & m_rolling_kv_cache_outputs;
                meta_stream & m_rolling_kv_cache_inputs;
                meta_stream & m_total_seq_len_max_capacities;
            }
            GQA_TRACE("GQACompiledModel::export_model() -> wrote "
                      << outer_inputs.size() << " outer inputs, " << outer_outputs.size() << " outer outputs, "
                      << m_dynamic_kv_cache_axes.size()
                      << " dynamic-axis entries, effective_max_context_len=" << m_effective_max_context_len
                      << ", effective_sliding_window_length=" << m_effective_sliding_window_length
                      << ", effective_sliding_window_headroom=" << m_effective_sliding_window_headroom
                      << ", total_seq_len_param_name=" << m_total_seq_len_param_name.value_or("<none>")
                      << ", present_to_past_param_names has " << m_present_to_past_param_names.size() << " entries"
                      << ", present_to_total_seq_len_param_names has " << m_present_to_total_seq_len_param_names.size()
                      << " entries, rolling_kv_cache_outputs has " << m_rolling_kv_cache_outputs.size()
                      << " entries, rolling_kv_cache_inputs has " << m_rolling_kv_cache_inputs.size()
                      << " entries, total_seq_len_max_capacities has " << m_total_seq_len_max_capacities.size()
                      << " entries (v" << write_ver << ")"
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
    std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names;
    std::unordered_set<std::string> rolling_kv_cache_outputs;
    std::unordered_set<std::string> rolling_kv_cache_inputs;
    std::unordered_map<std::string, uint64_t> total_seq_len_max_capacities;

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
        if (root.header().version >= 1u) {
            meta_stream & present_to_total_seq_len_param_names;
            meta_stream & rolling_kv_cache_outputs;
            meta_stream & rolling_kv_cache_inputs;
            meta_stream & total_seq_len_max_capacities;
        }
        OPENVINO_ASSERT(meta_stream.remaining() == 0, "Unexpected remaining bytes of GQACompiledModel's META section");
    };
    ov::npuw::orc::ScopedReadSection meta(stream);
    OPENVINO_ASSERT(meta.remaining() <= root.remaining(), "GQA META section exceeds GQA root section");
    if (meta.header().type != ov::npuw::orc::META_SECTION_TYPE ||
        !ov::npuw::orc::has_flag(meta.header().flags, ov::npuw::orc::SectionFlag::LEAF)) {
        OPENVINO_THROW("Expected ORC NPUW metadata section, got type ", meta.header().type);
    }
    const bool imported_v0_meta = (root.header().version == 0u && meta.header().version == 0u);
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
    if (root.header().version == 0u && meta.header().version >= 1u && total_seq_len_param_name) {
        // Newly-exported simple root-v0/META-v1 blob: guaranteed non-rolling, single
        // owning total_seq_len, and every KV capacity == effective_max_context_len.
        const auto output_axes =
            find_dynamic_kv_cache_output_axes(std::const_pointer_cast<const ov::Model>(outer_model)->outputs());
        for (const auto& [output_name, axis] : output_axes) {
            (void)axis;
            present_to_total_seq_len_param_names.emplace(output_name, *total_seq_len_param_name);
        }
        if (effective_max_context_len > 0 && !output_axes.empty()) {
            total_seq_len_max_capacities.emplace(*total_seq_len_param_name,
                                                 static_cast<uint64_t>(effective_max_context_len));
        }
    }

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
                                                                  std::move(present_to_past_param_names),
                                                                  std::move(present_to_total_seq_len_param_names),
                                                                  std::move(rolling_kv_cache_outputs),
                                                                  std::move(rolling_kv_cache_inputs),
                                                                  std::move(total_seq_len_max_capacities),
                                                                  imported_v0_meta));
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
        const auto& outer_inputs = m_compiled_model->inputs();
        m_outer_input_indices.clear();
        m_outer_input_indices.reserve(outer_inputs.size());
        m_outer_input_indices_by_name.clear();
        m_outer_input_indices_by_name.reserve(outer_inputs.size());
        for (size_t i = 0; i < outer_inputs.size(); ++i) {
            m_outer_input_indices.emplace(outer_inputs[i].get_node(), i);
            m_outer_input_indices_by_name.emplace(outer_inputs[i].get_node()->get_friendly_name(), i);
        }
        const auto& outer_outputs = m_compiled_model->outputs();
        m_outer_output_indices.clear();
        m_outer_output_indices.reserve(outer_outputs.size());
        m_outer_output_indices_by_name.clear();
        m_outer_output_indices_by_name.reserve(outer_outputs.size());
        for (size_t i = 0; i < outer_outputs.size(); ++i) {
            m_outer_output_indices.emplace(outer_outputs[i].get_node(), i);
            m_outer_output_indices_by_name.emplace(outer_outputs[i].get_node()->get_friendly_name(), i);
        }
        [[maybe_unused]] const auto& inner_model = m_compiled_model->m_inner_compiled_model;
        GQA_TRACE("ensure_inner_request_locked(): created inner infer request @ "
                  << m_inner_request.get() << ", inner model has " << inner_model->inputs().size() << " inputs, "
                  << inner_model->outputs().size() << " outputs");
    }
}

const ov::Output<const ov::Node>& ov::npuw::GQAInferRequest::map_port_locked(
    const ov::Output<const ov::Node>& port) const {
    ensure_inner_request_locked();

    const auto* node = port.get_node();
    if (auto it = m_outer_input_indices.find(node); it != m_outer_input_indices.end()) {
        const auto& outer_inputs = m_compiled_model->inputs();
        if (outer_inputs[it->second] == port) {
            const auto& inner_inputs = m_inner_request->get_compiled_model()->inputs();
            OPENVINO_ASSERT(it->second < inner_inputs.size(),
                            "Input port index is out of range in inner infer request");
            return inner_inputs[it->second];
        }
    }

    if (auto it = m_outer_output_indices.find(node); it != m_outer_output_indices.end()) {
        const auto& outer_outputs = m_compiled_model->outputs();
        if (outer_outputs[it->second] == port) {
            const auto& inner_outputs = m_inner_request->get_compiled_model()->outputs();
            OPENVINO_ASSERT(it->second < inner_outputs.size(),
                            "Output port index is out of range in inner infer request");
            return inner_outputs[it->second];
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
        auto it = m_outer_input_indices_by_name.find(candidate);
        if (it == m_outer_input_indices_by_name.end()) {
            continue;
        }
        const auto& tensor = m_inner_request->get_tensor(map_port_locked(outer_inputs[it->second]));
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
        auto it = m_outer_input_indices_by_name.find(name);
        if (it == m_outer_input_indices_by_name.end()) {
            continue;
        }
        const auto& tensor = m_inner_request->get_tensor(map_port_locked(outer_inputs[it->second]));
        GQA_TRACE("pre-infer attention-bias/mask input '" << name << "' axis=" << axis
                                                          << " shape=" << tensor->get_shape() << " "
                                                          << ov::npuw::tensor_stats_string(tensor));
    }
}

void ov::npuw::GQAInferRequest::validate_total_sequence_length_capacity_locked() const {
    if (m_compiled_model->m_imported_v0_meta) {
        // Legacy ORC v0 blobs did not record rolling vs non-rolling per-layer capacities
        // (even a rolling ring with capacity == max_context_len is indistinguishable from
        // a global layer in v0); preserve old-v0 behavior without guessing.
        return;
    }
    for (const auto& [param_name, capacity] : m_compiled_model->m_total_seq_len_max_capacities) {
        const auto total_len = read_total_sequence_length_locked(param_name);
        if (!total_len) {
            continue;
        }
        OPENVINO_ASSERT(*total_len <= capacity,
                        "GQA runtime total_sequence_length (",
                        *total_len,
                        ") for '",
                        param_name,
                        "' exceeds compiled KV-cache capacity (",
                        capacity,
                        ")");
    }
}

void ov::npuw::GQAInferRequest::infer() {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    sync_dynamic_kv_cache_tensors_locked();
    validate_total_sequence_length_capacity_locked();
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

// Reads the live value of a specific TOTAL_SEQUENCE_LENGTH Parameter from the inner
// request's tensor. Returns nullopt if unresolved or not a readable scalar.
std::optional<size_t> ov::npuw::GQAInferRequest::read_total_sequence_length_locked(
    const std::string& param_name) const {
    auto idx_it = m_outer_input_indices_by_name.find(param_name);
    if (idx_it == m_outer_input_indices_by_name.end()) {
        return std::nullopt;
    }
    const auto& outer_inputs = m_compiled_model->inputs();
    const auto& tensor = m_inner_request->get_tensor(map_port_locked(outer_inputs[idx_it->second]));
    auto value = ov::npuw::read_scalar_int_tensor(tensor);
    if (!value || *value < 0) {
        return std::nullopt;
    }
    return static_cast<size_t>(*value);
}

void ov::npuw::GQAInferRequest::zero_kv_cache_range(const ov::SoPtr<ov::ITensor>& dst,
                                                    size_t axis,
                                                    size_t start_idx,
                                                    size_t end_idx) {
    if (start_idx >= end_idx) {
        return;
    }
    const auto& shape = dst->get_shape();
    OPENVINO_ASSERT(shape.size() == 4u, "Expected rank-4 KV-cache tensor");
    OPENVINO_ASSERT(axis == 2 || axis == 3, "Unsupported dynamic KV-cache axis ", axis);
    OPENVINO_ASSERT(end_idx <= shape[axis],
                    "Zeroing range [",
                    start_idx,
                    ", ",
                    end_idx,
                    ") exceeds tensor capacity ",
                    shape[axis]);
    if (dst->get_byte_size() == 0) {
        return;
    }

    const auto& elem_type = dst->get_element_type();
    OPENVINO_ASSERT(elem_type.bitwidth() >= CHAR_BIT, "zero_kv_cache_range requires byte-addressable element types");
    auto* dst_p = reinterpret_cast<uint8_t*>(dst->data());
    const auto& strides = dst->get_strides();
    const auto elem_size = elem_type.size();
    const auto count = end_idx - start_idx;

    if (axis == 2) {
        // [N, H, S, E]: zero rows [start_idx, end_idx) in each [N, H] plane.
        const auto row_bytes = ov::util::get_memory_size(elem_type, shape[3]);
        const bool dense_inner = strides[3] == elem_size;
        const bool dense_rows = dense_inner && (strides[2] == row_bytes);
        for (size_t n = 0; n < shape[0]; ++n) {
            for (size_t h = 0; h < shape[1]; ++h) {
                auto* plane_p = dst_p + n * strides[0] + h * strides[1];
                if (dense_rows) {
                    std::memset(plane_p + start_idx * strides[2], 0, count * row_bytes);
                } else {
                    for (size_t s = start_idx; s < end_idx; ++s) {
                        auto* row_p = plane_p + s * strides[2];
                        if (dense_inner) {
                            std::memset(row_p, 0, row_bytes);
                        } else {
                            for (size_t e = 0; e < shape[3]; ++e) {
                                std::memset(row_p + e * strides[3], 0, elem_size);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // axis == 3 ([N, H, E, S]): zero [start_idx, end_idx) along each [N, H, E] row.
    const auto slice_bytes = ov::util::get_memory_size(elem_type, count);
    const bool dense_inner = strides[3] == elem_size;
    for (size_t n = 0; n < shape[0]; ++n) {
        for (size_t h = 0; h < shape[1]; ++h) {
            for (size_t e = 0; e < shape[2]; ++e) {
                auto* row_p = dst_p + n * strides[0] + h * strides[1] + e * strides[2];
                if (dense_inner) {
                    std::memset(row_p + start_idx * elem_size, 0, slice_bytes);
                } else {
                    for (size_t s = start_idx; s < end_idx; ++s) {
                        std::memset(row_p + s * strides[3], 0, elem_size);
                    }
                }
            }
        }
    }
}

void ov::npuw::GQAInferRequest::copy_kv_cache_prefix(const ov::SoPtr<ov::ITensor>& src,
                                                     const ov::SoPtr<ov::ITensor>& dst,
                                                     size_t axis) {
    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type());
    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    OPENVINO_ASSERT(src_shape.size() == 4u && dst_shape.size() == 4u, "Expected rank-4 KV-cache tensors");
    OPENVINO_ASSERT(axis == 2 || axis == 3, "Unsupported dynamic KV-cache axis ", axis);
    OPENVINO_ASSERT(src_shape[0] == dst_shape[0] && src_shape[1] == dst_shape[1] &&
                    src_shape[axis == 2 ? 3 : 2] == dst_shape[axis == 2 ? 3 : 2]);
    if (src_shape[axis] == 0 || dst_shape[axis] == 0 || src->get_byte_size() == 0 || dst->get_byte_size() == 0) {
        return;
    }
    if (axis == 2) {
        if (src_shape[0] == 1u && src_shape[2] <= dst_shape[2]) {
            // Fast path for single-batch KV caches.
            ov::npuw::util::copy_by_planes(src, dst);
            return;
        }
        const auto* src_base = reinterpret_cast<const uint8_t*>(src->data());
        auto* dst_base = reinterpret_cast<uint8_t*>(dst->data());
        const auto& src_strides = src->get_strides();
        const auto& dst_strides = dst->get_strides();
        const size_t copy_rows = std::min(src_shape[2], dst_shape[2]);
        const auto elem_type = src->get_element_type();
        const size_t elem_size = elem_type.size();
        const size_t row_bytes = ov::util::get_memory_size(elem_type, src_shape[3]);
        const bool dense_inner = (src_strides[3] == elem_size) && (dst_strides[3] == elem_size);
        OPENVINO_ASSERT(dense_inner || elem_type.bitwidth() >= CHAR_BIT,
                        "Sub-byte tensors must have a dense innermost axis");
        const bool dense_rows = dense_inner && (src_strides[2] == row_bytes) && (dst_strides[2] == row_bytes);
        for (size_t n = 0; n < src_shape[0]; ++n) {
            for (size_t h = 0; h < src_shape[1]; ++h) {
                const auto* src_plane = src_base + n * src_strides[0] + h * src_strides[1];
                auto* dst_plane = dst_base + n * dst_strides[0] + h * dst_strides[1];
                if (dense_rows) {
                    std::copy_n(src_plane, copy_rows * row_bytes, dst_plane);
                } else {
                    for (size_t s = 0; s < copy_rows; ++s) {
                        const auto* src_row = src_plane + s * src_strides[2];
                        auto* dst_row = dst_plane + s * dst_strides[2];
                        if (dense_inner) {
                            std::copy_n(src_row, row_bytes, dst_row);
                        } else {
                            for (size_t e = 0; e < src_shape[3]; ++e) {
                                std::copy_n(src_row + e * src_strides[3], elem_size, dst_row + e * dst_strides[3]);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    // Axis 3 (transposed V-cache): copy each row's valid-length prefix, left-aligned.
    const auto* src_base = reinterpret_cast<const uint8_t*>(src->data());
    auto* dst_base = reinterpret_cast<uint8_t*>(dst->data());
    const auto& src_strides = src->get_strides();
    const auto& dst_strides = dst->get_strides();
    const auto elem_type = src->get_element_type();
    const size_t elem_size = elem_type.size();
    const size_t copy_elems = std::min(src_shape[3], dst_shape[3]);
    // Use the tensors' reported shape, not get_strides(): a ROI view's stride reflects
    // the parent's full row length, not the (possibly shorter) valid length.
    const size_t row_bytes = ov::util::get_memory_size(elem_type, copy_elems);
    const bool dense_inner = (src_strides[3] == elem_size) && (dst_strides[3] == elem_size);
    OPENVINO_ASSERT(dense_inner || elem_type.bitwidth() >= CHAR_BIT,
                    "Sub-byte tensors must have a dense innermost axis");
    for (size_t n = 0; n < src_shape[0]; ++n) {
        for (size_t h = 0; h < src_shape[1]; ++h) {
            for (size_t e = 0; e < src_shape[2]; ++e) {
                const auto* src_row = src_base + n * src_strides[0] + h * src_strides[1] + e * src_strides[2];
                auto* dst_row = dst_base + n * dst_strides[0] + h * dst_strides[1] + e * dst_strides[2];
                if (dense_inner) {
                    std::copy_n(src_row, row_bytes, dst_row);
                } else {
                    for (size_t s = 0; s < copy_elems; ++s) {
                        std::copy_n(src_row + s * src_strides[3], elem_size, dst_row + s * dst_strides[3]);
                    }
                }
            }
        }
    }
}

// Refreshes outer present_key/present_value tensors after infer(): copies the inner
// buffer's valid prefix into a dense tensor, or aliases it directly when the whole
// buffer is already valid and no copy is needed (see m_dynamic_kv_cache_output_aliased).
//
// Each output name is in one of 3 states across infer() calls: (1) never allocated yet,
// (2) aliased -- m_dynamic_kv_cache_output_tensors[name] IS the inner request's own live
// buffer (valid_len == capacity, nothing to exclude), or (3) private -- a separate,
// densely-shaped buffer holding just the valid prefix (valid_len < capacity). The state
// can flip either way between calls as valid_len/capacity change. Below,
// m_dynamic_kv_cache_output_aliased.erase(name) reports (via its return value) whether
// state (2) applied a moment ago: if so, the cached tensor is literally the inner
// buffer and must be discarded and freshly allocated rather than reused, since writing
// through it would corrupt the inner request's working buffer; otherwise it is already
// a private buffer and can simply be resized in place, keeping its identity stable for
// callers that cache the tensor pointer/object.
void ov::npuw::GQAInferRequest::refresh_present_tensors_locked() const {
    const auto& output_axes = m_compiled_model->m_dynamic_kv_cache_output_axes;
    if (output_axes.empty()) {
        return;
    }

    const auto& outer_outputs = m_compiled_model->outputs();
    const auto& present_to_total = m_compiled_model->m_present_to_total_seq_len_param_names;
    std::unordered_map<std::string, std::optional<size_t>> total_len_cache;
    for (const auto& kv : output_axes) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        const auto axis = kv.second;
        auto idx_it = m_outer_output_indices_by_name.find(name);
        if (idx_it == m_outer_output_indices_by_name.end()) {
            continue;
        }
        if (m_dynamic_kv_cache_output_externally_set.count(name) != 0) {
            // set_tensor() forwarded this exact buffer to the inner request (shape is
            // asserted to match its compiled capacity); the inner request already wrote
            // directly into it during infer(), nothing to copy.
            continue;
        }
        const auto inner_tensor = m_inner_request->get_tensor(map_port_locked(outer_outputs[idx_it->second]));
        const auto capacity = inner_tensor->get_shape().at(axis);

        // Present length = max(past_len, total_sequence_length), not just past_len (which
        // misses rows just appended). Present->past mapping comes from the GQA op's own
        // graph connections, not string rewriting (breaks for dot-style naming).
        // total_sequence_length is read independently of past_len -- the caller may
        // legitimately never have touched the past_key/value input at all (e.g. it
        // queries every output tensor up front, before any set_tensor()) and
        // total_sequence_length alone is still enough to answer accurately instead of
        // silently falling back to the full, un-copied capacity.
        std::optional<size_t> past_len;
        const auto& present_to_past = m_compiled_model->m_present_to_past_param_names;
        if (auto past_name_it = present_to_past.find(name); past_name_it != present_to_past.end()) {
            const auto& past_name = past_name_it->second;
            const auto& past_axes = m_compiled_model->m_dynamic_kv_cache_axes;
            auto past_axis_it = past_axes.find(past_name);
            auto past_it = m_dynamic_kv_cache_tensors.find(past_name);
            if (past_axis_it != past_axes.end() && past_it != m_dynamic_kv_cache_tensors.end()) {
                past_len = past_it->second->get_shape().at(past_axis_it->second);
            }
        }
        const std::string* total_param_name = nullptr;
        bool has_owning_total_param = false;
        if (auto total_it = present_to_total.find(name); total_it != present_to_total.end()) {
            total_param_name = &total_it->second;
            has_owning_total_param = true;
        } else if (m_compiled_model->m_imported_v0_meta && m_compiled_model->m_total_seq_len_param_name) {
            // Only legacy v0 blobs lack per-present mappings; never substitute another
            // layer's total when this layer's total_sequence_length was unresolved.
            total_param_name = &*m_compiled_model->m_total_seq_len_param_name;
        }
        std::optional<size_t> total_len;
        if (total_param_name) {
            auto [cache_it, inserted] = total_len_cache.emplace(*total_param_name, std::nullopt);
            if (inserted) {
                cache_it->second = read_total_sequence_length_locked(*total_param_name);
            }
            total_len = cache_it->second;
        }
        size_t valid_len = capacity;
        if (past_len || total_len) {
            valid_len = std::min<size_t>(capacity, std::max<size_t>(past_len.value_or(0u), total_len.value_or(0u)));
        }

        if (m_dynamic_kv_cache_output_caller_sized.count(name) != 0) {
            // The caller bound its own present buffer, shorter than the capacity, so the
            // inner model could not write into it: fill it here. Size to `valid_len` when
            // the paired past input was set OR an authoritative owning total_sequence_length
            // (> 0) was supplied; otherwise keep the caller's bound length.
            const auto& caller_tensor = m_dynamic_kv_cache_output_tensors.at(name);
            const auto bound_shape = caller_tensor->get_shape();
            const bool has_authoritative_total = has_owning_total_param && total_len && (*total_len > 0);
            const auto target_len =
                (past_len || has_authoritative_total) ? valid_len : std::min<size_t>(capacity, bound_shape.at(axis));
            auto target_shape = inner_tensor->get_shape();
            target_shape.at(axis) = target_len;
            if (bound_shape != target_shape) {
                // A tensor over the caller's own memory can shrink but not grow.
                try {
                    caller_tensor->set_shape(target_shape);
                } catch (const std::exception& ex) {
                    OPENVINO_THROW("GQA present output '",
                                   name,
                                   "' was bound with shape ",
                                   bound_shape,
                                   " and can't take the result shape ",
                                   target_shape,
                                   ": ",
                                   ex.what());
                }
            }
            if (target_len != 0) {
                ov::Coordinate begin(inner_tensor->get_shape().size(), 0);
                ov::Coordinate end(inner_tensor->get_shape());
                end.at(axis) = target_len;
                auto inner_view = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor._ptr, begin, end));
                ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_view, caller_tensor, axis);
            }
            continue;
        }

        if (valid_len == capacity) {
            // Whole buffer valid, no copy needed: alias the outer tensor onto the inner
            // buffer directly. NEVER set_shape() this entry while aliased -- it's the
            // inner request's own live working buffer.
            m_dynamic_kv_cache_output_tensors[name] = inner_tensor;
            m_dynamic_kv_cache_output_aliased.insert(name);
            continue;
        }

        auto out_shape = inner_tensor->get_shape();
        out_shape.at(axis) = valid_len;

        auto& outer_tensor = m_dynamic_kv_cache_output_tensors[name];
        const bool was_aliased = m_dynamic_kv_cache_output_aliased.erase(name) != 0;
        if (!outer_tensor || was_aliased) {
            // Never allocated, or aliased onto the inner tensor: allocate a fresh,
            // privately-owned buffer instead of resizing in place.
            //
            // Investigated using the inner model's own device context here (the same
            // remote/host-tensor mechanism as the weights bank, via
            // ov::npuw::util::allocMem()) instead of a plain host allocation. Measured
            // as a ~2x decode-throughput regression end-to-end: unlike weights (written
            // once, read many times), this buffer is rewritten by copy_kv_cache_prefix()
            // on every refresh, and repeated host-side writes into NPU-host-accessible
            // memory were far slower than into plain process memory. Kept as a plain
            // CPU allocation.
            outer_tensor = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor->get_element_type(), out_shape));
        } else if (outer_tensor->get_shape() != out_shape) {
            // Resize in place to keep this tensor's identity stable across calls (cached
            // IO-binding callers may hold onto the returned object/data pointer).
            outer_tensor->set_shape(out_shape);
        }

        // A strided ROI view over the inner buffer's valid prefix, only used internally
        // for copy_kv_cache_prefix -- never handed to the caller.
        ov::Coordinate begin(inner_tensor->get_shape().size(), 0);
        ov::Coordinate end(inner_tensor->get_shape());
        end.at(axis) = valid_len;
        auto inner_view = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor._ptr, begin, end));
        ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_view, outer_tensor, axis);
    }
}

ov::SoPtr<ov::ITensor> ov::npuw::GQAInferRequest::get_present_tensor_locked(const std::string& name) const {
    auto it = m_dynamic_kv_cache_output_tensors.find(name);
    if (it != m_dynamic_kv_cache_output_tensors.end()) {
        return it->second;
    }
    // infer() hasn't run yet; ORT/OVEP may query output tensors before the first infer().
    // Fall back to the inner request's raw tensor instead of hard-failing.
    GQA_TRACE("get_present_tensor_locked('"
              << name << "'): no refreshed tensor yet (infer() not called?), falling back to inner request tensor");
    const auto& outer_outputs = m_compiled_model->outputs();
    auto idx_it = m_outer_output_indices_by_name.find(name);
    OPENVINO_ASSERT(idx_it != m_outer_output_indices_by_name.end(), "GQA present output '", name, "' port not found");
    return m_inner_request->get_tensor(map_port_locked(outer_outputs[idx_it->second]));
}

ov::SoPtr<ov::ITensor> ov::npuw::GQAInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();

    const auto& name = port.get_node()->get_friendly_name();
    GQA_TRACE("GQAInferRequest::get_tensor(port='" << name << "')");
    if (m_compiled_model->m_dynamic_kv_cache_axes.count(name) != 0) {
        // The inner tensor is the static-capacity buffer, not what the caller set; hand
        // back the exact user-owned tensor instead.
        auto it = m_dynamic_kv_cache_tensors.find(name);
        if (it == m_dynamic_kv_cache_tensors.end()) {
            // get_tensor() before set_tensor() (IO-binding pattern): allocate a private
            // tensor. Dynamic dims are zeroed (static dims keep real extent), matching
            // intel_cpu's convention for a never-set dynamic tensor -- a full-capacity
            // shape would wrongly look "already populated". Caller must set_shape()
            // before writing.
            const auto& port_shape = port.get_partial_shape();
            ov::Shape private_shape;
            private_shape.reserve(port_shape.size());
            for (const auto& dim : port_shape) {
                private_shape.push_back(dim.is_static() ? dim.get_length() : 0u);
            }
            // Same reasoning as refresh_present_tensors_locked()'s fresh present buffer:
            // investigated device-context allocation here too, but kept as a plain CPU
            // allocation since the host-write path is what matters, not device-read
            // locality (see that function's comment for the measured regression).
            auto private_tensor = ov::SoPtr<ov::ITensor>(ov::make_tensor(port.get_element_type(), private_shape));
            it = m_dynamic_kv_cache_tensors.emplace(name, private_tensor).first;
            GQA_TRACE(
                "    -> no set_tensor() yet, allocated private fallback tensor, shape=" << private_tensor->get_shape());
        }
        GQA_TRACE("    -> returning previously set_tensor()'d user tensor, shape=" << it->second->get_shape());
        return it->second;
    }

    if (auto out_it = m_compiled_model->m_dynamic_kv_cache_output_axes.find(name);
        out_it != m_compiled_model->m_dynamic_kv_cache_output_axes.end()) {
        auto tensor = get_present_tensor_locked(name);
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

    // The caller may bind its own present buffer. One sized exactly to the compiled
    // capacity is handed straight to the inner request. A shorter one cannot be: the inner
    // request is bound to a STATIC compiled model whose set_tensor() stores whatever it's
    // given with zero shape validation, yet it can only ever produce its one compiled
    // shape. Such a tensor stays the outer-facing one and is filled from the inner buffer
    // after every infer() -- see refresh_present_tensors_locked().
    if (auto axis_it = m_compiled_model->m_dynamic_kv_cache_output_axes.find(name);
        axis_it != m_compiled_model->m_dynamic_kv_cache_output_axes.end()) {
        const auto axis = axis_it->second;
        const auto& inner_port = map_port_locked(port);
        const auto inner_shape = inner_port.get_shape();
        const auto capacity = inner_shape.at(axis);
        OPENVINO_ASSERT(tensor->get_shape().size() == inner_shape.size(),
                        "GQA present output '",
                        name,
                        "' shape ",
                        tensor->get_shape(),
                        " does not match the rank of the compiled static shape ",
                        inner_shape);
        const auto requested_len = tensor->get_shape().at(axis);
        auto expected_shape = inner_shape;
        expected_shape.at(axis) = requested_len;
        OPENVINO_ASSERT(
            tensor->get_element_type() == inner_port.get_element_type() && tensor->get_shape() == expected_shape,
            "GQA present output '",
            name,
            "' shape ",
            tensor->get_shape(),
            " must match the compiled element type and non-capacity dimensions of ",
            inner_shape);
        OPENVINO_ASSERT(requested_len <= capacity,
                        "GQA present output '",
                        name,
                        "' length ",
                        requested_len,
                        " exceeds the static capacity (",
                        capacity,
                        ") it was compiled with");
        if (m_compiled_model->m_rolling_kv_cache_outputs.count(name) != 0) {
            OPENVINO_ASSERT(requested_len == capacity,
                            "Rolling GQA present output '",
                            name,
                            "' length ",
                            requested_len,
                            " does not match compiled ring capacity (",
                            capacity,
                            ")");
        }
        if (requested_len == capacity) {
            GQA_TRACE("    -> full-capacity present output, forwarding to inner request and marking externally owned");
            m_inner_request->set_tensor(inner_port, tensor);
            m_dynamic_kv_cache_output_tensors[name] = tensor;
            m_dynamic_kv_cache_output_externally_set.insert(name);
            m_dynamic_kv_cache_output_caller_sized.erase(name);
            return;
        }
        GQA_TRACE("    -> present output shorter than capacity (" << requested_len << " < " << capacity
                                                                  << "), will be filled after infer()");
        if (m_dynamic_kv_cache_output_externally_set.erase(name) != 0) {
            // The inner port still holds the caller's previous full-capacity buffer; give
            // it storage of its own again.
            m_inner_request->set_tensor(
                inner_port,
                ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_port.get_element_type(), inner_shape)));
        }
        m_dynamic_kv_cache_output_aliased.erase(name);
        m_dynamic_kv_cache_output_tensors[name] = tensor;
        m_dynamic_kv_cache_output_caller_sized.insert(name);
        return;
    }

    const auto& dynamic_axes = m_compiled_model->m_dynamic_kv_cache_axes;
    auto it = dynamic_axes.find(name);
    if (it == dynamic_axes.end()) {
        GQA_TRACE("    -> not a dynamic-axis input, forwarding to inner request as-is");
        m_inner_request->set_tensor(map_port_locked(port), tensor);
        return;
    }

    // If the caller's tensor is EXACTLY the compiled static capacity, there's no prefix
    // to carve out: alias the inner request directly onto it and skip the copy.
    // Otherwise defer padding allocation and the prefix copy to infer() time.
    const auto axis = it->second;
    const auto& inner_port = map_port_locked(port);
    const auto inner_shape = inner_port.get_shape();
    OPENVINO_ASSERT(tensor->get_shape().size() == inner_shape.size(),
                    "GQA input '",
                    name,
                    "' shape ",
                    tensor->get_shape(),
                    " does not match the rank of the compiled static shape ",
                    inner_shape);
    const auto requested_len = tensor->get_shape().at(axis);
    const auto capacity = inner_shape.at(axis);
    GQA_TRACE("    -> dynamic-axis input, axis=" << axis << " requested_len=" << requested_len
                                                 << " capacity=" << capacity << " inner_tensor_shape=" << inner_shape);
    auto expected_shape = inner_shape;
    expected_shape.at(axis) = requested_len;
    OPENVINO_ASSERT(
        tensor->get_element_type() == inner_port.get_element_type() && tensor->get_shape() == expected_shape,
        "GQA input '",
        name,
        "' must match the compiled element type and non-capacity dimensions");
    OPENVINO_ASSERT(requested_len <= capacity,
                    "GQA KV-cache '",
                    name,
                    "' length ",
                    requested_len,
                    " exceeds the static capacity (",
                    capacity,
                    ") it was compiled with");
    if (m_compiled_model->m_rolling_kv_cache_inputs.count(name) != 0) {
        OPENVINO_ASSERT(requested_len == capacity,
                        "Rolling GQA KV-cache '",
                        name,
                        "' length ",
                        requested_len,
                        " does not match compiled ring capacity (",
                        capacity,
                        "); refusing to pad and alter eviction semantics");
    }
    if (requested_len == capacity) {
        m_inner_request->set_tensor(inner_port, tensor);
        m_dynamic_kv_cache_private_buffers.erase(name);
        m_dynamic_kv_cache_private_dirty_lens.erase(name);
        m_dynamic_kv_cache_tensors[name] = tensor;
        GQA_TRACE("    -> requested_len == capacity, aliased inner request tensor directly (no copy)");
        return;
    }
    // Not copied here: the caller may keep writing into `tensor` until infer(); only
    // sync_dynamic_kv_cache_tensors_locked() is guaranteed to see live content.
    m_dynamic_kv_cache_tensors[name] = tensor;
    GQA_TRACE("    -> stored user tensor reference for later sync at infer() time");
}

void ov::npuw::GQAInferRequest::sync_dynamic_kv_cache_tensors_locked() const {
    const auto& outer_inputs = m_compiled_model->inputs();
    for (const auto& kv : m_compiled_model->m_dynamic_kv_cache_axes) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        const auto axis = kv.second;
        auto tensor_it = m_dynamic_kv_cache_tensors.find(name);
        auto idx_it = m_outer_input_indices_by_name.find(name);
        if (idx_it == m_outer_input_indices_by_name.end()) {
            continue;
        }
        const auto& inner_port = map_port_locked(outer_inputs[idx_it->second]);
        const auto inner_shape = inner_port.get_shape();
        // Re-check here: the tensor can still grow between set_tensor() (which checked
        // <= capacity at the time) and infer() -- e.g. a private fallback from
        // get_tensor() followed by set_shape(), or a caller tensor reshaped afterwards.
        // copy_by_planes() (axis 2) sizes each plane from the source, so an unchecked
        // over-capacity tensor here would write past the end of the static buffer.
        if (tensor_it != m_dynamic_kv_cache_tensors.end()) {
            OPENVINO_ASSERT(tensor_it->second->get_shape().size() == inner_shape.size(),
                            "GQA input '",
                            name,
                            "' shape ",
                            tensor_it->second->get_shape(),
                            " does not match the rank of the compiled static shape ",
                            inner_shape);
        }
        const auto src_len =
            tensor_it == m_dynamic_kv_cache_tensors.end() ? 0u : tensor_it->second->get_shape().at(axis);
        const auto capacity = inner_shape.at(axis);
        OPENVINO_ASSERT(src_len <= capacity,
                        "GQA KV-cache '",
                        name,
                        "' length ",
                        src_len,
                        " exceeds the static capacity (",
                        capacity,
                        ") it was compiled with");
        if (tensor_it != m_dynamic_kv_cache_tensors.end() &&
            m_compiled_model->m_rolling_kv_cache_inputs.count(name) != 0) {
            OPENVINO_ASSERT(src_len == capacity,
                            "Rolling GQA KV-cache '",
                            name,
                            "' length ",
                            src_len,
                            " does not match compiled ring capacity (",
                            capacity,
                            "); refusing to pad and alter eviction semantics");
        }
        if (tensor_it != m_dynamic_kv_cache_tensors.end()) {
            auto expected_shape = inner_shape;
            expected_shape.at(axis) = src_len;
            OPENVINO_ASSERT(tensor_it->second->get_element_type() == inner_port.get_element_type() &&
                                tensor_it->second->get_shape() == expected_shape,
                            "GQA input '",
                            name,
                            "' must match the compiled element type and non-capacity dimensions");
            if (src_len == capacity) {
                m_inner_request->set_tensor(inner_port, tensor_it->second);
                m_dynamic_kv_cache_private_buffers.erase(name);
                m_dynamic_kv_cache_private_dirty_lens.erase(name);
                continue;
            }
        }
        auto& private_buffer = m_dynamic_kv_cache_private_buffers[name];
        auto& dirty_len = m_dynamic_kv_cache_private_dirty_lens[name];
        if (!private_buffer) {
            private_buffer = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_port.get_element_type(), inner_shape));
            if (private_buffer->get_byte_size() != 0) {
                std::memset(private_buffer->data(), 0, private_buffer->get_byte_size());
            }
            dirty_len = 0;
        } else if (src_len < dirty_len) {
            zero_kv_cache_range(private_buffer, axis, src_len, dirty_len);
        }
        m_inner_request->set_tensor(inner_port, private_buffer);
        if (tensor_it != m_dynamic_kv_cache_tensors.end() && src_len != 0) {
            ov::npuw::GQAInferRequest::copy_kv_cache_prefix(tensor_it->second, private_buffer, axis);
        }
        dirty_len = src_len;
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

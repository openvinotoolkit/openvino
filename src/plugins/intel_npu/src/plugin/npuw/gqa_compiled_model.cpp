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
#include <limits>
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
#include "npuw_transformations/decompose_mla.hpp"
#include "npuw_transformations/drop_zp_subtract.hpp"
#include "npuw_transformations/fold_scalar_dq.hpp"
#include "npuw_transformations/reshape_to_static_gqa.hpp"
#include "npuw_transformations/untangle_dq_scale.hpp"
#include "openvino/core/descriptor/tensor.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "orc.hpp"
#include "orc/schema_npuw.hpp"
#include "serialization.hpp"
#include "transformations/op_conversions/convert_scatter_nd_update15_downgrade.hpp"
#include "transformations/op_conversions/convert_squeeze15_downgrade.hpp"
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

constexpr int64_t max_unfolded_cache_length = 8192;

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
        if (max_seq_length > max_unfolded_cache_length && !transposed_value_tensors) {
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

// Visits every element of an integral tensor as int64_t without heap allocation for continuous tensors.
template <typename Fn>
bool for_each_int_tensor_value(const ov::SoPtr<ov::ITensor>& tensor, Fn&& fn) {
    if (!tensor) {
        return false;
    }
    const auto count = ov::shape_size(tensor->get_shape());
    if (count == 0) {
        return true;
    }
    ov::SoPtr<ov::ITensor> contiguous = tensor;
    if (!tensor->is_continuous()) {
        contiguous = ov::get_tensor_impl(ov::Tensor(tensor->get_element_type(), tensor->get_shape()));
        tensor->copy_to(contiguous._ptr);
    }
    const auto visit = [&](const auto* data) {
        for (size_t i = 0; i < count; ++i) {
            fn(i, static_cast<int64_t>(data[i]));
        }
        return true;
    };
    switch (contiguous->get_element_type()) {
    case ov::element::i8:
        return visit(contiguous->data<const int8_t>());
    case ov::element::i16:
        return visit(contiguous->data<const int16_t>());
    case ov::element::i32:
        return visit(contiguous->data<const int32_t>());
    case ov::element::i64:
        return visit(contiguous->data<const int64_t>());
    case ov::element::u8:
        return visit(contiguous->data<const uint8_t>());
    case ov::element::u16:
        return visit(contiguous->data<const uint16_t>());
    case ov::element::u32:
        return visit(contiguous->data<const uint32_t>());
    case ov::element::u64: {
        const auto* data = contiguous->data<const uint64_t>();
        for (size_t i = 0; i < count; ++i) {
            OPENVINO_ASSERT(data[i] <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                            "Integer tensor value ",
                            data[i],
                            " overflows int64");
            fn(i, static_cast<int64_t>(data[i]));
        }
        return true;
    }
    default:
        return false;
    }
}

std::optional<int64_t> read_single_int_tensor_value(const ov::SoPtr<ov::ITensor>& tensor) {
    if (!tensor || ov::shape_size(tensor->get_shape()) != 1) {
        return std::nullopt;
    }
    int64_t value = 0;
    if (!for_each_int_tensor_value(tensor, [&](size_t, int64_t v) {
            value = v;
        })) {
        return std::nullopt;
    }
    return value;
}

// Zeroes rows [from_len, to_len) along `axis` (2 or 3) of a contiguous private host buffer.
void zero_kv_cache_tail(const ov::SoPtr<ov::ITensor>& dst, size_t axis, size_t from_len, size_t to_len) {
    if (from_len >= to_len || dst->get_byte_size() == 0u) {
        return;
    }
    const auto& shape = dst->get_shape();
    OPENVINO_ASSERT(shape.size() == 4u && (axis == 2 || axis == 3));
    const auto end_len = std::min(to_len, shape[axis]);
    if (from_len >= end_len) {
        return;
    }
    const auto& strides = dst->get_strides();
    const auto& elem_type = dst->get_element_type();
    auto* dst_p = reinterpret_cast<uint8_t*>(dst->data());
    if (axis == 2) {
        const auto row_bytes = ov::util::get_memory_size(elem_type, shape[3]);
        const auto tail_bytes = row_bytes * (end_len - from_len);
        const auto offset_bytes = from_len * strides[2];
        for (size_t b = 0; b < shape[0]; ++b) {
            for (size_t h = 0; h < shape[1]; ++h) {
                std::memset(dst_p + b * strides[0] + h * strides[1] + offset_bytes, 0, tail_bytes);
            }
        }
        return;
    }
    const auto tail_bytes = ov::util::get_memory_size(elem_type, end_len - from_len);
    const auto offset_bytes = ov::util::get_memory_size(elem_type, from_len);
    for (size_t b = 0; b < shape[0]; ++b) {
        for (size_t h = 0; h < shape[1]; ++h) {
            for (size_t r = 0; r < shape[2]; ++r) {
                std::memset(dst_p + b * strides[0] + h * strides[1] + r * strides[2] + offset_bytes, 0, tail_bytes);
            }
        }
    }
}

// Traces a GQA KV input back to its Parameter through shape-preserving Converts and,
// when allow_transpose_v is true, at most one {0,1,3,2} Transpose.
std::shared_ptr<ov::op::v0::Parameter> direct_gqa_kv_parameter(std::shared_ptr<ov::Node> node, bool allow_transpose_v) {
    bool used_transpose = false;
    while (node) {
        if (auto param = ov::as_type_ptr<ov::op::v0::Parameter>(node)) {
            return param;
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            node = node->input_value(0).get_node_shared_ptr();
            continue;
        }
        if (allow_transpose_v && !used_transpose) {
            if (auto trans = ov::as_type_ptr<ov::op::v1::Transpose>(node)) {
                if (auto perm = ov::util::get_constant_from_source(trans->input_value(1))) {
                    if (perm->cast_vector<int64_t>() == std::vector<int64_t>{0, 1, 3, 2}) {
                        used_transpose = true;
                        node = trans->input_value(0).get_node_shared_ptr();
                        continue;
                    }
                }
            }
        }
        return nullptr;
    }
    return nullptr;
}

bool has_mla_ops(const std::shared_ptr<const ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::MultiHeadLatentAttention>(node)) {
            return true;
        }
    }
    return false;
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

    // Reshape dynamic KV-cache / static-L MLA growth headroom to fixed static capacity.
    std::shared_ptr<ov::Model> compiled_model = model;
    std::unordered_map<std::string, size_t> dynamic_kv_cache_axes;
    uint32_t effective_max_context_len = cfg_get<::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN>(properties);
    uint32_t effective_sliding_window_size = 0;
    uint32_t effective_sliding_window_headroom = 0;

    const auto ctx_key = std::string(::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN::key());
    std::optional<size_t> explicit_max_ctx = gqa_ctx_len_env_override();
    if (!explicit_max_ctx && properties.count(ctx_key)) {
        explicit_max_ctx = static_cast<size_t>(properties.at(ctx_key).as<uint32_t>());
    }
    const size_t max_seq_len = explicit_max_ctx.value_or(effective_max_context_len);

    std::vector<std::optional<ov::npuw::MLANodePlan>> outer_mla_plans;
    bool needs_mla_reshape = false;
    bool has_validated_mla = false;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto mla = ov::as_type_ptr<ov::op::internal::MultiHeadLatentAttention>(node)) {
            auto plan = ov::npuw::analyze_mla_node(mla, explicit_max_ctx, max_seq_len);
            if (plan.has_value()) {
                has_validated_mla = true;
                needs_mla_reshape = needs_mla_reshape || plan->needs_past_reshape;
            }
            outer_mla_plans.push_back(std::move(plan));
        }
    }

    if (has_dynamic_max_seq_len(model) || needs_mla_reshape) {
        effective_max_context_len = static_cast<uint32_t>(max_seq_len);
        compiled_model = model->clone();
        const auto sliding_window_size = resolve_default_sliding_window_size(properties);
        effective_sliding_window_size = static_cast<uint32_t>(sliding_window_size.value_or(0));
        const auto sliding_window_headroom = resolve_sliding_window_headroom(properties);
        effective_sliding_window_headroom =
            static_cast<uint32_t>(sliding_window_headroom.value_or(::intel_npu::NPUW_LLM_SWA_HEADROOM::defaultValue()));
        // Prefill and generate may share sliding KV buffers, so generate must also fit a prefill chunk.
        ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(max_seq_len,
                                                           sliding_window_size,
                                                           sliding_window_headroom,
                                                           explicit_max_ctx);
        reshape_to_static_gqa.run_on_model(compiled_model);
        dynamic_kv_cache_axes = reshape_to_static_gqa.dynamic_kv_cache_axes();
    }

    const auto unfold_key = std::string(::intel_npu::NPUW_UNFOLD_IREQS::key());
    if (!outer_mla_plans.empty() && stage == GQAModelStage::GENERATE && !properties.count(unfold_key)) {
        // MLA values are untransposed. An unspecialized cache can still reach its upper bound at runtime.
        using Inputs = ov::op::internal::MultiHeadLatentAttentionInputs;
        for (const auto& op : compiled_model->get_ordered_ops()) {
            if (const auto mla = ov::as_type_ptr<ov::op::internal::MultiHeadLatentAttention>(op);
                mla && mla->has_past()) {
                const auto& past = mla->get_input_partial_shape(static_cast<size_t>(Inputs::PAST_KV));
                if (past.rank().is_dynamic() ||
                    (past.rank() == 4 && past[2].get_interval().get_max_val() > max_unfolded_cache_length)) {
                    prepared_properties[unfold_key] = "NO";
                    LOG_INFO("Disabling NPUW_UNFOLD_IREQS for MLA decode with latent cache shape " << past);
                    break;
                }
            }
        }
    }

    // Lower ONLY wrapper-validated MLA nodes to fixed-capacity static graphs so every
    // lowered node is validated by GQAInferRequest before scatter/device execution.
    std::vector<MLALayerSpec> mla_layer_specs;
    if (has_validated_mla) {
        if (compiled_model == model) {
            compiled_model = model->clone();
        }
        std::unordered_set<const ov::Node*> validated_mla_nodes;
        size_t mla_idx = 0;
        for (const auto& node : compiled_model->get_ordered_ops()) {
            if (auto mla = ov::as_type_ptr<ov::op::internal::MultiHeadLatentAttention>(node)) {
                OPENVINO_ASSERT(mla_idx < outer_mla_plans.size());
                const auto& plan_opt = outer_mla_plans[mla_idx++];
                if (!plan_opt.has_value()) {
                    continue;
                }
                const auto& plan = *plan_opt;
                MLALayerSpec spec;
                spec.op_name = plan.op_name;
                spec.seqlens_k_param_name = plan.seqlens_k_param_name;
                spec.const_seqlens_k = plan.const_seqlens_k;
                spec.total_seq_len_param_name = plan.total_seq_len_param_name;
                spec.const_total_seq_len = plan.const_total_seq_len;
                spec.past_kv_param_name = plan.past_kv_param_name;
                if (mla->get_output_size() > 1) {
                    for (const auto& target : mla->output(1).get_target_inputs()) {
                        if (auto res = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this())) {
                            spec.present_kv_result_names.push_back(res->get_friendly_name());
                        }
                    }
                }
                spec.has_past = plan.has_past;
                spec.past_is_dynamic =
                    plan.past_kv_param_name.has_value() && dynamic_kv_cache_axes.count(*plan.past_kv_param_name) != 0;
                spec.outer_past_len = plan.outer_past_len;
                spec.batch_size = plan.batch_size;
                spec.seq_len = plan.seq_len;
                spec.capacity = plan.target_capacity;
                validated_mla_nodes.insert(mla.get());
                mla_layer_specs.push_back(std::move(spec));
            }
        }
        if (!validated_mla_nodes.empty()) {
            ov::pass::Manager manager("npuw-mla-decompose");
            auto pass = manager.register_pass<ov::npuw::MultiHeadLatentAttentionDecomposition>();
            pass->set_callback([&validated_mla_nodes](const std::shared_ptr<const ov::Node>& node) {
                return validated_mla_nodes.count(node.get()) == 0;
            });
            // Keep common MLA decomposition at opset v15; downgrade locally for NPU compiler compatibility.
            manager.register_pass<ov::pass::ConvertSqueeze15ToSqueeze0>();
            manager.register_pass<ov::pass::ConvertScatterNDUpdate15ToScatterNDUpdate3>();
            manager.run_passes(compiled_model);
            compiled_model->validate_nodes_and_infer_types();
        }
    }

    return {model,
            compiled_model,
            std::move(prepared_properties),
            std::move(dynamic_kv_cache_axes),
            effective_max_context_len,
            effective_sliding_window_size,
            effective_sliding_window_headroom,
            std::move(mla_layer_specs)};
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

std::vector<std::shared_ptr<ov::op::internal::MultiHeadLatentAttention>> find_all_mla_ops(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::MultiHeadLatentAttention;
    std::vector<std::shared_ptr<MultiHeadLatentAttention>> result;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto mla = ov::as_type_ptr<MultiHeadLatentAttention>(node)) {
            result.push_back(std::move(mla));
        }
    }
    return result;
}

std::unordered_map<std::string, size_t> find_present_to_const_total_seq_len(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttentionInputs;
    using ov::op::internal::MultiHeadLatentAttentionInputs;
    std::unordered_map<std::string, size_t> result;

    auto record_const_total = [&](const ov::Output<ov::Node>& total_out, const ov::Output<ov::Node>& present_out) {
        auto total_const = ov::util::get_constant_from_source(total_out);
        auto present_result = ov::npuw::util::trace_forward_to_result(present_out);
        if (!total_const || !present_result) {
            return;
        }
        const auto values = total_const->cast_vector<int64_t>();
        if (!values.empty() && values.front() >= 0) {
            result.emplace(present_result->get_friendly_name(), static_cast<size_t>(values.front()));
        }
    };

    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        const auto total_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
        if (gqa->get_input_size() <= total_idx) {
            continue;
        }
        for (size_t output_idx : {1u, 2u}) {
            if (gqa->get_output_size() > output_idx) {
                record_const_total(gqa->input_value(total_idx), gqa->output(output_idx));
            }
        }
    }
    for (const auto& mla : find_all_mla_ops(model)) {
        const auto total_idx = static_cast<size_t>(MultiHeadLatentAttentionInputs::TOTAL_SEQUENCE_LENGTH);
        if (mla->get_input_size() <= total_idx || mla->get_output_size() <= 1) {
            continue;
        }
        auto total_const = ov::util::get_constant_from_source(mla->input_value(total_idx));
        if (!total_const) {
            continue;
        }
        const auto values = total_const->cast_vector<int64_t>();
        if (values.empty() || values.front() < 0) {
            continue;
        }
        for (const auto& target : mla->output(1).get_target_inputs()) {
            if (auto present_result = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this())) {
                result.emplace(present_result->get_friendly_name(), static_cast<size_t>(values.front()));
            }
        }
    }
    return result;
}

// Discovers dynamic / padded present KV outputs directly from GQA and MLA op ports (no name
// assumptions), merged with the legacy name-based scan for GQA fallback. Static fixed-capacity
// MLA caches whose past was not reshaped are excluded so they return directly at full capacity.
std::unordered_map<std::string, size_t> find_dynamic_kv_cache_output_axes_from_model(
    const std::shared_ptr<const ov::Model>& model,
    const std::vector<ov::Output<const ov::Node>>& outer_outputs,
    const std::unordered_map<std::string, size_t>& dynamic_kv_cache_axes) {
    using ov::op::internal::GroupQueryAttentionInputs;
    using ov::op::internal::MultiHeadLatentAttentionInputs;

    auto result = ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(outer_outputs);

    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        static constexpr std::pair<size_t, GroupQueryAttentionInputs> kPresentPastPairs[] = {
            {1, GroupQueryAttentionInputs::PAST_KEY},
            {2, GroupQueryAttentionInputs::PAST_VALUE},
        };
        for (const auto& [output_idx, past_input] : kPresentPastPairs) {
            const auto past_idx = static_cast<size_t>(past_input);
            if (gqa->get_output_size() <= output_idx || gqa->get_input_size() <= past_idx) {
                continue;
            }
            auto present_result = ov::npuw::util::trace_forward_to_result(gqa->output(output_idx));
            if (!present_result) {
                continue;
            }
            auto past_param = direct_gqa_kv_parameter(gqa->input_value(past_idx).get_node_shared_ptr(),
                                                      past_input == GroupQueryAttentionInputs::PAST_VALUE);
            if (past_param && dynamic_kv_cache_axes.count(past_param->get_friendly_name()) == 0) {
                continue;
            }
            const auto& out_ps = present_result->get_output_partial_shape(0);
            if (auto axis = ov::npuw::util::find_single_dynamic_axis(out_ps);
                axis && ov::npuw::util::is_supported_kv_cache_capacity_axis(*axis, out_ps.size())) {
                result.emplace(present_result->get_friendly_name(), *axis);
            }
        }
    }

    for (const auto& mla : find_all_mla_ops(model)) {
        if (mla->get_output_size() <= 1 || !mla->has_past()) {
            continue;
        }
        const auto past_idx = static_cast<size_t>(MultiHeadLatentAttentionInputs::PAST_KV);
        auto past_param = ov::as_type_ptr<ov::op::v0::Parameter>(mla->input_value(past_idx).get_node_shared_ptr());
        const bool past_managed = past_param && dynamic_kv_cache_axes.count(past_param->get_friendly_name()) != 0;
        for (const auto& target : mla->output(1).get_target_inputs()) {
            auto present_result = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this());
            if (!present_result) {
                continue;
            }
            if (!past_managed) {
                result.erase(present_result->get_friendly_name());
                continue;
            }
            const auto& out_ps = present_result->get_output_partial_shape(0);
            if (out_ps.rank().is_static() && out_ps.size() == 4) {
                result.emplace(present_result->get_friendly_name(), 2u);
            }
        }
        if (!past_managed) {
            if (auto traced = ov::npuw::util::trace_forward_to_result(mla->output(1))) {
                result.erase(traced->get_friendly_name());
            }
        }
    }

    return result;
}

}  // namespace

bool ov::npuw::GQACompiledModel::supports(const std::shared_ptr<const ov::Model>& model) {
    if (has_mla_ops(model)) {
        return true;
    }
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
    using ov::op::internal::MultiHeadLatentAttention;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto mla = ov::as_type_ptr<MultiHeadLatentAttention>(node)) {
            if (auto plan = ov::npuw::analyze_mla_node(mla,
                                                       std::nullopt,
                                                       ::intel_npu::NPUW_LLM_MAX_CONTEXT_LEN::defaultValue());
                plan && plan->past_is_dynamic) {
                return true;
            }
            continue;
        }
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
    using ov::op::internal::MultiHeadLatentAttentionInputs;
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
            auto past_param = direct_gqa_kv_parameter(gqa->input_value(past_idx).get_node_shared_ptr(),
                                                      past_input == GroupQueryAttentionInputs::PAST_VALUE);
            auto present_result = ov::npuw::util::trace_forward_to_result(gqa->output(output_idx));
            if (!past_param || !present_result) {
                continue;
            }
            result.emplace(present_result->get_friendly_name(), past_param->get_friendly_name());
        }
    }
    for (const auto& mla : find_all_mla_ops(model)) {
        if (!mla->has_past() || mla->get_output_size() <= 1) {
            continue;
        }
        const auto past_idx = static_cast<size_t>(MultiHeadLatentAttentionInputs::PAST_KV);
        auto past_param = ov::as_type_ptr<ov::op::v0::Parameter>(mla->input_value(past_idx).get_node_shared_ptr());
        if (!past_param) {
            continue;
        }
        for (const auto& target : mla->output(1).get_target_inputs()) {
            if (auto present_result = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this())) {
                result.emplace(present_result->get_friendly_name(), past_param->get_friendly_name());
            }
        }
    }
    return result;
}

std::unordered_map<std::string, std::string> ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(
    const std::shared_ptr<const ov::Model>& model) {
    using ov::op::internal::GroupQueryAttentionInputs;
    using ov::op::internal::MultiHeadLatentAttentionInputs;
    std::unordered_map<std::string, std::string> result;
    for (const auto& gqa : find_all_valid_gqa_ops(model)) {
        const auto total_idx = static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
        if (gqa->get_input_size() <= total_idx) {
            continue;
        }
        auto total_param =
            ov::npuw::util::trace_back_length_parameter(gqa->input_value(total_idx).get_node_shared_ptr(), 1);
        if (!total_param) {
            continue;
        }
        for (size_t output_idx : {1u, 2u}) {
            if (gqa->get_output_size() <= output_idx) {
                continue;
            }
            if (auto present_result = ov::npuw::util::trace_forward_to_result(gqa->output(output_idx))) {
                result.emplace(present_result->get_friendly_name(), total_param->get_friendly_name());
            }
        }
    }
    for (const auto& mla : find_all_mla_ops(model)) {
        const auto total_idx = static_cast<size_t>(MultiHeadLatentAttentionInputs::TOTAL_SEQUENCE_LENGTH);
        if (mla->get_input_size() <= total_idx || mla->get_output_size() <= 1) {
            continue;
        }
        auto total_param =
            ov::npuw::util::trace_back_length_parameter(mla->input_value(total_idx).get_node_shared_ptr(), 1);
        if (!total_param) {
            continue;
        }
        for (const auto& target : mla->output(1).get_target_inputs()) {
            if (auto present_result = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this())) {
                result.emplace(present_result->get_friendly_name(), total_param->get_friendly_name());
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
      m_mla_layer_specs(std::move(prepared.mla_layer_specs)),
      m_effective_max_context_len(prepared.effective_max_context_len),
      m_effective_sliding_window_length(prepared.effective_sliding_window_length),
      m_effective_sliding_window_headroom(prepared.effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
    m_dynamic_kv_cache_output_axes =
        find_dynamic_kv_cache_output_axes_from_model(m_outer_model, outputs(), m_dynamic_kv_cache_axes);
    m_total_seq_len_param_name = find_total_sequence_length_param_name(m_outer_model);
    m_present_to_past_param_names = find_present_to_past_param_names(m_outer_model);
    m_present_to_total_seq_len_param_names = find_present_to_total_seq_len_param_names(m_outer_model);
    m_present_to_const_total_seq_len = find_present_to_const_total_seq_len(m_outer_model);
}

// Used by import_model() to wrap a deserialized inner compiled model with the rebuilt
// outer model, so a cache hit produces a fully functional GQACompiledModel.
ov::npuw::GQACompiledModel::GQACompiledModel(
    const std::shared_ptr<ov::Model>& outer_model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    std::shared_ptr<ov::npuw::ICompiledModel> inner_compiled_model,
    std::unordered_map<std::string, size_t> dynamic_kv_cache_axes,
    std::unordered_map<std::string, size_t> dynamic_kv_cache_output_axes,
    uint32_t effective_max_context_len,
    uint32_t effective_sliding_window_length,
    uint32_t effective_sliding_window_headroom,
    std::optional<std::string> total_seq_len_param_name,
    std::unordered_map<std::string, std::string> present_to_past_param_names,
    std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names,
    std::unordered_map<std::string, size_t> present_to_const_total_seq_len,
    std::vector<MLALayerSpec> mla_layer_specs)
    : ov::npuw::ICompiledModel(outer_model, plugin),
      m_inner_compiled_model(std::move(inner_compiled_model)),
      m_outer_model(outer_model),
      m_dynamic_kv_cache_axes(std::move(dynamic_kv_cache_axes)),
      m_dynamic_kv_cache_output_axes(std::move(dynamic_kv_cache_output_axes)),
      m_total_seq_len_param_name(std::move(total_seq_len_param_name)),
      m_present_to_past_param_names(std::move(present_to_past_param_names)),
      m_present_to_total_seq_len_param_names(std::move(present_to_total_seq_len_param_names)),
      m_present_to_const_total_seq_len(std::move(present_to_const_total_seq_len)),
      m_mla_layer_specs(std::move(mla_layer_specs)),
      m_effective_max_context_len(effective_max_context_len),
      m_effective_sliding_window_length(effective_sliding_window_length),
      m_effective_sliding_window_headroom(effective_sliding_window_headroom) {
    OPENVINO_ASSERT(m_inner_compiled_model != nullptr, "GQACompiledModel requires a valid inner compiled model");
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

    // Keep legacy ORC v0 whenever v0 import reconstructs identical metadata; emit v1
    // whenever MLA specs, explicit output-axis overrides (including unvalidated dynamic
    // MLA with named present.*), constant totals, or per-output totals would differ.
    auto outer_inputs = inputs();
    auto outer_outputs = outputs();
    const bool present_totals_differ_from_legacy_v0 =
        std::any_of(m_present_to_total_seq_len_param_names.begin(),
                    m_present_to_total_seq_len_param_names.end(),
                    [&](const auto& entry) {
                        return !m_total_seq_len_param_name.has_value() || entry.second != *m_total_seq_len_param_name;
                    });
    const bool needs_v1 = !m_mla_layer_specs.empty() || !m_present_to_const_total_seq_len.empty() ||
                          present_totals_differ_from_legacy_v0 ||
                          m_dynamic_kv_cache_output_axes != find_dynamic_kv_cache_output_axes(outer_outputs);
    const ov::npuw::orc::Version export_version = needs_v1 ? kOrcVersion : 0u;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    ov::npuw::orc::with_section(stream, kOrcType, export_version, 0u, [&] {
        ov::npuw::orc::with_leaf_section(stream, ov::npuw::orc::META_SECTION_TYPE, 0u, [&] {
            auto meta_stream = ov::npuw::orc::Stream::writer(stream);
            GQACompiledModel::write_port_list(meta_stream, outer_inputs);
            GQACompiledModel::write_port_list(meta_stream, outer_outputs);
            meta_stream & m_dynamic_kv_cache_axes;
            meta_stream & m_effective_max_context_len;
            meta_stream & m_effective_sliding_window_length;
            meta_stream & m_effective_sliding_window_headroom;
            meta_stream & m_total_seq_len_param_name;
            meta_stream & m_present_to_past_param_names;
            if (export_version >= 1u) {
                meta_stream & m_dynamic_kv_cache_output_axes;
                meta_stream & m_present_to_total_seq_len_param_names;
                meta_stream & m_present_to_const_total_seq_len;
                meta_stream & m_mla_layer_specs;
            }
            GQA_TRACE("GQACompiledModel::export_model() v" << export_version << " -> wrote " << outer_inputs.size()
                                                           << " inputs, " << outer_outputs.size() << " outputs");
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
    std::unordered_map<std::string, size_t> dynamic_kv_cache_output_axes;
    uint32_t effective_max_context_len = 0;
    uint32_t effective_sliding_window_length = 0;
    uint32_t effective_sliding_window_headroom = 0;
    std::optional<std::string> total_seq_len_param_name;
    std::unordered_map<std::string, std::string> present_to_past_param_names;
    std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names;
    std::unordered_map<std::string, size_t> present_to_const_total_seq_len;
    std::vector<MLALayerSpec> mla_layer_specs;

    const auto version = root.header().version;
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
        if (version >= 1u) {
            meta_stream & dynamic_kv_cache_output_axes;
            meta_stream & present_to_total_seq_len_param_names;
            meta_stream & present_to_const_total_seq_len;
            meta_stream & mla_layer_specs;
        }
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
    if (version == 0u) {
        dynamic_kv_cache_output_axes =
            find_dynamic_kv_cache_output_axes(std::const_pointer_cast<const ov::Model>(outer_model)->outputs());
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
                                                                  std::move(dynamic_kv_cache_output_axes),
                                                                  effective_max_context_len,
                                                                  effective_sliding_window_length,
                                                                  effective_sliding_window_headroom,
                                                                  std::move(total_seq_len_param_name),
                                                                  std::move(present_to_past_param_names),
                                                                  std::move(present_to_total_seq_len_param_names),
                                                                  std::move(present_to_const_total_seq_len),
                                                                  std::move(mla_layer_specs)));
}

std::shared_ptr<const ov::Model> ov::npuw::GQACompiledModel::get_runtime_model() const {
    return m_outer_model;
}

bool ov::npuw::GQACompiledModel::is_mla_present_output(const std::string& name) const {
    for (const auto& spec : m_mla_layer_specs) {
        if (std::find(spec.present_kv_result_names.begin(), spec.present_kv_result_names.end(), name) !=
            spec.present_kv_result_names.end()) {
            return true;
        }
    }
    return false;
}

bool ov::npuw::GQACompiledModel::mla_present_is_statically_capacity(const std::string& name, size_t capacity) const {
    auto it = m_present_to_const_total_seq_len.find(name);
    return it != m_present_to_const_total_seq_len.end() && it->second == capacity;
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

void ov::npuw::GQAInferRequest::validate_mla_inputs_locked() const {
    const auto& specs = m_compiled_model->m_mla_layer_specs;
    if (specs.empty()) {
        return;
    }

    // Resolve each MLA layer's inner ports once to avoid per-infer port scans.
    if (m_resolved_mla_layers.empty()) {
        const auto& outer_inputs = m_compiled_model->inputs();
        const auto resolve_inner = [&](const std::string& name) -> ov::Output<const ov::Node> {
            auto it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
                return input.get_node()->get_friendly_name() == name;
            });
            OPENVINO_ASSERT(it != outer_inputs.end(), "MLA validation: input port '", name, "' not found");
            return map_port_locked(*it);
        };
        m_resolved_mla_layers.reserve(specs.size());
        for (const auto& spec : specs) {
            ResolvedMLALayer resolved;
            if (!spec.const_seqlens_k.has_value()) {
                resolved.seqlens_port = resolve_inner(spec.seqlens_k_param_name);
            }
            if (!spec.const_total_seq_len.has_value()) {
                resolved.total_port = resolve_inner(spec.total_seq_len_param_name);
            }
            if (spec.has_past && !spec.past_is_dynamic && spec.past_kv_param_name.has_value()) {
                resolved.static_past_port = resolve_inner(*spec.past_kv_param_name);
            }
            m_resolved_mla_layers.push_back(std::move(resolved));
        }
    }

    for (size_t idx = 0; idx < specs.size(); ++idx) {
        const auto& spec = specs[idx];
        const auto& resolved = m_resolved_mla_layers[idx];
        OPENVINO_ASSERT(spec.batch_size > 0 && spec.seq_len > 0 && spec.capacity > 0 &&
                            spec.seq_len <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                        "MLA op '",
                        spec.op_name,
                        "': invalid compiled dimensions");

        const int64_t seq_len_i64 = static_cast<int64_t>(spec.seq_len);
        const int64_t total = [&]() -> int64_t {
            if (spec.const_total_seq_len.has_value()) {
                return *spec.const_total_seq_len;
            }
            const auto value = read_single_int_tensor_value(m_inner_request->get_tensor(*resolved.total_port));
            OPENVINO_ASSERT(value.has_value(),
                            "MLA op '",
                            spec.op_name,
                            "': total_sequence_length input '",
                            spec.total_seq_len_param_name,
                            "' must hold one integer element");
            return *value;
        }();
        // ORT contract: S <= total <= capacity (implies total >= 1 and S <= capacity).
        OPENVINO_ASSERT(total >= seq_len_i64 && static_cast<uint64_t>(total) <= spec.capacity,
                        "MLA op '",
                        spec.op_name,
                        "': total_sequence_length (",
                        total,
                        ") must lie in [S=",
                        spec.seq_len,
                        ", capacity=",
                        spec.capacity,
                        "]");

        size_t past_len = 0;
        if (spec.has_past) {
            if (spec.past_is_dynamic) {
                if (auto it = m_dynamic_kv_cache_tensors.find(*spec.past_kv_param_name);
                    it != m_dynamic_kv_cache_tensors.end()) {
                    past_len = it->second->get_shape().at(2);
                } else {
                    past_len = spec.outer_past_len;
                }
            } else {
                past_len = m_inner_request->get_tensor(*resolved.static_past_port)->get_shape().at(2);
            }
            // Growing cache must grow by exactly S (total == past_len + S when total > past_len).
            OPENVINO_ASSERT(
                static_cast<uint64_t>(total) <= past_len || static_cast<uint64_t>(total) - past_len == spec.seq_len,
                "MLA op '",
                spec.op_name,
                "': total_sequence_length (",
                total,
                ") must equal past_kv length (",
                past_len,
                ") + S (",
                spec.seq_len,
                ") when exceeding past_kv");
        }

        const bool is_first_prompt = (total == seq_len_i64);
        if (!is_first_prompt) {
            OPENVINO_ASSERT(spec.has_past,
                            "MLA op '",
                            spec.op_name,
                            "': non-first step (total=",
                            total,
                            " > S=",
                            spec.seq_len,
                            ") requires past_kv");
            // ORT MLA non-first multi-token chunks require B == 1.
            OPENVINO_ASSERT(spec.seq_len == 1 || spec.batch_size == 1,
                            "MLA op '",
                            spec.op_name,
                            "': non-first chunk with S=",
                            spec.seq_len,
                            " requires batch size 1 (got B=",
                            spec.batch_size,
                            ")");
        }

        const auto present_len = std::max(past_len, static_cast<size_t>(total));
        const auto check_batch_seqlen = [&](size_t b, int64_t seqlen) {
            OPENVINO_ASSERT(seqlen >= 0 && static_cast<uint64_t>(seqlen) < present_len,
                            "MLA op '",
                            spec.op_name,
                            "': batch ",
                            b,
                            " seqlens_k (",
                            seqlen,
                            ") must lie in [0, present_kv length=",
                            present_len,
                            ")");
            if (!is_first_prompt) {
                const int64_t total_rows = seqlen + 1;
                OPENVINO_ASSERT(
                    total_rows >= seq_len_i64 && static_cast<uint64_t>(total_rows - seq_len_i64) <= past_len,
                    "MLA op '",
                    spec.op_name,
                    "': batch ",
                    b,
                    " requires ",
                    total_rows - seq_len_i64,
                    " past_kv rows (total_rows=",
                    total_rows,
                    ", S=",
                    spec.seq_len,
                    "), but caller provided ",
                    past_len);
            }
        };

        if (spec.const_seqlens_k.has_value()) {
            OPENVINO_ASSERT(spec.const_seqlens_k->size() == spec.batch_size,
                            "MLA op '",
                            spec.op_name,
                            "': seqlens_k count does not match batch size");
            for (size_t b = 0; b < spec.const_seqlens_k->size(); ++b) {
                check_batch_seqlen(b, (*spec.const_seqlens_k)[b]);
            }
        } else {
            const auto& seqlens_tensor = m_inner_request->get_tensor(*resolved.seqlens_port);
            OPENVINO_ASSERT(ov::shape_size(seqlens_tensor->get_shape()) == spec.batch_size,
                            "MLA op '",
                            spec.op_name,
                            "': seqlens_k count (",
                            ov::shape_size(seqlens_tensor->get_shape()),
                            ") does not match batch size (",
                            spec.batch_size,
                            ")");
            OPENVINO_ASSERT(for_each_int_tensor_value(seqlens_tensor, check_batch_seqlen),
                            "MLA op '",
                            spec.op_name,
                            "': seqlens_k input '",
                            spec.seqlens_k_param_name,
                            "' must be integral");
        }
    }
}

void ov::npuw::GQAInferRequest::infer() {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    sync_dynamic_kv_cache_tensors_locked();
    validate_mla_inputs_locked();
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

std::optional<size_t> ov::npuw::GQAInferRequest::read_total_sequence_length_locked(
    const std::optional<std::string>& param_name) const {
    if (!param_name) {
        return std::nullopt;
    }
    const auto& outer_inputs = m_compiled_model->inputs();
    auto port_it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
        return input.get_node()->get_friendly_name() == *param_name;
    });
    if (port_it == outer_inputs.end()) {
        return std::nullopt;
    }
    const auto value = read_single_int_tensor_value(m_inner_request->get_tensor(map_port_locked(*port_it)));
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
    OPENVINO_ASSERT(src_shape[0] == dst_shape[0] && src_shape[1] == dst_shape[1]);
    OPENVINO_ASSERT(axis == 2 ? src_shape[3] == dst_shape[3] : src_shape[2] == dst_shape[2]);

    const auto copy_len = std::min(src_shape[axis], dst_shape[axis]);
    if (src_shape[0] == 0u || src_shape[1] == 0u || copy_len == 0u) {
        return;
    }

    if (axis == 2 && src_shape[0] == 1u) {
        ov::npuw::util::copy_by_planes(src, dst);
        return;
    }

    // Equal-shaped views let ITensor copy just the prefix, respecting the caller's strides on every axis.
    const ov::Coordinate begin(src_shape.size(), 0);
    auto end = ov::Coordinate(src_shape);
    end[axis] = copy_len;
    const auto src_view = src_shape[axis] == copy_len ? src._ptr : ov::make_tensor(src._ptr, begin, end);
    const auto dst_view = dst_shape[axis] == copy_len ? dst._ptr : ov::make_tensor(dst._ptr, begin, end);
    src_view->copy_to(dst_view);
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
    for (const auto& kv : output_axes) {
        // Pre-C++20: structured bindings can't be captured by lambdas, so use named locals.
        const auto& name = kv.first;
        const auto axis = kv.second;
        auto port_it = std::find_if(outer_outputs.begin(), outer_outputs.end(), [&](const auto& output) {
            return output.get_node()->get_friendly_name() == name;
        });
        if (port_it == outer_outputs.end()) {
            continue;
        }
        if (m_dynamic_kv_cache_output_externally_set.count(name) != 0) {
            // set_tensor() forwarded this exact buffer to the inner request (shape is
            // asserted to match its compiled capacity); the inner request already wrote
            // directly into it during infer(), nothing to copy.
            continue;
        }
        const auto inner_tensor = m_inner_request->get_tensor(map_port_locked(*port_it));
        const auto capacity = inner_tensor->get_shape().at(axis);

        // Present length = max(past_len, total_sequence_length), not just past_len (which
        // misses rows just appended). Present->past and present->total mappings come from
        // each GQA/MLA op's own graph connections so hybrid or multi-layer models with
        // independent sequence lengths never share one global total.
        std::optional<size_t> past_len;
        const auto& present_to_past = m_compiled_model->m_present_to_past_param_names;
        if (auto past_name_it = present_to_past.find(name); past_name_it != present_to_past.end()) {
            const auto& past_name = past_name_it->second;
            if (m_compiled_model->m_dynamic_kv_cache_axes.count(past_name) != 0) {
                if (auto past_it = m_dynamic_kv_cache_tensors.find(past_name);
                    past_it != m_dynamic_kv_cache_tensors.end()) {
                    past_len = past_it->second->get_shape().at(axis);
                } else {
                    const auto& outer_inputs = m_compiled_model->inputs();
                    auto past_port_it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
                        return input.get_node()->get_friendly_name() == past_name;
                    });
                    if (past_port_it != outer_inputs.end() && past_port_it->get_partial_shape()[axis].is_static()) {
                        past_len = static_cast<size_t>(past_port_it->get_partial_shape()[axis].get_length());
                    }
                }
            } else {
                // Paired past input is static: its length is the compiled static extent.
                const auto& outer_inputs = m_compiled_model->inputs();
                auto past_port_it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
                    return input.get_node()->get_friendly_name() == past_name;
                });
                if (past_port_it != outer_inputs.end()) {
                    const auto& inner_past_port = map_port_locked(*past_port_it);
                    const auto& inner_ps = inner_past_port.get_partial_shape();
                    if (inner_ps.rank().is_static() && axis < inner_ps.size() && inner_ps[axis].is_static()) {
                        past_len = static_cast<size_t>(inner_ps[axis].get_length());
                    } else if (const auto past_tensor = m_inner_request->get_tensor(inner_past_port);
                               past_tensor && axis < past_tensor->get_shape().size()) {
                        past_len = past_tensor->get_shape().at(axis);
                    }
                }
            }
        }
        std::optional<size_t> total_len;
        bool has_own_total = false;
        const auto& present_to_total = m_compiled_model->m_present_to_total_seq_len_param_names;
        if (auto total_param_it = present_to_total.find(name); total_param_it != present_to_total.end()) {
            total_len = read_total_sequence_length_locked(total_param_it->second);
            has_own_total = total_len.has_value() && *total_len > 0;
        } else if (auto const_total_it = m_compiled_model->m_present_to_const_total_seq_len.find(name);
                   const_total_it != m_compiled_model->m_present_to_const_total_seq_len.end()) {
            total_len = const_total_it->second;
            has_own_total = *total_len > 0;
        } else {
            total_len = read_total_sequence_length_locked(m_compiled_model->m_total_seq_len_param_name);
        }
        size_t valid_len = capacity;
        if (past_len || total_len) {
            valid_len = std::min<size_t>(capacity, std::max<size_t>(past_len.value_or(0u), total_len.value_or(0u)));
        }

        if (m_dynamic_kv_cache_output_caller_sized.count(name) != 0) {
            // The caller bound its own present buffer, shorter than the capacity, so the
            // inner model could not write into it: fill it here. Use valid_len whenever
            // the paired past or this output's own positive total_sequence_length is known;
            // retain bound length only when neither is known (legacy v0 fallback).
            const auto& caller_tensor = m_dynamic_kv_cache_output_tensors.at(name);
            const auto bound_shape = caller_tensor->get_shape();
            const auto target_len =
                (past_len || has_own_total) ? valid_len : std::min<size_t>(capacity, bound_shape.at(axis));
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
                if (target_len == capacity) {
                    ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_tensor, caller_tensor, axis);
                } else {
                    ov::Coordinate begin(inner_tensor->get_shape().size(), 0);
                    ov::Coordinate end(inner_tensor->get_shape());
                    end.at(axis) = target_len;
                    auto inner_view = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor._ptr, begin, end));
                    ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_view, caller_tensor, axis);
                }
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
        if (valid_len != 0) {
            ov::Coordinate begin(inner_tensor->get_shape().size(), 0);
            ov::Coordinate end(inner_tensor->get_shape());
            end.at(axis) = valid_len;
            auto inner_view = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_tensor._ptr, begin, end));
            ov::npuw::GQAInferRequest::copy_kv_cache_prefix(inner_view, outer_tensor, axis);
        }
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
    auto port_it = std::find_if(outer_outputs.begin(), outer_outputs.end(), [&](const auto& output) {
        return output.get_node()->get_friendly_name() == name;
    });
    OPENVINO_ASSERT(port_it != outer_outputs.end(), "GQA present output '", name, "' port not found");
    return m_inner_request->get_tensor(map_port_locked(*port_it));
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
        const bool is_mla_present = m_compiled_model->is_mla_present_output(name);
        const bool can_forward_full_capacity =
            requested_len == capacity &&
            (!is_mla_present || m_compiled_model->mla_present_is_statically_capacity(name, capacity));
        if (can_forward_full_capacity) {
            GQA_TRACE("    -> full-capacity present output, forwarding to inner request and marking externally owned");
            m_inner_request->set_tensor(inner_port, tensor);
            m_dynamic_kv_cache_output_tensors[name] = tensor;
            m_dynamic_kv_cache_output_externally_set.insert(name);
            m_dynamic_kv_cache_output_caller_sized.erase(name);
            return;
        }
        GQA_TRACE("    -> caller-bound present output (" << requested_len << " / " << capacity
                                                         << "), will be resized/filled after infer()");
        if (m_dynamic_kv_cache_output_externally_set.erase(name) != 0 ||
            m_inner_request->get_tensor(inner_port)._ptr == tensor._ptr) {
            // Keep the inner port on its own full-capacity static buffer so resizing the
            // caller buffer across full/short transitions never shrinks the inner request.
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
    OPENVINO_ASSERT(port.get_partial_shape()[axis].compatible(static_cast<int64_t>(requested_len)),
                    "GQA/MLA input '",
                    name,
                    "' length ",
                    requested_len,
                    " is incompatible with outer input shape ",
                    port.get_partial_shape());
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
    if (requested_len == capacity) {
        m_inner_request->set_tensor(map_port_locked(port), tensor);
        m_dynamic_kv_cache_private_buffers.erase(name);
        m_dynamic_kv_cache_private_valid_lens.erase(name);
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
        auto port_it = std::find_if(outer_inputs.begin(), outer_inputs.end(), [&](const auto& input) {
            return input.get_node()->get_friendly_name() == name;
        });
        if (port_it == outer_inputs.end()) {
            continue;
        }
        const auto& inner_port = map_port_locked(*port_it);
        const auto inner_shape = inner_port.get_shape();
        if (tensor_it != m_dynamic_kv_cache_tensors.end()) {
            OPENVINO_ASSERT(tensor_it->second->get_shape().size() == inner_shape.size(),
                            "GQA input '",
                            name,
                            "' shape ",
                            tensor_it->second->get_shape(),
                            " does not match the rank of the compiled static shape ",
                            inner_shape);
        }
        // Re-check here: the tensor can still grow between set_tensor() (which checked
        // <= capacity at the time) and infer() -- e.g. a private fallback from
        // get_tensor() followed by set_shape(), or a caller tensor reshaped afterwards.
        // copy_by_planes() (axis 2) sizes each plane from the source, so an unchecked
        // over-capacity tensor here would write past the end of the static buffer.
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
                m_dynamic_kv_cache_private_valid_lens.erase(name);
                continue;
            }
        }
        auto& private_buffer = m_dynamic_kv_cache_private_buffers[name];
        const bool track_shrunk_tail = !m_compiled_model->m_mla_layer_specs.empty();
        if (!private_buffer) {
            private_buffer = ov::SoPtr<ov::ITensor>(ov::make_tensor(inner_port.get_element_type(), inner_shape));
            if (private_buffer->get_byte_size() != 0) {
                std::memset(private_buffer->data(), 0, private_buffer->get_byte_size());
            }
            if (track_shrunk_tail) {
                m_dynamic_kv_cache_private_valid_lens[name] = 0;
            }
        } else if (track_shrunk_tail) {
            const auto prev_valid_len = m_dynamic_kv_cache_private_valid_lens[name];
            if (src_len < prev_valid_len) {
                zero_kv_cache_tail(private_buffer, axis, src_len, prev_valid_len);
            }
        }
        m_inner_request->set_tensor(inner_port, private_buffer);
        if (tensor_it != m_dynamic_kv_cache_tensors.end() && src_len != 0) {
            ov::npuw::GQAInferRequest::copy_kv_cache_prefix(tensor_it->second, private_buffer, axis);
        }
        if (track_shrunk_tail) {
            m_dynamic_kv_cache_private_valid_lens[name] = src_len;
        }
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

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reshape_to_static_gqa.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_set>

#include "../logging.hpp"
#include "../util.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/transpose.hpp"

namespace {

// Traces an attention-bias input back to its Parameter through shape-preserving
// Convert ops only.
std::shared_ptr<ov::op::v0::Parameter> trace_bias_to_parameter(std::shared_ptr<ov::Node> node) {
    while (node && ov::is_type<ov::op::v0::Convert>(node)) {
        node = node->input_value(0).get_node_shared_ptr();
    }
    return ov::as_type_ptr<ov::op::v0::Parameter>(node);
}

// Scans `model`'s past_key/past_value Parameters for a dynamic dimension, keyed by
// Parameter name. More than one dynamic dim is ambiguous and not resolved.
std::unordered_map<std::string, size_t> find_dynamic_kv_cache_axes(const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<std::string, size_t> result;

    const auto resolve_dynamic_axis =
        [](const std::shared_ptr<ov::op::v0::Parameter>& parameter) -> std::optional<size_t> {
        const auto& partial_shape = parameter->get_partial_shape();
        if (auto axis = ov::npuw::util::find_single_dynamic_axis(partial_shape)) {
            return axis;
        }
        if (partial_shape.rank().is_static()) {
            const auto dynamic_count = std::count_if(partial_shape.begin(), partial_shape.end(), [](const auto& dim) {
                return dim.is_dynamic();
            });
            OPENVINO_ASSERT(dynamic_count <= 1,
                            "GQA parameter '",
                            parameter->get_friendly_name(),
                            "' has more than one dynamic dimension; can't resolve its max_seq_len axis");
        }
        return std::nullopt;
    };

    // The capacity dim is axis 2 of [batch, kv_heads, capacity, head_size], or axis 3
    // under --transpose_v. Axis 0/1 are never the capacity dimension.
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (!ov::npuw::util::contains_ignore_case(name, "past_key") &&
            !ov::npuw::util::contains_ignore_case(name, "past_value")) {
            continue;
        }
        if (auto axis = resolve_dynamic_axis(parameter)) {
            const auto rank = parameter->get_partial_shape().size();
            OPENVINO_ASSERT(ov::npuw::util::is_supported_kv_cache_capacity_axis(*axis, rank),
                            "GQA KV-cache parameter '",
                            name,
                            "' has its dynamic dimension at axis ",
                            *axis,
                            " of a rank-",
                            rank,
                            " shape, but GroupQueryAttentionDecomposition only ever reads/writes the "
                            "KV-cache capacity at axis 2 ([batch, kv_heads, capacity, head_size]) or axis 3 "
                            "(--transpose_v layout). Refusing to pin a non-capacity axis to the static "
                            "context length.");
            result.emplace(name, *axis);
        }
    }

    // The attention bias/mask shares max_seq_len but isn't named consistently; locate it
    // via the GQA op's ATTENTION_BIAS input instead.
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa || gqa->get_input_size() <= static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)) {
            continue;
        }
        auto bias_parameter = trace_bias_to_parameter(
            gqa->input_value(static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)).get_node_shared_ptr());
        if (!bias_parameter) {
            continue;  // not traced to a Parameter; nothing we can reshape here
        }
        if (auto axis = resolve_dynamic_axis(bias_parameter)) {
            // The capacity dim is always the LAST axis ([1, heads, curr, max_kv]), never
            // the query-length axis -- important for speculative-decode (query_len > 1).
            const auto last_axis = bias_parameter->get_partial_shape().size() - 1;
            OPENVINO_ASSERT(*axis == last_axis,
                            "GQA attention-bias parameter '",
                            bias_parameter->get_friendly_name(),
                            "' has its dynamic dimension at axis ",
                            *axis,
                            ", but GroupQueryAttentionDecomposition always reads the KV-cache capacity from "
                            "the last axis (",
                            last_axis,
                            ") of [1, num_heads, curr, max_kv]. Refusing to pin a non-capacity axis to the "
                            "static context length.");
            result.emplace(bias_parameter->get_friendly_name(), *axis);
        }
    }

    return result;
}

// A sliding-window layer keeps only a window of recent tokens in its KV-cache, so it needs
// its own static capacity instead of the model-wide max_seq_len.
// The capacity is align16(window size) + align16(headroom size), using user-provided or deduced values.
// Which layers this applies to is decided by the caller.

std::optional<size_t> sliding_window_target_capacity(const ov::op::internal::GroupQueryAttention& gqa,
                                                     std::optional<size_t> sliding_window_size,
                                                     std::optional<size_t> sliding_window_headroom) {
    using ov::op::internal::GroupQueryAttentionInputs;

    // Decide window size
    std::optional<int64_t> window = std::nullopt;
    // Window P1. Use user-provided sliding_window_size if available
    if (sliding_window_size.has_value()) {
        window = static_cast<int64_t>(*sliding_window_size);
        const int64_t op_window = gqa.get_local_window_size();
        if (op_window != -1 && *window < op_window) {
            LOG_WARN("GQA op '" << gqa.get_friendly_name() << "': configured sliding window length " << *window
                                << " is smaller than the op's local_window_size " << op_window);
        }
    }
    // Window P2. Use the local window size from the GQA op attribute if available
    if (!window.has_value() && gqa.get_local_window_size() != -1) {
        window = gqa.get_local_window_size();
    }
    // Window P3. No window source is available: return nullopt so the caller falls back to other capacity sources
    if (!window.has_value()) {
        return std::nullopt;
    }

    // Decide headroom size
    std::optional<int64_t> headroom = std::nullopt;
    // Headroom P1. Use user-provided sliding_window_headroom if available
    if (sliding_window_headroom.has_value()) {
        headroom = static_cast<int64_t>(*sliding_window_headroom);
    }
    // Headroom P2. Use the static query sequence length if available.
    // Skip this in the Generate case (length 1) and for dynamic length.
    if (!headroom.has_value()) {
        const auto& query_shape = gqa.get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::QUERY));
        if (query_shape.rank().is_static() && query_shape.size() > 2 && query_shape[2].is_static() &&
            query_shape[2].get_length() > 1) {
            headroom = query_shape[2].get_length();
        }
    }
    // Headroom P3. Default to 512 tokens if neither a configured value nor a query length is available
    if (!headroom.has_value()) {
        headroom = ::intel_npu::NPUW_LLM_SWA_HEADROOM::defaultValue();
    }

    auto align_size = [](int64_t size, int64_t align) {
        return ((size + align - 1) / align) * align;
    };
    const int64_t aligned_window = align_size(*window, 16);
    const int64_t aligned_headroom = align_size(*headroom, 16);
    return static_cast<size_t>(aligned_window + aligned_headroom);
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

struct ParameterConsumers {
    bool consumed_as_kv = false;
    bool consumed_as_bias = false;
    std::vector<std::shared_ptr<ov::op::internal::GroupQueryAttention>> gqas;
};

// Finds all GQA ops reading `parameter` using role-consistent tracing: PAST_KEY/PAST_VALUE
// step through Convert/Transpose, whereas ATTENTION_BIAS steps through Convert only.
ParameterConsumers find_gqas_consuming_parameter(const std::shared_ptr<ov::Model>& model,
                                                 const std::shared_ptr<ov::op::v0::Parameter>& parameter) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    ParameterConsumers consumers;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa) {
            continue;
        }
        bool matched = false;
        for (auto input_idx : {GroupQueryAttentionInputs::PAST_KEY, GroupQueryAttentionInputs::PAST_VALUE}) {
            if (gqa->get_input_size() <= static_cast<size_t>(input_idx)) {
                continue;
            }
            if (trace_kv_input_to_parameter(gqa->input_value(static_cast<size_t>(input_idx)).get_node_shared_ptr()) ==
                parameter) {
                consumers.consumed_as_kv = true;
                matched = true;
            }
        }
        if (gqa->get_input_size() > static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)) {
            const auto bias_idx = static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS);
            if (trace_bias_to_parameter(gqa->input_value(bias_idx).get_node_shared_ptr()) == parameter) {
                consumers.consumed_as_bias = true;
                matched = true;
            }
        }
        if (matched) {
            consumers.gqas.push_back(std::move(gqa));
        }
    }
    return consumers;
}

// Maps each GQA op to a 0-based sequential layer index (op-encounter order), matching
// how rt_info's "full_attention_layers"/"sliding_window_layers" number layers.
std::unordered_map<const ov::Node*, int64_t> index_gqa_layers(const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<const ov::Node*, int64_t> result;
    int64_t index = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
            result.emplace(node.get(), index++);
        }
    }
    return result;
}

// Authoritative source for sliding-window layers when GQA ops carry no
// sliding_window_cache/local_window_size attribute: ONNX metadata_props preserved as
// OV rt_info["framework"][...].
struct RtInfoSlidingWindowMetadata {
    std::unordered_set<int64_t> sliding_layers;
    size_t sliding_window_size;
};

std::optional<RtInfoSlidingWindowMetadata> find_rt_info_sliding_window_metadata(
    const std::shared_ptr<ov::Model>& model) {
    if (!model->has_rt_info("framework", "sliding_window_layers") ||
        !model->has_rt_info("framework", "sliding_window_size")) {
        return std::nullopt;
    }
    auto sliding_layers =
        ov::npuw::util::parse_layer_index_list(model->get_rt_info<std::string>("framework", "sliding_window_layers"));
    if (sliding_layers.empty()) {
        return std::nullopt;
    }
    // Exact match with the host's own eviction logic; lets GQAInferRequest::set_tensor()
    // alias the host's tensor directly instead of copying.
    const auto declared_size = std::stoull(model->get_rt_info<std::string>("framework", "sliding_window_size"));
    return RtInfoSlidingWindowMetadata{std::move(sliding_layers), static_cast<size_t>(declared_size)};
}

// Last-resort fallback for models with neither rt_info metadata nor a
// sliding_window_cache=true attribute: full-attention layers share one
// SEQLENS_K/TOTAL_SEQUENCE_LENGTH Parameter, sliding-window layers share a different one
// hinting "sliding" in its name -- group membership falls out of shared input identity,
// no index parsing needed.
//
// The actual capacity number isn't in the graph at all (pure host-side eviction), so it
// can only come from the caller-supplied m_sliding_window_size; if unset,
// every layer just keeps the model-wide max_seq_len.
bool has_sliding_window_seqlens_name(const ov::op::internal::GroupQueryAttention& gqa) {
    using ov::op::internal::GroupQueryAttentionInputs;
    const auto seqlens_input_name = [&](GroupQueryAttentionInputs input) -> std::string {
        if (gqa.get_input_size() <= static_cast<size_t>(input)) {
            return {};
        }
        return gqa.input_value(static_cast<size_t>(input)).get_node()->get_friendly_name();
    };
    return ov::npuw::util::contains_ignore_case(seqlens_input_name(GroupQueryAttentionInputs::SEQLENS_K), "sliding") ||
           ov::npuw::util::contains_ignore_case(seqlens_input_name(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH),
                                                "sliding");
}

// A sliding-window layer whose cache is evicted by the host application instead of the
// op: sliding_window_cache is off, but the op still carries the attention window, and
// the layer reads its own "sliding" sequence lengths. The name check keeps this away
// from layers that only window their attention over a full-length cache.
bool is_app_managed_sliding_window_layer(const ov::op::internal::GroupQueryAttention& gqa) {
    return !gqa.get_sliding_window_cache() && gqa.get_local_window_size() != -1 && has_sliding_window_seqlens_name(gqa);
}

}  // namespace

ov::npuw::ReshapeToStaticGQA::ReshapeToStaticGQA(size_t max_seq_len,
                                                 std::optional<size_t> sliding_window_size,
                                                 std::optional<size_t> sliding_window_headroom)
    : m_max_seq_len(max_seq_len),
      m_sliding_window_size(sliding_window_size),
      m_sliding_window_headroom(sliding_window_headroom) {}

bool ov::npuw::ReshapeToStaticGQA::run_on_model(const std::shared_ptr<ov::Model>& model) {
    m_dynamic_kv_cache_axes = find_dynamic_kv_cache_axes(model);
    OPENVINO_ASSERT(!m_dynamic_kv_cache_axes.empty(),
                    "GQA model has a dynamic max_seq_len but no resolvable KV-cache Parameter was found");

    // Per-Parameter target capacity: model-wide max_seq_len normally; a sliding-window
    // layer gets its own smaller capacity, in priority order: (1) rt_info metadata, (2)
    // sliding_window_cache=true + local_window_size op attributes, (3) best-effort
    // seqlens-name fallback using the caller-configured default, (4) for an
    // application-managed sliding layer (sliding_window_cache off, local_window_size set,
    // "sliding" sequence-length inputs), the same window + headroom rule as (2).
    auto rt_info_metadata = find_rt_info_sliding_window_metadata(model);
    auto gqa_layer_index = rt_info_metadata ? index_gqa_layers(model) : std::unordered_map<const ov::Node*, int64_t>{};
    LOG_INFO("ReshapeToStaticGQA: resolving per-layer KV-cache capacity (model-wide max_seq_len="
             << m_max_seq_len << "); rt_info sliding-window metadata " << (rt_info_metadata ? "FOUND" : "NOT found")
             << (rt_info_metadata ? (", " + std::to_string(rt_info_metadata->sliding_layers.size()) +
                                     " layer(s) declared sliding_window_size=" +
                                     std::to_string(rt_info_metadata->sliding_window_size))
                                  : std::string())
             << "; seqlens-name fallback default "
             << (m_sliding_window_size ? ("configured=" + std::to_string(*m_sliding_window_size))
                                       : std::string("not configured")));

    // End-of-pass summary counters -- one winning mechanism per resolved dynamic Parameter.
    enum class CapacityMechanism { RtInfo, OpAttribute, AppManagedWindow, SeqlensNameFallback, Default };
    size_t resolved_via_rt_info = 0;
    size_t resolved_via_op_attribute = 0;
    size_t resolved_via_app_managed_window = 0;
    size_t resolved_via_seqlens_name_fallback = 0;
    size_t resolved_via_default = 0;

    std::map<ov::Output<ov::Node>, ov::PartialShape> new_shapes;
    for (const auto& kv : m_dynamic_kv_cache_axes) {
        // NB: structured bindings can't be captured by lambdas pre-C++20, so use
        // plain named locals for 'name'/'axis' instead of a [name, axis] binding here.
        const auto& name = kv.first;
        const auto axis = kv.second;
        const auto& params = model->get_parameters();
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end(), "KV-cache parameter '", name, "' not found in the model");

        const auto consumers = find_gqas_consuming_parameter(model, *it);
        size_t target_capacity = m_max_seq_len;
        CapacityMechanism winning_mechanism = CapacityMechanism::Default;
        if (consumers.gqas.empty()) {
            LOG_INFO("'" << name << "' has no rt_info/op-attribute/seqlens-name sliding-window signal"
                         << " (no owning GQA op found): pinning it to the model-wide max_seq_len of " << target_capacity
                         << " tokens");
        } else {
            struct ResolvedConsumer {
                size_t capacity;
                CapacityMechanism mechanism;
            };
            auto resolve_for_gqa =
                [&](const std::shared_ptr<ov::op::internal::GroupQueryAttention>& gqa) -> ResolvedConsumer {
                if (rt_info_metadata) {
                    auto layer_it = gqa_layer_index.find(gqa.get());
                    if (layer_it != gqa_layer_index.end() && rt_info_metadata->sliding_layers.count(layer_it->second)) {
                        const auto cap = std::min(rt_info_metadata->sliding_window_size, m_max_seq_len);
                        LOG_INFO("GQA op '" << gqa->get_friendly_name() << "' (layer " << layer_it->second
                                            << ") is listed in rt_info sliding_window_layers: pinning '" << name
                                            << "' to the declared sliding_window_size of " << cap
                                            << " tokens instead of the model-wide " << m_max_seq_len);
                        return {cap, CapacityMechanism::RtInfo};
                    }
                }
                if (gqa->get_sliding_window_cache()) {
                    if (auto window_capacity =
                            sliding_window_target_capacity(*gqa, m_sliding_window_size, m_sliding_window_headroom)) {
                        const auto cap = std::min(*window_capacity, m_max_seq_len);
                        LOG_INFO("GQA op '" << gqa->get_friendly_name() << "' has sliding_window_cache=true: pinning '"
                                            << name << "' to its own local capacity of " << cap
                                            << " tokens instead of the model-wide " << m_max_seq_len);
                        return {cap, CapacityMechanism::OpAttribute};
                    }
                }
                if (m_sliding_window_size && has_sliding_window_seqlens_name(*gqa)) {
                    const auto cap = std::min(*m_sliding_window_size, m_max_seq_len);
                    LOG_INFO("GQA op '" << gqa->get_friendly_name()
                                        << "' has no rt_info/op-attribute sliding-window signal, but its SEQLENS_K/"
                                           "TOTAL_SEQUENCE_LENGTH input name hints a sliding-window group: pinning '"
                                        << name << "' to the configured default capacity of " << cap
                                        << " tokens instead of the model-wide " << m_max_seq_len
                                        << " (best-effort fallback -- no authoritative source for this model)");
                    return {cap, CapacityMechanism::SeqlensNameFallback};
                }
                if (is_app_managed_sliding_window_layer(*gqa)) {
                    // No configured capacity (that case was taken just above): size the cache the
                    // way the application does, from the op's own window plus the headroom.
                    if (auto window_capacity =
                            sliding_window_target_capacity(*gqa, std::nullopt, m_sliding_window_headroom)) {
                        const auto cap = std::min(*window_capacity, m_max_seq_len);
                        LOG_INFO("GQA op '" << gqa->get_friendly_name()
                                            << "' is an application-managed sliding-window layer (local_window_size="
                                            << gqa->get_local_window_size() << ", sliding_window_cache off): pinning '"
                                            << name << "' to window + headroom = " << cap
                                            << " tokens instead of the model-wide " << m_max_seq_len);
                        return {cap, CapacityMechanism::AppManagedWindow};
                    }
                }
                LOG_INFO("'" << name << "' has no rt_info/op-attribute/seqlens-name sliding-window signal"
                             << ": pinning it to the model-wide max_seq_len of " << m_max_seq_len << " tokens");
                return {m_max_seq_len, CapacityMechanism::Default};
            };

            const auto first = resolve_for_gqa(consumers.gqas.front());
            target_capacity = first.capacity;
            winning_mechanism = first.mechanism;
            for (size_t i = 1; i < consumers.gqas.size(); ++i) {
                const auto next = resolve_for_gqa(consumers.gqas[i]);
                if (consumers.consumed_as_kv) {
                    // Only shared ATTENTION_BIAS takes max across consumers; resizing a shared
                    // KV Parameter across incompatible rolling/global capacities would alter
                    // the rolling layer's eviction point.
                    OPENVINO_ASSERT(next.capacity == target_capacity,
                                    "Shared KV-cache parameter '",
                                    name,
                                    "' has incompatible resolved capacities across consuming GQA ops (",
                                    target_capacity,
                                    " vs ",
                                    next.capacity,
                                    ")");
                } else if (next.capacity > target_capacity) {
                    target_capacity = next.capacity;
                    winning_mechanism = next.mechanism;
                }
            }
        }

        switch (winning_mechanism) {
        case CapacityMechanism::RtInfo:
            resolved_via_rt_info++;
            break;
        case CapacityMechanism::OpAttribute:
            resolved_via_op_attribute++;
            break;
        case CapacityMechanism::AppManagedWindow:
            resolved_via_app_managed_window++;
            break;
        case CapacityMechanism::SeqlensNameFallback:
            resolved_via_seqlens_name_fallback++;
            break;
        case CapacityMechanism::Default:
            resolved_via_default++;
            break;
        }

        auto new_shape = (*it)->get_partial_shape();
        new_shape[axis] = ov::Dimension(static_cast<int64_t>(target_capacity));
        new_shapes[(*it)->output(0)] = new_shape;
    }
    LOG_INFO("ReshapeToStaticGQA: resolved "
             << m_dynamic_kv_cache_axes.size() << " dynamic KV-cache/bias axis(es) -- "
             << "rt_info: " << resolved_via_rt_info << ", op_attribute: " << resolved_via_op_attribute
             << ", app_managed_window: " << resolved_via_app_managed_window << ", seqlens_name_fallback: "
             << resolved_via_seqlens_name_fallback << ", default(max_seq_len): " << resolved_via_default);
    model->reshape(new_shapes);

    for (const auto& kv : m_dynamic_kv_cache_axes) {
        const auto& name = kv.first;
        const auto& params = model->get_parameters();
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end() && (*it)->get_partial_shape().is_static(),
                        "Reshaping the GQA KV-cache parameter '",
                        name,
                        "' to a static capacity did not make it fully static");
    }
    LOG_INFO("Reshaped dynamic GQA KV-cache to a static capacity (model-wide max of " << m_max_seq_len << " tokens)");
    return true;
}
